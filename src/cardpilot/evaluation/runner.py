"""Resumable experiment runner.

An experiment is a YAML file in ``configs/experiments/<name>.yaml`` (:class:`ExperimentConfig`):
a frozen golden set, the arms to run and how to build them, question filters and concurrency.
:func:`run_experiment` runs every selected (arm, question) pair once and appends one
:class:`~cardpilot.evaluation.schema.ResultRecord` per pair to ``<output_dir>/<arm>.jsonl`` as soon
as it finishes.

**Resuming.** On start the runner loads the existing records (the latest record per key wins,
and a truncated last line left by a killed process is cut off) and runs only the keys with no
record. ``retry_errors=True`` also re-runs keys whose latest record has an ``error``; successful
records are never re-run. When the run ends, each arm file is compacted to one record per key, so
files never hold duplicates at rest, and readers that meet one mid-run take the latest.

**Stopping.** A pipeline exception becomes an error record and the run continues.
``QuotaPausedError`` (the usage window is exhausted) and ``KeyboardInterrupt`` stop the run
cleanly: no new item starts, items already running finish and are recorded, the item that raised
is left without a record (so a resume runs it), the files are compacted, and a resume command is
printed. Exit codes: :data:`EXIT_OK`, :data:`EXIT_PAUSED` (75, ``EX_TEMPFAIL``),
:data:`EXIT_INTERRUPTED` (130).

**Arms** are found through a registry, never imported here: :func:`register_arm`, a dotted
``factory: "package.module:callable"`` in the YAML, or the convention
``cardpilot.agent.pipelines:make_<arm id, lower case>``. A factory is called once per run with the
arm's ``overrides`` as keyword arguments and returns a :class:`~cardpilot.agent.pipeline.Pipeline`;
with ``concurrency > 1`` that one instance serves several threads, so it must be thread-safe.

**Provenance** goes to ``<output_dir>/runs.jsonl`` (one ``start`` and one ``end`` entry per run):
the golden file's freeze hash, a git-less code version (sha256 of the ``cardpilot`` package sources
and of each arm's factory module), the CLI version when an arm's LLM client exposes it, the
resolved config, and start/end times. A resume refuses to mix records from a different golden
set unless ``allow_unfrozen``.
"""

from __future__ import annotations

import fcntl
import hashlib
import importlib
import inspect
import json
import logging
import re
import shlex
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cardpilot.agent.pipeline import Pipeline, PipelineResult
from cardpilot.config import REPO_ROOT, resolve_path
from cardpilot.llm.client import QuotaPausedError

from .schema import (
    QID,
    GoldenItem,
    Latency,
    QuestionType,
    ResultRecord,
    append_jsonl,
    golden_file_sha256,
    load_golden,
    save_jsonl,
)

log = logging.getLogger(__name__)

EXIT_OK: Final = 0
EXIT_PAUSED: Final = 75  # sysexits EX_TEMPFAIL: try again later
EXIT_INTERRUPTED: Final = 130  # 128 + SIGINT

EXPERIMENTS_DIR: Final = REPO_ROOT / "configs" / "experiments"
RAW_RESULTS_DIR: Final = Path("evals/results/raw")
SUMMARY_DIR: Final = Path("evals/results")
PROVENANCE_FILE: Final = "runs.jsonl"
LOCK_FILE: Final = ".lock"
DEFAULT_FACTORY_MODULE: Final = "cardpilot.agent.pipelines"
MAX_ERROR_CHARS: Final = 2000

ARM_ID: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")  # also a file name
DOTTED: Final = re.compile(r"[A-Za-z_][\w.]*:[A-Za-z_]\w*")
SHA256_HEX: Final = re.compile(r"[0-9a-f]{64}")

ArmFactory = Callable[..., Pipeline]


class RunnerError(RuntimeError):
    """A run cannot start (bad config, golden-set mismatch, unknown arm, locked directory)."""


class GoldenHashMismatchError(RunnerError):
    """The golden file is not the frozen set the experiment names."""


class CorruptResultsError(RunnerError):
    """A results file has an unparseable line that is not a truncated last line."""


# ---------------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------------


class ArmSpec(BaseModel):
    """One arm of an experiment. In YAML, a bare string ``A1`` means ``{id: A1}``."""

    model_config = ConfigDict(extra="forbid")

    id: str
    factory: str | None = None  # "package.module:callable"; None: registry, then convention
    overrides: dict[str, Any] = Field(default_factory=dict)  # keyword arguments for the factory

    @field_validator("id")
    @classmethod
    def _id_format(cls, value: str) -> str:
        if not ARM_ID.fullmatch(value):
            raise ValueError(f"bad arm id {value!r} (letters, digits, '_', '.', '-')")
        return value

    @field_validator("factory")
    @classmethod
    def _factory_format(cls, value: str | None) -> str | None:
        if value is not None and not DOTTED.fullmatch(value):
            raise ValueError(f"factory must look like 'package.module:callable', got {value!r}")
        return value


class QuestionFilter(BaseModel):
    """Which golden items to run: by type, by qid, then the first ``limit`` in qid order."""

    model_config = ConfigDict(extra="forbid")

    types: list[QuestionType] | None = None
    qids: list[str] | None = None
    limit: int | None = Field(default=None, ge=1)

    def apply(self, items: Sequence[GoldenItem], *, limit: int | None = None) -> list[GoldenItem]:
        selected = sorted(items, key=lambda i: i.qid)
        if self.types is not None:
            types = set(self.types)
            selected = [i for i in selected if i.type in types]
        if self.qids is not None:
            known = {i.qid for i in items}
            unknown = sorted(set(self.qids) - known)
            if unknown:
                raise RunnerError(f"filters.qids not in the golden set: {unknown}")
            wanted = set(self.qids)
            selected = [i for i in selected if i.qid in wanted]
        cap = limit if limit is not None else self.limit
        return selected if cap is None else selected[:cap]


class ExperimentConfig(BaseModel):
    """``configs/experiments/<name>.yaml``. Relative paths resolve against the repo root."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str | None = None
    golden: Path
    golden_sha256: str | None = None  # freeze hash (schema.golden_sha256); None: unfrozen
    arms: list[ArmSpec] = Field(min_length=1)
    filters: QuestionFilter = Field(default_factory=QuestionFilter)
    concurrency: int = Field(default=2, ge=1, le=4)
    output_dir: Path | None = None  # default evals/results/raw/<name>/
    summary_dir: Path | None = None  # default evals/results/<name>/
    comparisons: list[tuple[str, str]] = Field(default_factory=list)  # planned pairs (McNemar)

    @field_validator("name")
    @classmethod
    def _name_format(cls, value: str) -> str:
        if not QID.fullmatch(value):
            raise ValueError(f"bad experiment name {value!r}")
        return value

    @field_validator("golden_sha256")
    @classmethod
    def _sha_format(cls, value: str | None) -> str | None:
        if value is not None and not SHA256_HEX.fullmatch(value):
            raise ValueError("golden_sha256 must be 64 lower-case hex digits")
        return value

    @field_validator("arms", mode="before")
    @classmethod
    def _bare_arm_ids(cls, value: Any) -> Any:
        if isinstance(value, list):
            return [{"id": v} if isinstance(v, str) else v for v in value]
        return value

    @model_validator(mode="after")
    def _arms_consistent(self) -> ExperimentConfig:
        ids = [a.id for a in self.arms]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate arm ids: {ids}")
        for a, b in self.comparisons:
            if a == b or a not in ids or b not in ids:
                raise ValueError(f"comparison ({a}, {b}) needs two different configured arms")
        return self

    @property
    def arm_ids(self) -> list[str]:
        return [a.id for a in self.arms]

    def arm(self, arm_id: str) -> ArmSpec:
        for spec in self.arms:
            if spec.id == arm_id:
                return spec
        raise RunnerError(f"arm {arm_id!r} is not in experiment {self.name!r}: {self.arm_ids}")

    @property
    def golden_path(self) -> Path:
        return resolve_path(self.golden)

    @property
    def raw_dir(self) -> Path:
        return resolve_path(self.output_dir or RAW_RESULTS_DIR / self.name)

    @property
    def results_dir(self) -> Path:
        return resolve_path(self.summary_dir or SUMMARY_DIR / self.name)

    def arm_file(self, arm_id: str) -> Path:
        return self.raw_dir / f"{arm_id}.jsonl"


def load_config(path: Path) -> ExperimentConfig:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise RunnerError(f"{path}: expected a mapping at the top level")
    try:
        return ExperimentConfig.model_validate(data)
    except ValueError as exc:
        raise RunnerError(f"{path}: {exc}") from exc


def find_config(name_or_path: str) -> Path:
    """An experiment file by path, or by name under ``configs/experiments/``."""
    path = Path(name_or_path)
    if path.suffix in {".yaml", ".yml"}:
        if not path.is_file():
            raise RunnerError(f"{path} not found")
        return path
    candidate = EXPERIMENTS_DIR / f"{name_or_path}.yaml"
    if candidate.is_file():
        return candidate
    raise RunnerError(f"no experiment {name_or_path!r} ({candidate} not found)")


# ---------------------------------------------------------------------------------------------
# Arm registry
# ---------------------------------------------------------------------------------------------

_REGISTRY: dict[str, ArmFactory] = {}
_REGISTRY_LOCK = threading.Lock()


def register_arm(arm_id: str, factory: ArmFactory, *, replace: bool = False) -> ArmFactory:
    """Register a factory for an arm id (returns the factory, so it works as a helper)."""
    if not ARM_ID.fullmatch(arm_id):
        raise ValueError(f"bad arm id {arm_id!r}")
    with _REGISTRY_LOCK:
        if arm_id in _REGISTRY and _REGISTRY[arm_id] is not factory and not replace:
            raise ValueError(f"arm {arm_id!r} is already registered")
        _REGISTRY[arm_id] = factory
    return factory


def unregister_arm(arm_id: str) -> None:
    with _REGISTRY_LOCK:
        _REGISTRY.pop(arm_id, None)


def registered_arms() -> dict[str, ArmFactory]:
    with _REGISTRY_LOCK:
        return dict(_REGISTRY)


def import_dotted(path: str) -> Any:
    """``package.module:attr`` → the attribute (imports the module)."""
    if not DOTTED.fullmatch(path):
        raise RunnerError(f"bad dotted path {path!r} (want 'package.module:callable')")
    module_name, attr = path.split(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise RunnerError(f"cannot import {module_name!r} for {path!r}: {exc}") from exc
    try:
        return getattr(module, attr)
    except AttributeError as exc:
        raise RunnerError(f"{module_name!r} has no attribute {attr!r}") from exc


def resolve_factory(spec: ArmSpec) -> ArmFactory:
    """The factory for an arm: its dotted ``factory``, else the registry, else
    ``cardpilot.agent.pipelines:make_<id lower case>`` (if that is a valid name)."""
    if spec.factory is not None:
        target = import_dotted(spec.factory)
    elif (registered := registered_arms().get(spec.id)) is not None:
        target = registered
    else:
        conventional = f"{DEFAULT_FACTORY_MODULE}:make_{spec.id.lower()}"
        if not DOTTED.fullmatch(conventional):
            raise RunnerError(
                f"arm {spec.id!r}: no factory given, none registered, and no conventional name"
            )
        try:
            target = import_dotted(conventional)
        except RunnerError as exc:
            raise RunnerError(
                f"arm {spec.id!r}: no factory given, none registered, and {exc}"
            ) from exc
    if not callable(target):
        raise RunnerError(f"factory for arm {spec.id!r} is not callable: {target!r}")
    factory: ArmFactory = target
    return factory


def build_pipeline(spec: ArmSpec) -> tuple[Pipeline, ArmFactory]:
    factory = resolve_factory(spec)
    pipeline = factory(**spec.overrides)
    if not isinstance(pipeline, Pipeline):
        raise RunnerError(
            f"factory for arm {spec.id!r} returned {type(pipeline).__name__}, "
            "which does not implement Pipeline (arm, run)"
        )
    if pipeline.arm != spec.id:
        log.debug("arm %s is built by a factory whose pipeline says %s", spec.id, pipeline.arm)
    return pipeline, factory


# ---------------------------------------------------------------------------------------------
# Results files: tolerant load, repair, compaction
# ---------------------------------------------------------------------------------------------


def read_records(path: Path, *, repair: bool = False) -> list[ResultRecord]:
    """Every record of a results file, in file order.

    A last line without a newline that does not parse is what a killed process leaves: it is
    dropped (and, with ``repair``, cut from the file). A last line that parses but lacks its
    newline gets one with ``repair``. Any other bad line raises :class:`CorruptResultsError`.
    """
    if not path.exists():
        return []
    data = path.read_bytes()
    if not data:
        return []
    *complete, tail = data.split(b"\n")
    records: list[ResultRecord] = []
    for lineno, raw in enumerate(complete, 1):
        if not raw.strip():
            continue
        try:
            records.append(ResultRecord.model_validate_json(raw))
        except ValueError as exc:
            raise CorruptResultsError(f"{path}:{lineno}: unparseable record: {exc}") from exc
    if tail.strip():
        try:
            records.append(ResultRecord.model_validate_json(tail))
        except ValueError:
            log.warning(
                "%s: dropping a truncated last line (%d bytes) left by an interrupted run",
                path,
                len(tail),
            )
            if repair:
                _atomic_write(path, data[: len(data) - len(tail)])
        else:
            if repair:
                with path.open("ab") as fh:
                    fh.write(b"\n")
    return records


def latest_by_qid(records: Sequence[ResultRecord]) -> dict[str, ResultRecord]:
    """One record per qid; a later record replaces an earlier one."""
    latest: dict[str, ResultRecord] = {}
    for record in records:
        latest[record.qid] = record
    return latest


def load_arm_records(
    path: Path, *, exp: str | None = None, arm: str | None = None, repair: bool = False
) -> dict[str, ResultRecord]:
    """The latest record per qid of one arm file, checking it belongs to ``exp`` / ``arm``."""
    records = read_records(path, repair=repair)
    for record in records:
        if (exp is not None and record.exp != exp) or (arm is not None and record.arm != arm):
            raise CorruptResultsError(
                f"{path}: holds a record for exp={record.exp!r} arm={record.arm!r}, "
                f"expected exp={exp!r} arm={arm!r} (two experiments share an output directory?)"
            )
    return latest_by_qid(records)


def compact(path: Path) -> int:
    """Rewrite an arm file with one record per qid, sorted by qid; returns lines removed."""
    records = read_records(path, repair=True)
    latest = latest_by_qid(records)
    ordered = [latest[q] for q in sorted(latest)]
    if len(ordered) != len(records) or [r.qid for r in records] != [r.qid for r in ordered]:
        save_jsonl(path, ordered)
    return len(records) - len(ordered)


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


@contextmanager
def _directory_lock(directory: Path) -> Iterator[None]:
    """One runner per output directory (two writers could duplicate keys)."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / LOCK_FILE).open("w") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RunnerError(f"another run is writing to {directory}") from exc
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


# ---------------------------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------------------------


def _sha256_files(paths: Sequence[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def package_sha256() -> str:
    """sha256 over every ``.py`` file of the ``cardpilot`` package (a git-less code version)."""
    root = Path(__file__).resolve().parents[1]
    return _sha256_files(list(root.rglob("*.py")), root)


def _module_sha256(obj: object) -> str | None:
    try:
        source = inspect.getsourcefile(obj)  # type: ignore[arg-type]
    except TypeError:
        source = None
    if source is None:
        return None
    path = Path(source)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _cli_version(pipeline: object) -> str | None:
    """The CLI version an arm's LLM client reports, if the arm exposes its client."""
    for candidate in (pipeline, getattr(pipeline, "llm", None), getattr(pipeline, "client", None)):
        version = getattr(candidate, "cli_version", None)
        if isinstance(version, str):
            return version
    return None


def read_provenance(raw_dir: Path) -> list[dict[str, Any]]:
    path = raw_dir / PROVENANCE_FILE
    if not path.exists():
        return []
    entries: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                log.warning("%s: skipping an unparseable provenance line", path)
    return entries


def _write_provenance(raw_dir: Path, entry: Mapping[str, Any]) -> None:
    path = raw_dir / PROVENANCE_FILE
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------------------------

RunStatus = Literal["complete", "paused", "interrupted"]


@dataclass
class RunReport:
    exp: str
    status: RunStatus
    output_dir: Path
    planned: int = 0  # (arm, question) pairs in the selection
    already_done: int = 0  # skipped: finished successfully earlier (or errored, without retry)
    to_run: int = 0
    ran: int = 0  # records written by this run
    errors: int = 0  # of those, records with an error
    not_run: int = 0  # left for a resume (pause or interrupt)
    errored_kept: int = 0  # earlier error records not retried (use retry_errors)
    notional_usd: float = 0.0  # spent by this run
    resume_command: str | None = None
    per_arm: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def exit_code(self) -> int:
        return {"complete": EXIT_OK, "paused": EXIT_PAUSED, "interrupted": EXIT_INTERRUPTED}[
            self.status
        ]


def _error_text(exc: BaseException) -> str:
    message = str(exc).strip()
    text = f"{type(exc).__name__}: {message}" if message else type(exc).__name__
    return text[:MAX_ERROR_CHARS]


def _user_id(item: GoldenItem) -> str | None:
    value = item.meta.get("user_id")
    return None if value is None else str(value)


def resume_command(
    config_path: Path | None,
    exp: str,
    *,
    arms: Sequence[str] | None,
    limit: int | None,
    retry_errors: bool,
    allow_unfrozen: bool,
) -> str:
    args = ["uv", "run", "cardpilot", "eval", "run", str(config_path or f"<{exp}.yaml>")]
    if arms:
        args += ["--arms", ",".join(arms)]
    if limit is not None:
        args += ["--limit", str(limit)]
    if retry_errors:
        args.append("--retry-errors")
    if allow_unfrozen:
        args.append("--allow-unfrozen")
    return shlex.join(args)


def check_golden(config: ExperimentConfig, *, allow_unfrozen: bool) -> tuple[list[GoldenItem], str]:
    """Load the golden set and enforce the freeze hash; returns (items, actual hash)."""
    path = config.golden_path
    if not path.exists():
        raise RunnerError(f"golden file {path} not found")
    actual = golden_file_sha256(path)
    if config.golden_sha256 is None:
        if not allow_unfrozen:
            raise GoldenHashMismatchError(
                f"experiment {config.name!r} names no golden_sha256 (the golden set is not "
                f"frozen); its current hash is {actual}. Add it, or pass --allow-unfrozen."
            )
        log.warning("running against an unfrozen golden set (sha256 %s)", actual)
    elif actual != config.golden_sha256:
        if not allow_unfrozen:
            raise GoldenHashMismatchError(
                f"{path} has sha256 {actual}, but experiment {config.name!r} is frozen at "
                f"{config.golden_sha256}. Refusing to run (--allow-unfrozen overrides)."
            )
        log.warning("golden hash %s differs from the frozen %s", actual, config.golden_sha256)
    return load_golden(path), actual


def _check_previous_runs(raw_dir: Path, golden_sha: str, *, allow_unfrozen: bool) -> None:
    previous = {
        str(e["golden_sha256"])
        for e in read_provenance(raw_dir)
        if e.get("event") == "start" and e.get("golden_sha256")
    }
    others = previous - {golden_sha}
    if others and not allow_unfrozen:
        raise GoldenHashMismatchError(
            f"{raw_dir} holds results from another golden set ({sorted(others)}); refusing to "
            "mix them (use a new output_dir, or --allow-unfrozen)."
        )


def run_experiment(
    config: ExperimentConfig,
    *,
    config_path: Path | None = None,
    arms: Sequence[str] | None = None,
    limit: int | None = None,
    retry_errors: bool = False,
    allow_unfrozen: bool = False,
) -> RunReport:
    """Run (or resume) an experiment; see the module docstring for the semantics."""
    arm_ids = list(arms) if arms else config.arm_ids
    specs = [config.arm(a) for a in arm_ids]
    golden, golden_sha = check_golden(config, allow_unfrozen=allow_unfrozen)
    items = config.filters.apply(golden, limit=limit)
    if not items:
        raise RunnerError("the filters select no golden items")
    raw_dir = config.raw_dir
    report = RunReport(exp=config.name, status="complete", output_dir=raw_dir)
    report.resume_command = resume_command(
        config_path,
        config.name,
        arms=list(arms) if arms else None,
        limit=limit,
        retry_errors=retry_errors,
        allow_unfrozen=allow_unfrozen,
    )

    with _directory_lock(raw_dir):
        _check_previous_runs(raw_dir, golden_sha, allow_unfrozen=allow_unfrozen)

        # What is already done, per arm.
        todo: dict[str, set[str]] = {}
        for spec in specs:
            existing = load_arm_records(
                config.arm_file(spec.id), exp=config.name, arm=spec.id, repair=True
            )
            pending: set[str] = set()
            counts = {"planned": len(items), "done": 0, "errored_kept": 0, "to_run": 0}
            for item in items:
                record = existing.get(item.qid)
                if record is None or (record.error and retry_errors):
                    pending.add(item.qid)
                    counts["to_run"] += 1
                elif record.error:
                    counts["errored_kept"] += 1
                    counts["done"] += 1
                else:
                    counts["done"] += 1
            todo[spec.id] = pending
            report.per_arm[spec.id] = counts
        report.planned = len(items) * len(specs)
        report.to_run = sum(len(p) for p in todo.values())
        report.already_done = report.planned - report.to_run
        report.errored_kept = sum(c["errored_kept"] for c in report.per_arm.values())

        # Build only the arms with work left (loading models costs memory).
        pipelines: dict[str, Pipeline] = {}
        code: dict[str, str | None] = {}
        for spec in specs:
            if todo[spec.id]:
                pipeline, factory = build_pipeline(spec)
                pipelines[spec.id] = pipeline
                code[spec.id] = _module_sha256(factory)
        cli_versions = sorted({v for p in pipelines.values() if (v := _cli_version(p))})

        run_id = uuid.uuid4().hex[:12]
        _write_provenance(
            raw_dir,
            {
                "event": "start",
                "run_id": run_id,
                "exp": config.name,
                "started_at": _now(),
                "golden_path": str(config.golden_path),
                "golden_sha256": golden_sha,
                "golden_frozen": golden_sha == config.golden_sha256,
                "allow_unfrozen": allow_unfrozen,
                "package_sha256": package_sha256(),
                "factory_module_sha256": code,
                "cli_versions": cli_versions,
                "config": config.model_dump(mode="json"),
                "arms": arm_ids,
                "limit": limit,
                "retry_errors": retry_errors,
                "n_items": len(items),
                "planned": report.planned,
                "to_run": report.to_run,
            },
        )
        log.info(
            "%s: %d items x %d arms = %d pairs; %d already done, %d to run (concurrency %d)",
            config.name,
            len(items),
            len(specs),
            report.planned,
            report.already_done,
            report.to_run,
            config.concurrency,
        )
        if report.errored_kept and not retry_errors:
            log.info("%d earlier error records kept (use --retry-errors)", report.errored_kept)

        work = [(spec.id, item) for item in items for spec in specs if item.qid in todo[spec.id]]
        report.status = "interrupted"  # what the end entry says if _execute raises
        try:
            report.status = _execute(config, pipelines, work, report)
        finally:
            for spec in specs:
                path = config.arm_file(spec.id)
                if path.exists():
                    removed = compact(path)
                    if removed:
                        log.info("%s: compacted %d superseded records", path.name, removed)
            _write_provenance(
                raw_dir,
                {
                    "event": "end",
                    "run_id": run_id,
                    "exp": config.name,
                    "ended_at": _now(),
                    "status": report.status,
                    "ran": report.ran,
                    "errors": report.errors,
                    "not_run": report.not_run,
                    "notional_usd": round(report.notional_usd, 6),
                },
            )

    if report.status != "complete":
        log.warning(
            "%s %s: %d records written, %d left. Resume with:\n  %s",
            config.name,
            report.status,
            report.ran,
            report.not_run,
            report.resume_command,
        )
    else:
        log.info(
            "%s complete: %d records written (%d errors), notional $%.4f",
            config.name,
            report.ran,
            report.errors,
            report.notional_usd,
        )
    return report


def _execute(
    config: ExperimentConfig,
    pipelines: Mapping[str, Pipeline],
    work: Sequence[tuple[str, GoldenItem]],
    report: RunReport,
) -> RunStatus:
    """Run the work list on a bounded thread pool; returns the final status."""
    if not work:
        return "complete"
    stop = threading.Event()
    lock = threading.Lock()
    status: list[RunStatus] = ["complete"]
    total = len(work)

    def run_one(arm: str, item: GoldenItem) -> ResultRecord | None:
        if stop.is_set():
            return None  # not started: left for a resume
        start = time.perf_counter()
        try:
            result = pipelines[arm].run(item.question, user_id=_user_id(item))
            if not isinstance(result, PipelineResult):
                raise TypeError(f"arm returned {type(result).__name__}, not PipelineResult")
            record = result.to_record(exp=config.name, arm=arm, qid=item.qid)
        except QuotaPausedError:
            stop.set()
            raise
        except Exception as exc:
            log.debug("%s %s failed", arm, item.qid, exc_info=True)
            elapsed = (time.perf_counter() - start) * 1000
            record = ResultRecord(
                exp=config.name,
                arm=arm,
                qid=item.qid,
                answer=None,
                latency_ms=Latency(total=elapsed),
                error=_error_text(exc),
            )
        except BaseException:  # KeyboardInterrupt, SystemExit: stop before the next item starts
            stop.set()
            raise
        with lock:
            append_jsonl(config.arm_file(arm), record)
            report.ran += 1
            report.errors += bool(record.error)
            report.notional_usd += record.notional_usd
            done = report.already_done + report.ran
            log.info(
                "[%d/%d] %s %s %s | this run: %d errors, $%.4f",
                done,
                report.planned,
                arm,
                item.qid,
                "ERROR " + record.error if record.error else "ok",
                report.errors,
                report.notional_usd,
            )
        return record

    def halt(reason: RunStatus, futures: set[Future[ResultRecord | None]]) -> None:
        if status[0] == "complete":
            status[0] = reason
        stop.set()
        for future in futures:
            future.cancel()

    pool = ThreadPoolExecutor(max_workers=config.concurrency, thread_name_prefix="eval")
    futures: set[Future[ResultRecord | None]] = set()
    try:
        futures = {pool.submit(run_one, arm, item) for arm, item in work}
        remaining = set(futures)
        while remaining:
            try:
                finished, remaining = wait(remaining, return_when=FIRST_COMPLETED)
            except KeyboardInterrupt:
                log.warning("interrupted: finishing the items already running")
                halt("interrupted", remaining)
                continue
            for future in finished:
                if future.cancelled():
                    continue
                exc = future.exception()
                if isinstance(exc, QuotaPausedError):
                    if status[0] == "complete":
                        log.warning("usage window exhausted, pausing: %s", exc)
                    halt("paused", remaining)
                elif isinstance(exc, KeyboardInterrupt):
                    halt("interrupted", remaining)
                elif exc is not None:  # a bug in the runner itself: stop, keep what we have
                    halt("interrupted", remaining)
                    raise exc
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    report.not_run = total - report.ran
    if report.not_run and status[0] == "complete":  # cannot happen, but never claim completion
        status[0] = "interrupted"
    return status[0]
