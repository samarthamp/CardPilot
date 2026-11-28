"""LLM judge for free-text answers and its calibration hooks (human task H3).

**What it grades.** Pointwise, against the reference only: each item is
(question, reference answer + gold value, system answer + value + abstention flag) and gets a
label ``c`` (correct) / ``p`` (partially correct) / ``i`` (incorrect) and a one-sentence
rationale. The rubric (``prompts/judge_system.v1.md``) is the H3 human rubric worded for a
model, so judge-vs-human κ and π compare like with like. The judge is blind: no evidence, no
arm id, no qid; items carry opaque keys.

**Which items** (:func:`default_aspect`):

* ``aspect="answer"``: items whose deterministic score is pending (``Score.needs_judge``: T1, T4
  and any other free-text gold). The judge's label decides them.
* ``aspect="explanation"``: T5 items whose deterministic core (verdict / amount) is already
  *correct*. The judge grades only the explanation (governing rule); the prompt says the value
  was checked by code. A T5 item whose core is wrong is wrong whatever its explanation says, so
  it is not judged by default. The T5 accuracy in ``summarize`` stays the deterministic core;
  the explanation result is reported separately (``t5_explanation`` in the judge report), with a
  "strict" T5 accuracy = core correct *and* explanation ``c``.
* ``--all`` (calibration) also sends every other answered item with ``aspect="answer"``. Those
  judgments never replace a deterministic verdict; the report shows how often the judge agrees
  with the deterministic scorer on them (a free sanity check).

**Batches.** ``batch_size`` items (default 8) per call. Per replicate the items are shuffled with
``seed + replicate`` and packed greedily so that one batch never holds two answers to the same
question (keeps grading pointwise: no side-by-side comparison). The rubric is the static system
prompt (read from Claude's prompt cache across batches); the user prompt is the JSON list of
items. Structured output = ``{"judgments": [{key, rationale, label}]}``. Every key must come
back exactly once with a valid label; otherwise the batch is retried once (the retry prompt
names the problem, so it is a new cache entry); if it is still invalid it is split in halves,
recursively, down to single items; a single item that still fails is reported as failed (no
judgment, so a re-run tries it again).

**Replicates** (test–retest). Replicate 0 covers every selected item. ``replicates=K`` adds
passes 1..K-1 over a stratified subset (``subset`` items, by type × arm; default: all), each
with its own shuffle seed, so batch composition and order differ. All judgments are stored; the
report gives percent agreement and κ for each pair of replicates.

**Mapping to accuracy.** ``c`` → correct; ``p`` and ``i`` → not correct. Partial credit
(c = 1, p = 0.5, i = 0) is reported as a secondary metric. :func:`judged_mapping` produces
``{(arm, qid): bool}`` for :func:`~cardpilot.evaluation.summarize.summarize`, from replicate 0
(``policy="first"``, the default) or the majority label across replicates (``"majority"``;
ties fall back to the lowest replicate's label).

**Storage.** ``evals/results/<exp>/judgments.jsonl``, one :class:`Judgment` per line, appended
as each batch finishes. Resumable: the key is (arm, qid, replicate), the latest line wins, and a
judgment counts as done only if its ``input_sha256`` (the judge-visible item) and prompt id
still match, so a re-run answer or a new prompt version is re-judged. Provenance per line:
prompt id and sha256, requested and resolved model, effort, CLI version, seed, batch id,
position, attempt, cache hit.

**Calibration (H3).** :func:`draw_h3_sample` draws ~80 items from the judge-graded pool,
stratified by type × arm, one answer per question where possible, in random order, and
:func:`write_queue` writes them (blind: opaque ``item_key``, no arm, qid, citations or judge
label) to ``evals/human_labels/judge_calibration_queue.jsonl``. Human labels go to
``evals/human_labels/judge_calibration.jsonl`` (:class:`HumanLabel`; see the README there).
:func:`compute_agreement` joins them with the judge's labels and reports Cohen's κ and Scott's π
with bootstrap CIs (``u`` excluded) and the H3 thresholds.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import math
import random
import threading
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

from cardpilot.agent.prompts import Prompt, load_prompt
from cardpilot.agent.state import AnswerValue
from cardpilot.config import REPO_ROOT
from cardpilot.llm.client import LLMClient, LLMResult, QuotaPausedError, ReplayMissError

from .aliases import catalog_alias_map
from .metrics import AliasMap, Score, score_item
from .runner import ExperimentConfig, load_arm_records
from .schema import QUESTION_TYPES, GoldenItem, QuestionType, ResultRecord, load_golden
from .stats import AgreementResult, Interval, agreement

log = logging.getLogger(__name__)

JudgeLabel = Literal["c", "p", "i"]
HumanLabelValue = Literal["c", "p", "i", "u"]
Aspect = Literal["answer", "explanation"]
Policy = Literal["first", "majority"]
JUDGE_LABELS: Final[tuple[JudgeLabel, ...]] = get_args(JudgeLabel)
POLICIES: Final[tuple[Policy, ...]] = get_args(Policy)

ROLE: Final = "judge"
PROMPT_VERSION: Final = 1
SYSTEM_PROMPT: Final = "judge_system"
BATCH_PROMPT: Final = "judge_batch"
DEFAULT_BATCH_SIZE: Final = 8
DEFAULT_SEED: Final = 20261122
DEFAULT_WORKERS: Final = 2
PARTIAL_CREDIT: Final[Mapping[str, float]] = {"c": 1.0, "p": 0.5, "i": 0.0}

JUDGMENTS_FILE: Final = "judgments.jsonl"
REPORT_FILE: Final = "judge_report.json"
AGREEMENT_FILE: Final = "judge_agreement.json"
HUMAN_LABELS_DIR: Final = REPO_ROOT / "evals" / "human_labels"
HUMAN_LABELS_FILE: Final = HUMAN_LABELS_DIR / "judge_calibration.jsonl"
QUEUE_FILE: Final = HUMAN_LABELS_DIR / "judge_calibration_queue.jsonl"
H3_SAMPLE_SIZE: Final = 80

# H3 thresholds: κ ≥ 0.7 accept; 0.6–0.7 accept with a README caveat; < 0.6 revise the rubric.
ACCEPT_KAPPA: Final = 0.7
CAVEAT_KAPPA: Final = 0.6

AGREEMENT_RESAMPLES: Final = 2000
AGREEMENT_SEED: Final = 0

EXPLANATION_NOTE: Final = (
    "Explanation only: code already checked the system's value against the reference value and "
    "it matched. Grade whether the explanation gives the reference's reason or governing rule."
)

OUTPUT_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "judgments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "rationale": {"type": "string"},
                    "label": {"type": "string", "enum": list(JUDGE_LABELS)},
                },
                "required": ["key", "rationale", "label"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["judgments"],
    "additionalProperties": False,
}

_LABEL_WORDS: Final[Mapping[str, JudgeLabel]] = {
    "c": "c",
    "correct": "c",
    "p": "p",
    "partial": "p",
    "partially correct": "p",
    "i": "i",
    "incorrect": "i",
}


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class JudgeItem:
    """One (arm, question) answer to grade. ``arm``, ``qid`` and ``deterministic`` (the
    deterministic verdict, ``None`` when pending) are never shown to the judge."""

    arm: str
    qid: str
    type: QuestionType
    aspect: Aspect
    question: str
    reference: str
    reference_value: AnswerValue
    reference_unanswerable: bool
    answer: str
    value: AnswerValue
    abstained: bool
    tolerance_pct: float | None = None
    deterministic: bool | None = None
    evidence_ids: tuple[str, ...] = ()  # gold evidence (for the H3 queue; not sent to the judge)

    @property
    def key(self) -> tuple[str, str]:
        return (self.arm, self.qid)

    def payload(self, key: str) -> dict[str, Any]:
        """What the judge sees for this item (field order is part of the prompt)."""
        data: dict[str, Any] = {
            "key": key,
            "grade": "whole answer" if self.aspect == "answer" else "explanation only",
            "question": self.question,
            "reference_answer": self.reference,
            "reference_value": self.reference_value,
            "reference_says_unanswerable": self.reference_unanswerable,
        }
        if self.tolerance_pct is not None:
            data["number_tolerance_pct"] = self.tolerance_pct
        data["system_answer"] = self.answer
        data["system_value"] = self.value
        data["system_abstained"] = self.abstained
        return data

    @property
    def input_sha256(self) -> str:
        """Hash of everything the judge sees except the key: a judgment is stale when it changes."""
        return _sha256(json.dumps(self.payload(""), sort_keys=True, ensure_ascii=False))


def default_aspect(item: GoldenItem, score: Score) -> Aspect | None:
    """What the judge grades by default: pending free text, and T5 explanations whose core is
    already correct (see the module docstring); ``None`` = not judged."""
    if score.needs_judge:
        return "answer"
    if item.type == "T5" and score.correct is True:
        return "explanation"
    return None


def make_item(
    item: GoldenItem,
    record: ResultRecord,
    aspect: Aspect,
    *,
    deterministic: bool | None = None,
) -> JudgeItem:
    answer = record.answer
    if answer is None:
        raise ValueError(f"{record.arm}/{record.qid}: a failed run has no answer to judge")
    gold = item.gold
    return JudgeItem(
        arm=record.arm,
        qid=item.qid,
        type=item.type,
        aspect=aspect,
        question=item.question,
        reference=gold.answer,
        reference_value=gold.value,
        reference_unanswerable=gold.abstain,
        answer=answer.answer,
        value=answer.value,
        abstained=answer.abstained,
        tolerance_pct=(round(100 * gold.rel_tolerance, 6) if gold.value_type == "number" else None),
        deterministic=deterministic,
        evidence_ids=tuple(gold.evidence_ids),
    )


@dataclass(frozen=True)
class Scored:
    arm: str
    item: GoldenItem
    record: ResultRecord
    score: Score


def iter_scored(
    config: ExperimentConfig,
    *,
    arms: Sequence[str] | None = None,
    aliases: AliasMap | Literal["catalog"] | None = "catalog",
) -> Iterator[Scored]:
    """Every selected (arm, golden item) with a record, scored deterministically as summarize
    does by default (with the catalog alias map, no resolver), in arm then qid order."""
    amap = catalog_alias_map() if isinstance(aliases, str) else aliases
    items = config.filters.apply(load_golden(config.golden_path))
    for arm in arms or config.arm_ids:
        config.arm(arm)  # unknown arm → RunnerError
        records = load_arm_records(config.arm_file(arm), exp=config.name, arm=arm)
        for item in items:
            record = records.get(item.qid)
            if record is not None:
                yield Scored(arm, item, record, score_item(item, record, aliases=amap).score)


def collect_items(
    config: ExperimentConfig, *, all_items: bool = False, arms: Sequence[str] | None = None
) -> list[JudgeItem]:
    """The items to judge: the default selection, or (``all_items``) every answered item."""
    out: list[JudgeItem] = []
    for s in iter_scored(config, arms=arms):
        if s.record.answer is None:
            continue
        aspect = default_aspect(s.item, s.score)
        if aspect is None and all_items:
            aspect = "answer"
        if aspect is not None:
            out.append(make_item(s.item, s.record, aspect, deterministic=s.score.correct))
    return out


# ---------------------------------------------------------------------------------------------
# Stratified sampling (replicate subsets, the H3 sample)
# ---------------------------------------------------------------------------------------------


def stratified_sample[T](
    entries: Sequence[T],
    n: int,
    *,
    stratum: Callable[[T], Hashable],
    seed: int,
    distinct: Callable[[T], Hashable] | None = None,
) -> list[T]:
    """Up to ``n`` entries spread as evenly as possible over strata, in random order.

    Round-robin over the strata (in a seeded random order, so the remainder of an uneven split
    does not always favour the same strata), drawing a seeded random member each time. With
    ``distinct``, a member whose ``distinct`` value was already drawn is taken only when its
    stratum has nothing else left (e.g. prefer different questions). Deterministic for a given
    input order and seed.
    """
    if n < 0:
        raise ValueError("n must be >= 0")
    rng = random.Random(seed)
    groups: dict[Hashable, list[T]] = {}
    for entry in entries:
        groups.setdefault(stratum(entry), []).append(entry)
    order = sorted(groups, key=repr)
    for key in order:
        rng.shuffle(groups[key])
    rng.shuffle(order)
    picked: list[T] = []
    used: set[Hashable] = set()
    while len(picked) < n and any(groups.values()):
        for key in order:
            if len(picked) >= n:
                break
            group = groups[key]
            if not group:
                continue
            index = 0
            if distinct is not None:
                index = next((j for j, e in enumerate(group) if distinct(e) not in used), 0)
            entry = group.pop(index)
            picked.append(entry)
            if distinct is not None:
                used.add(distinct(entry))
    rng.shuffle(picked)
    return picked


def _by_type_and_arm(item: JudgeItem) -> tuple[str, str]:
    return (item.type, item.arm)


# ---------------------------------------------------------------------------------------------
# Batching and output validation
# ---------------------------------------------------------------------------------------------


def replicate_seed(seed: int, replicate: int) -> int:
    return seed + replicate


def opaque_key(seed: int, item: JudgeItem) -> str:
    """A short key that says nothing about the arm, the qid or the order."""
    return "k" + _sha256(f"{seed}|{item.arm}|{item.qid}")[:8]


@dataclass(frozen=True)
class Batch:
    batch_id: str
    entries: tuple[tuple[str, JudgeItem], ...]  # (opaque key, item) in prompt order

    @property
    def keys(self) -> list[str]:
        return [k for k, _ in self.entries]


def plan_batches(
    items: Sequence[JudgeItem], *, batch_size: int, seed: int, replicate: int = 0
) -> list[Batch]:
    """Shuffle with ``seed + replicate`` and pack into batches of at most ``batch_size``, never
    two answers to the same question in one batch (greedy, in shuffled order)."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    keys = [i.key for i in items]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate (arm, qid) in the items to judge")
    rseed = replicate_seed(seed, replicate)
    rng = random.Random(rseed)
    pending = sorted(items, key=lambda i: i.key)
    rng.shuffle(pending)
    batches: list[Batch] = []
    while pending:
        chosen: list[JudgeItem] = []
        rest: list[JudgeItem] = []
        qids: set[str] = set()
        for item in pending:
            if len(chosen) < batch_size and item.qid not in qids:
                chosen.append(item)
                qids.add(item.qid)
            else:
                rest.append(item)
        entries = tuple((opaque_key(rseed, i), i) for i in chosen)
        if len({k for k, _ in entries}) != len(entries):  # 32-bit keys: practically never
            raise RuntimeError("opaque key collision; change the seed")
        batches.append(Batch(f"r{replicate}-b{len(batches):03d}", entries))
        pending = rest
    return batches


class MalformedBatchError(ValueError):
    """The judge's reply does not give exactly one valid judgment per key."""


def parse_batch_output(structured: Any, keys: Sequence[str]) -> dict[str, tuple[JudgeLabel, str]]:
    """``{key: (label, rationale)}``, or :class:`MalformedBatchError` naming every problem."""
    if not isinstance(structured, Mapping) or not isinstance(structured.get("judgments"), list):
        raise MalformedBatchError("the reply is not an object with a 'judgments' list")
    expected = set(keys)
    seen: Counter[str] = Counter()
    parsed: dict[str, tuple[JudgeLabel, str]] = {}
    problems: list[str] = []
    for entry in structured["judgments"]:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("key"), str):
            problems.append("an entry without a string 'key'")
            continue
        key = entry["key"].strip()
        seen[key] += 1
        raw = entry.get("label")
        label = _LABEL_WORDS.get(raw.strip().lower()) if isinstance(raw, str) else None
        if label is None:
            problems.append(f"key {key}: label {raw!r} is not c, p or i")
            continue
        rationale = entry.get("rationale")
        parsed[key] = (label, rationale.strip() if isinstance(rationale, str) else "")
    missing = sorted(expected - set(seen))
    unknown = sorted(set(seen) - expected)
    duplicated = sorted(k for k, n in seen.items() if n > 1)
    if missing:
        problems.append(f"missing keys {missing}")
    if unknown:
        problems.append(f"keys not in the batch {unknown}")
    if duplicated:
        problems.append(f"keys returned more than once {duplicated}")
    if problems:
        raise MalformedBatchError("; ".join(problems))
    return parsed


# ---------------------------------------------------------------------------------------------
# Judgments and their file
# ---------------------------------------------------------------------------------------------


class Judgment(BaseModel):
    """One stored judgment (a line of ``judgments.jsonl``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    exp: str
    arm: str
    qid: str
    type: QuestionType
    aspect: Aspect
    replicate: int = Field(ge=0)
    label: JudgeLabel
    rationale: str
    deterministic: bool | None  # deterministic verdict when judged (None: the judge decides)
    input_sha256: str
    key: str
    batch_id: str
    position: int = Field(ge=0)
    batch_size: int = Field(ge=1)
    seed: int  # the replicate's shuffle seed
    attempt: int = Field(ge=0)  # 0: first call, 1: the retry after an invalid reply
    prompt_id: str
    prompt_sha256: str
    model: str
    resolved_model: str
    effort: str | None
    cli_version: str
    cache_hit: bool
    judged_at: str

    @property
    def store_key(self) -> tuple[str, str, int]:
        return (self.arm, self.qid, self.replicate)

    @property
    def correct(self) -> bool:
        return self.label == "c"


def judgments_path(config: ExperimentConfig) -> Path:
    return config.results_dir / JUDGMENTS_FILE


class JudgmentStore:
    """Append-only JSONL of judgments; a torn last line (killed process) is ignored."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def load(self) -> list[Judgment]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").split("\n")
        out: list[Judgment] = []
        for lineno, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                out.append(Judgment.model_validate_json(line))
            except ValueError as exc:
                if lineno == len(lines):  # no trailing newline: an interrupted append
                    log.warning("%s: ignoring a truncated last line", self.path)
                    continue
                raise ValueError(f"{self.path}:{lineno}: {exc}") from exc
        return out

    def latest(self) -> dict[tuple[str, str, int], Judgment]:
        return {j.store_key: j for j in self.load()}

    def append(self, judgment: Judgment) -> None:
        line = json.dumps(judgment.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._repair_tail()
            with self.path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(line + "\n")
                fh.flush()

    def _repair_tail(self) -> None:
        """A last line without a newline is cut if it does not parse (a killed append) and
        completed with a newline if it does, so appends never glue onto or bury it."""
        if not self.path.exists():
            return
        data = self.path.read_bytes()
        if not data or data.endswith(b"\n"):
            return
        head, _, tail = data.rpartition(b"\n")
        try:
            Judgment.model_validate_json(tail)
        except ValueError:
            log.warning("%s: cutting a truncated last line", self.path)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_bytes(head + b"\n" if head else b"")
            tmp.replace(self.path)
        else:
            with self.path.open("ab") as fh:
                fh.write(b"\n")


# ---------------------------------------------------------------------------------------------
# The judge
# ---------------------------------------------------------------------------------------------


@dataclass
class JudgeRun:
    judgments: list[Judgment] = field(default_factory=list)
    failed: list[JudgeItem] = field(default_factory=list)
    calls: int = 0
    live_calls: int = 0
    n_batches: int = 0


class Judge:
    """Grades :class:`JudgeItem` batches through the ``judge`` role (cached, ledgered)."""

    def __init__(
        self,
        client: LLMClient,
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        workers: int = DEFAULT_WORKERS,
        version: int = PROMPT_VERSION,
        role: str = ROLE,
    ) -> None:
        if batch_size < 1 or workers < 1:
            raise ValueError("batch_size and workers must be >= 1")
        self.client = client
        self.batch_size = batch_size
        self.workers = workers
        self.role = role
        self.system: Prompt = load_prompt(SYSTEM_PROMPT, version)
        self.batch_prompt: Prompt = load_prompt(BATCH_PROMPT, version)
        spec = client.settings.role(role)
        self.model = spec.model
        self.effort = spec.effort
        self._lock = threading.Lock()

    @property
    def prompt_id(self) -> str:
        return f"{self.system.id}+{self.batch_prompt.id}"

    @property
    def prompt_sha256(self) -> str:
        return _sha256(self.system.sha256 + self.batch_prompt.sha256)

    def is_current(self, judgment: Judgment, item: JudgeItem) -> bool:
        """Whether a stored judgment still applies to ``item`` (same input, prompt and model)."""
        return (
            judgment.input_sha256 == item.input_sha256
            and judgment.prompt_id == self.prompt_id
            and judgment.model == self.model
        )

    def render(self, batch: Batch, note: str = "") -> str:
        items = [item.payload(key) for key, item in batch.entries]
        return self.batch_prompt.render(
            batch_id=batch.batch_id,
            n_items=str(len(items)),
            items=json.dumps(items, ensure_ascii=False, indent=1),
            note=note,
        )

    def _call(self, batch: Batch, note: str) -> LLMResult:
        request = self.client.request_for(
            self.role, self.render(batch, note), system=self.system.text, json_schema=OUTPUT_SCHEMA
        )
        result = self.client.complete(request, role=self.role)
        return result

    def _grade(
        self, batch: Batch, *, exp: str, replicate: int, seed: int, run: JudgeRun
    ) -> tuple[list[Judgment], list[JudgeItem]]:
        note = ""
        for attempt in range(2):
            try:
                result = self._call(batch, note)
            except (QuotaPausedError, ReplayMissError):
                raise
            except Exception as exc:  # a CLI failure: retry the same request (not cached)
                log.warning("judge batch %s: call failed: %s", batch.batch_id, exc)
                with self._lock:
                    run.calls += 1
                    run.live_calls += 1
                continue
            with self._lock:
                run.calls += 1
                run.live_calls += 0 if result.cache_hit else 1
            try:
                parsed = parse_batch_output(result.response.structured, batch.keys)
            except MalformedBatchError as exc:
                log.warning("judge batch %s: invalid reply: %s", batch.batch_id, exc)
                note = (
                    f"\nYour previous reply to this batch was invalid ({exc}). Return exactly "
                    f"one judgment for each of the {len(batch.entries)} keys, copying each key "
                    "exactly."
                )
                continue
            return [
                self._judgment(
                    item,
                    key,
                    parsed[key],
                    batch=batch,
                    position=position,
                    exp=exp,
                    replicate=replicate,
                    seed=seed,
                    attempt=attempt,
                    result=result,
                )
                for position, (key, item) in enumerate(batch.entries)
            ], []
        if len(batch.entries) == 1:
            item = batch.entries[0][1]
            log.error("judge: no valid judgment for %s/%s (%s)", item.arm, item.qid, batch.batch_id)
            return [], [item]
        mid = (len(batch.entries) + 1) // 2
        judged: list[Judgment] = []
        failed: list[JudgeItem] = []
        for suffix, part in (("a", batch.entries[:mid]), ("b", batch.entries[mid:])):
            j, f = self._grade(
                Batch(batch.batch_id + suffix, part),
                exp=exp,
                replicate=replicate,
                seed=seed,
                run=run,
            )
            judged += j
            failed += f
        return judged, failed

    def _judgment(
        self,
        item: JudgeItem,
        key: str,
        verdict: tuple[JudgeLabel, str],
        *,
        batch: Batch,
        position: int,
        exp: str,
        replicate: int,
        seed: int,
        attempt: int,
        result: LLMResult,
    ) -> Judgment:
        label, rationale = verdict
        return Judgment(
            exp=exp,
            arm=item.arm,
            qid=item.qid,
            type=item.type,
            aspect=item.aspect,
            replicate=replicate,
            label=label,
            rationale=rationale,
            deterministic=item.deterministic,
            input_sha256=item.input_sha256,
            key=key,
            batch_id=batch.batch_id,
            position=position,
            batch_size=len(batch.entries),
            seed=replicate_seed(seed, replicate),
            attempt=attempt,
            prompt_id=self.prompt_id,
            prompt_sha256=self.prompt_sha256,
            model=self.model,
            resolved_model=result.response.model,
            effort=self.effort,
            cli_version=self.client.cli_version,
            cache_hit=result.cache_hit,
            judged_at=_now(),
        )

    def judge(
        self,
        items: Sequence[JudgeItem],
        *,
        replicate: int = 0,
        seed: int = DEFAULT_SEED,
        exp: str = "",
        on_judgment: Callable[[Judgment], None] | None = None,
    ) -> JudgeRun:
        """Grade ``items`` as one replicate. ``on_judgment`` is called (under a lock) for each
        judgment as its batch finishes, e.g. to append it to the store. A quota pause stops new
        batches, lets running ones finish, then re-raises; a re-run resumes."""
        batches = plan_batches(items, batch_size=self.batch_size, seed=seed, replicate=replicate)
        run = JudgeRun(n_batches=len(batches))
        sink = threading.Lock()

        def work(batch: Batch) -> None:
            judged, failed = self._grade(batch, exp=exp, replicate=replicate, seed=seed, run=run)
            with sink:
                for j in judged:
                    if on_judgment is not None:
                        on_judgment(j)
                run.judgments.extend(judged)
                run.failed.extend(failed)

        stop: BaseException | None = None
        with ThreadPoolExecutor(max_workers=max(1, min(self.workers, len(batches) or 1))) as pool:
            futures: list[Future[None]] = [pool.submit(work, b) for b in batches]
            for future in as_completed(futures):
                if future.cancelled():
                    continue
                exc = future.exception()
                if exc is not None and stop is None:
                    stop = exc
                    for other in futures:
                        other.cancel()
        if stop is not None:
            raise stop
        return run


# ---------------------------------------------------------------------------------------------
# Experiment-level run
# ---------------------------------------------------------------------------------------------


@dataclass
class ReplicatePlan:
    replicate: int
    n_items: int
    n_done: int
    n_to_judge: int
    n_batches: int
    judged: int = 0
    failed: int = 0


@dataclass
class JudgeReport:
    exp: str
    path: Path
    prompt_id: str
    model: str
    effort: str | None
    replicates: list[ReplicatePlan]
    calls: int = 0
    live_calls: int = 0
    dry_run: bool = False


def run_judge(
    config: ExperimentConfig,
    client: LLMClient,
    *,
    all_items: bool = False,
    replicates: int = 1,
    subset: int | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = DEFAULT_SEED,
    workers: int = DEFAULT_WORKERS,
    arms: Sequence[str] | None = None,
    dry_run: bool = False,
    path: Path | None = None,
) -> JudgeReport:
    """Judge an experiment (see the module docstring); resumable, writes as it goes."""
    if replicates < 1:
        raise ValueError("replicates must be >= 1")
    judge = Judge(client, batch_size=batch_size, workers=workers)
    store = JudgmentStore(path or judgments_path(config))
    existing = store.latest()
    items = collect_items(config, all_items=all_items, arms=arms)
    rep_items = (
        items
        if subset is None
        else stratified_sample(items, subset, stratum=_by_type_and_arm, seed=seed)
    )
    report = JudgeReport(
        exp=config.name,
        path=store.path,
        prompt_id=judge.prompt_id,
        model=judge.model,
        effort=judge.effort,
        replicates=[],
        dry_run=dry_run,
    )
    for replicate in range(replicates):
        pool = items if replicate == 0 else rep_items
        todo = [
            i
            for i in pool
            if not (
                (j := existing.get((i.arm, i.qid, replicate))) is not None
                and judge.is_current(j, i)
            )
        ]
        n_batches = len(plan_batches(todo, batch_size=batch_size, seed=seed, replicate=replicate))
        plan = ReplicatePlan(replicate, len(pool), len(pool) - len(todo), len(todo), n_batches)
        report.replicates.append(plan)
        if dry_run or not todo:
            continue
        run = judge.judge(
            todo, replicate=replicate, seed=seed, exp=config.name, on_judgment=store.append
        )
        plan.judged, plan.failed = len(run.judgments), len(run.failed)
        report.calls += run.calls
        report.live_calls += run.live_calls
    return report


# ---------------------------------------------------------------------------------------------
# From judgments to verdicts
# ---------------------------------------------------------------------------------------------


def final_labels(
    judgments: Iterable[Judgment], *, policy: Policy = "first"
) -> dict[tuple[str, str], Judgment]:
    """One judgment per (arm, qid): replicate 0 (or the lowest replicate present) for
    ``"first"``; for ``"majority"`` the lowest-replicate judgment carrying the most frequent
    label (a tie keeps the lowest replicate's label)."""
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    groups: dict[tuple[str, str], list[Judgment]] = {}
    for j in judgments:
        groups.setdefault((j.arm, j.qid), []).append(j)
    out: dict[tuple[str, str], Judgment] = {}
    for key, group in groups.items():
        group.sort(key=lambda j: j.replicate)
        first = group[0]
        if policy == "first" or len(group) == 1:
            out[key] = first
            continue
        counts = Counter(j.label for j in group)
        top = max(counts.values())
        winners = {label for label, n in counts.items() if n == top}
        label = first.label if first.label in winners else None
        out[key] = first if label is not None else next(j for j in group if j.label in winners)
    return out


def judged_mapping(
    judgments: Iterable[Judgment], *, policy: Policy = "first"
) -> dict[tuple[str, str], bool]:
    """``{(arm, qid): correct}`` for :func:`~cardpilot.evaluation.summarize.summarize`: the items
    the judge decides (``aspect="answer"`` with no deterministic verdict). ``c`` → True."""
    return {
        key: j.correct
        for key, j in final_labels(judgments, policy=policy).items()
        if j.aspect == "answer" and j.deterministic is None
    }


def current_judgments(
    config: ExperimentConfig, *, path: Path | None = None, arms: Sequence[str] | None = None
) -> tuple[list[Judgment], int]:
    """The stored judgments that still match the experiment's current records (latest per
    (arm, qid, replicate)), and how many stale ones were dropped."""
    current = {i.key: i for i in collect_items(config, all_items=True, arms=arms)}
    latest = JudgmentStore(path or judgments_path(config)).latest()
    kept: list[Judgment] = []
    stale = 0
    for j in latest.values():
        item = current.get((j.arm, j.qid))
        if item is None or item.input_sha256 != j.input_sha256:
            stale += 1
            continue
        kept.append(j)
    return kept, stale


def load_judged(
    config: ExperimentConfig, *, policy: Policy = "first", path: Path | None = None
) -> dict[tuple[str, str], bool]:
    """The ``judged`` argument for ``summarize(config, judged=...)``, from the current judgments."""
    return judged_mapping(current_judgments(config, path=path)[0], policy=policy)


# ---------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------


def _nan_to_none(value: float) -> float | None:
    return None if math.isnan(value) else round(value, 6)


def _interval(ci: Interval) -> dict[str, float | None]:
    return {
        "estimate": _nan_to_none(ci.estimate),
        "low": _nan_to_none(ci.low),
        "high": _nan_to_none(ci.high),
    }


def _agreement_dict(res: AgreementResult) -> dict[str, Any]:
    return {
        "n": res.n,
        "n_excluded": res.n_excluded,
        "labels": list(res.labels),
        "percent_agreement": _interval(res.percent_agreement),
        "kappa": _interval(res.kappa),
        "pi": _interval(res.pi),
        "n_resamples": res.n_resamples,
        "n_valid_resamples": res.n_valid_resamples,
        "seed": res.seed,
    }


def _label_counts(labels: Sequence[str]) -> dict[str, Any]:
    n = len(labels)
    counts: dict[str, int] = {label: sum(x == label for x in labels) for label in JUDGE_LABELS}
    return {
        "n": n,
        **counts,
        "accuracy": round(counts["c"] / n, 6) if n else None,
        "partial_credit": round(sum(PARTIAL_CREDIT[x] for x in labels) / n, 6) if n else None,
    }


def _binary(labels: Sequence[str]) -> list[str]:
    return ["correct" if x == "c" else "not_correct" for x in labels]


def retest_agreement(judgments: Iterable[Judgment]) -> list[dict[str, Any]]:
    """Agreement between each pair of replicates on the (arm, qid) items both judged: the
    three-way labels and correct-vs-not (what accuracy uses)."""
    by_rep: dict[int, dict[tuple[str, str], str]] = {}
    for j in judgments:
        by_rep.setdefault(j.replicate, {})[(j.arm, j.qid)] = j.label
    out: list[dict[str, Any]] = []
    for r1, r2 in itertools.combinations(sorted(by_rep), 2):
        common = sorted(set(by_rep[r1]) & set(by_rep[r2]))
        if not common:
            continue
        a = [by_rep[r1][k] for k in common]
        b = [by_rep[r2][k] for k in common]
        kwargs: dict[str, Any] = {
            "exclude": (),
            "n_resamples": AGREEMENT_RESAMPLES,
            "seed": AGREEMENT_SEED,
        }
        out.append(
            {
                "replicates": [r1, r2],
                "labels": _agreement_dict(agreement(a, b, **kwargs)),
                "correct_vs_not": _agreement_dict(agreement(_binary(a), _binary(b), **kwargs)),
            }
        )
    return out


def build_report(
    config: ExperimentConfig,
    *,
    policy: Policy = "first",
    path: Path | None = None,
    arms: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Judge results per arm (judge-decided accuracy, partial credit, T5 explanations,
    agreement with the deterministic scorer on ``--all`` items) and test–retest agreement."""
    scored = list(iter_scored(config, arms=arms))
    judgments, stale = current_judgments(config, path=path, arms=arms)
    finals = final_labels(judgments, policy=policy)
    arms_out: dict[str, Any] = {}
    for arm in arms or config.arm_ids:
        mine = [s for s in scored if s.arm == arm]
        pending = [s for s in mine if s.score.needs_judge and s.record.answer is not None]
        decided_t5 = [s for s in mine if s.item.type == "T5" and s.score.correct is not None]
        core_ok = [s for s in decided_t5 if s.score.correct]
        judge_scored: dict[str, Any] = {"n_pending": len(pending), "by_type": {}}
        labels_all: list[str] = []
        for qtype in QUESTION_TYPES:
            labels = [
                finals[(arm, s.item.qid)].label
                for s in pending
                if s.item.type == qtype and (arm, s.item.qid) in finals
            ]
            if labels or any(s.item.type == qtype for s in pending):
                judge_scored["by_type"][qtype] = _label_counts(labels)
            labels_all += labels
        judge_scored["overall"] = _label_counts(labels_all)
        judge_scored["n_unjudged"] = len(pending) - len(labels_all)

        expl = [
            finals[(arm, s.item.qid)].label
            for s in core_ok
            if (arm, s.item.qid) in finals and finals[(arm, s.item.qid)].aspect == "explanation"
        ]
        t5: dict[str, Any] = {
            "n_decided": len(decided_t5),
            "n_core_correct": len(core_ok),
            "explanations": _label_counts(expl),
            "core_accuracy": round(len(core_ok) / len(decided_t5), 6) if decided_t5 else None,
            "strict_accuracy": (
                round(sum(x == "c" for x in expl) / len(decided_t5), 6)
                if decided_t5 and len(expl) == len(core_ok)
                else None  # some core-correct explanations are not judged yet
            ),
        }

        calib = [
            (j.correct, bool(j.deterministic))
            for (a, _), j in finals.items()
            if a == arm and j.aspect == "answer" and j.deterministic is not None
        ]
        arms_out[arm] = {
            "judge_scored": judge_scored,
            "t5_explanation": t5,
            "vs_deterministic": {
                "n": len(calib),
                "agree": sum(x == y for x, y in calib),
                "percent_agreement": (
                    round(sum(x == y for x, y in calib) / len(calib), 6) if calib else None
                ),
            },
        }
    return {
        "exp": config.name,
        "generated_at": _now(),
        "policy": policy,
        "label_to_accuracy": "c = correct; p, i = not correct; partial credit c=1, p=0.5, i=0",
        "n_judgments": len(judgments),
        "n_stale_judgments": stale,
        "replicates": sorted({j.replicate for j in judgments}),
        "prompt_ids": sorted({j.prompt_id for j in judgments}),
        "models": sorted({j.resolved_model for j in judgments}),
        "cli_versions": sorted({j.cli_version for j in judgments}),
        "arms": arms_out,
        "test_retest": retest_agreement(judgments),
    }


def write_json(path: Path, data: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


# ---------------------------------------------------------------------------------------------
# H3 calibration: the labeling queue, human labels, agreement
# ---------------------------------------------------------------------------------------------


def item_key(exp: str, arm: str, qid: str) -> str:
    """The blind id of one (experiment, arm, question) answer in the H3 files."""
    return "h3-" + _sha256(f"{exp}|{arm}|{qid}")[:12]


class QueueItem(BaseModel):
    """One line of the H3 labeling queue. Blind by construction: no arm, qid, system
    citations or judge label; ``item_key`` is a hash of (exp, arm, qid)."""

    model_config = ConfigDict(extra="forbid")

    item_key: str
    exp: str
    round: int = Field(ge=1)
    position: int = Field(ge=0)
    type: QuestionType
    aspect: Aspect
    instructions: str | None  # set for explanation-only items
    question: str
    reference_answer: str
    reference_value: AnswerValue
    reference_unanswerable: bool
    system_answer: str
    system_value: AnswerValue
    system_abstained: bool
    evidence_ids: list[str]  # gold evidence, shown on demand
    answer_sha256: str  # JudgeItem.input_sha256: the labeled answer must match the judged one
    seed: int
    sampled_at: str


class HumanLabel(BaseModel):
    """One line of ``evals/human_labels/judge_calibration.jsonl``. The latest ``labeled_at`` per
    (item_key, annotator) wins, so a relabel is a new line."""

    model_config = ConfigDict(extra="forbid")

    item_key: str
    label: HumanLabelValue
    annotator: str = Field(min_length=1)
    labeled_at: datetime
    exp: str | None = None
    round: int | None = Field(default=None, ge=1)
    note: str | None = None


def _read_jsonl[M: BaseModel](path: Path, model: type[M]) -> list[M]:
    if not path.exists():
        return []
    out: list[M] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                out.append(model.model_validate_json(line))
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from exc
    return out


def load_queue(path: Path = QUEUE_FILE) -> list[QueueItem]:
    return _read_jsonl(path, QueueItem)


def load_human_labels(path: Path = HUMAN_LABELS_FILE) -> list[HumanLabel]:
    return _read_jsonl(path, HumanLabel)


def latest_human_labels(labels: Iterable[HumanLabel]) -> dict[tuple[str, str], HumanLabel]:
    """``{(item_key, annotator): label}``, the latest ``labeled_at`` winning."""
    out: dict[tuple[str, str], HumanLabel] = {}
    for label in sorted(labels, key=lambda x: x.labeled_at):
        out[(label.item_key, label.annotator)] = label
    return out


def draw_h3_sample(
    config: ExperimentConfig,
    *,
    n: int = H3_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    round_: int = 1,
    exclude: Iterable[str] = (),
    arms: Sequence[str] | None = None,
) -> list[QueueItem]:
    """The H3 labeling sample: ``n`` judge-graded items (the default judge selection: free-text
    answers and T5 explanations), spread evenly over type × arm, preferring different questions,
    in random order. ``exclude`` = item keys already queued (round 2 draws fresh items)."""
    skip = set(exclude)
    pool = [
        i
        for i in collect_items(config, all_items=False, arms=arms)
        if item_key(config.name, i.arm, i.qid) not in skip
    ]
    round_seed = seed + round_ - 1
    picked = stratified_sample(
        pool, n, stratum=_by_type_and_arm, seed=round_seed, distinct=lambda i: i.qid
    )
    when = _now()
    return [
        QueueItem(
            item_key=item_key(config.name, i.arm, i.qid),
            exp=config.name,
            round=round_,
            position=pos,
            type=i.type,
            aspect=i.aspect,
            instructions=EXPLANATION_NOTE if i.aspect == "explanation" else None,
            question=i.question,
            reference_answer=i.reference,
            reference_value=i.reference_value,
            reference_unanswerable=i.reference_unanswerable,
            system_answer=i.answer,
            system_value=i.value,
            system_abstained=i.abstained,
            evidence_ids=list(i.evidence_ids),
            answer_sha256=i.input_sha256,
            seed=round_seed,
            sampled_at=when,
        )
        for pos, i in enumerate(picked)
    ]


def write_queue(path: Path, items: Sequence[QueueItem], *, append: bool = False) -> Path:
    """Write (or append) queue items, one canonical JSON object per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = "".join(
        json.dumps(i.model_dump(mode="json"), sort_keys=True, ensure_ascii=False) + "\n"
        for i in items
    )
    if append:
        with path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(lines)
    else:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(lines, encoding="utf-8", newline="\n")
        tmp.replace(path)
    return path


AgreementVerdict = Literal["accept", "accept_with_caveat", "revise_rubric", "undefined"]


def agreement_verdict(kappa: float) -> AgreementVerdict:
    """H3 thresholds on Cohen's κ (point estimate)."""
    if math.isnan(kappa):
        return "undefined"
    if kappa >= ACCEPT_KAPPA:
        return "accept"
    if kappa >= CAVEAT_KAPPA:
        return "accept_with_caveat"
    return "revise_rubric"


def compute_agreement(
    config: ExperimentConfig,
    *,
    labels_path: Path = HUMAN_LABELS_FILE,
    queue_path: Path = QUEUE_FILE,
    judgments: Sequence[Judgment] | None = None,
    annotator: str | None = None,
    policy: Policy = "first",
    rounds: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Judge vs human on the H3 items: Cohen's κ and Scott's π with bootstrap CIs (``u``
    excluded), percent agreement, the correct-vs-not agreement, the confusion matrix, the
    disagreements, and the H3 verdict."""
    if judgments is None:
        judgments = current_judgments(config)[0]
    finals = final_labels(judgments, policy=policy)
    by_key = {item_key(config.name, a, q): j for (a, q), j in finals.items()}
    queue = {q.item_key: q for q in load_queue(queue_path) if q.exp == config.name}

    latest = latest_human_labels(load_human_labels(labels_path))
    mine = {k: v for k, v in latest.items() if k[0] in by_key or k[0] in queue}
    annotators = sorted({a for _, a in mine})
    if annotator is None:
        if len(annotators) > 1:
            raise ValueError(f"several annotators {annotators}: choose one with --annotator")
        annotator = annotators[0] if annotators else None
    human = {k: v for (k, a), v in mine.items() if a == annotator}
    if rounds is not None:
        wanted = set(rounds)
        human = {k: v for k, v in human.items() if k in queue and queue[k].round in wanted}

    pairs: list[tuple[str, HumanLabel, Judgment]] = []
    no_judgment: list[str] = []
    stale: list[str] = []
    for key in sorted(human):
        j = by_key.get(key)
        if j is None:
            no_judgment.append(key)
            continue
        q = queue.get(key)
        if q is not None and q.answer_sha256 != j.input_sha256:
            stale.append(key)
            continue
        pairs.append((key, human[key], j))

    h = [p[1].label for p in pairs]
    m = [p[2].label for p in pairs]
    n_unsure = sum(x == "u" for x in h)
    result: dict[str, Any] = {
        "exp": config.name,
        "generated_at": _now(),
        "annotator": annotator,
        "policy": policy,
        "n_human_labels": len(human),
        "n_paired": len(pairs),
        "n_unsure": n_unsure,
        "n_without_judgment": len(no_judgment),
        "n_stale": len(stale),
        "thresholds": {"accept": ACCEPT_KAPPA, "accept_with_caveat": CAVEAT_KAPPA},
    }
    if len(pairs) - n_unsure < 1:
        result.update(verdict="undefined", note="no paired labels (excluding 'u') yet")
        return result
    kwargs: dict[str, Any] = {
        "exclude": ("u",),
        "n_resamples": AGREEMENT_RESAMPLES,
        "seed": AGREEMENT_SEED,
    }
    labels = agreement(h, m, **kwargs)
    kept = [(x, y) for x, y in zip(h, m, strict=True) if x != "u"]
    binary = agreement(
        _binary([x for x, _ in kept]), _binary([y for _, y in kept]), exclude=(), seed=0
    )
    confusion = {
        hl: {jl: sum(1 for x, y in kept if x == hl and y == jl) for jl in JUDGE_LABELS}
        for hl in JUDGE_LABELS
    }
    by_type: dict[str, Any] = {}
    for _key, hl, j in pairs:
        if hl.label == "u":
            continue
        slot = by_type.setdefault(j.type, {"n": 0, "agree": 0})
        slot["n"] += 1
        slot["agree"] += int(hl.label == j.label)
    result.update(
        labels=_agreement_dict(labels),
        correct_vs_not=_agreement_dict(binary),
        confusion_human_rows_judge_cols=confusion,
        by_type=by_type,
        verdict=agreement_verdict(labels.kappa.estimate),
        disagreements=[
            {
                "item_key": key,
                "type": j.type,
                "aspect": j.aspect,
                "human": hl.label,
                "judge": j.label,
                "judge_rationale": j.rationale,
                "human_note": hl.note,
            }
            for key, hl, j in pairs
            if hl.label != "u" and hl.label != j.label
        ],
    )
    return result
