"""Golden-set and result-record contracts, with JSONL I/O.

* :class:`GoldenItem`: one benchmark question with its gold answer, gold evidence and the stores
  that hold that evidence; ``evals/golden/<version>/*.jsonl``.
* :class:`ResultRecord`: one (experiment, arm, question) outcome written by the runner.

Both forbid unknown fields, so a typo in a builder fails loudly instead of silently dropping a
field. A frozen golden set is identified by :func:`golden_sha256`, the sha256 of its canonical
JSONL (items sorted by ``qid``, keys sorted, compact separators, UTF-8); :func:`save_golden`
writes exactly that form, so ``sha256sum`` of the file gives the same hash.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path
from typing import Any, Final, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cardpilot.agent.state import Answer, AnswerValue, Store, is_evidence_id

QuestionType = Literal["T1", "T2", "T3", "T4", "T5", "T6"]
QUESTION_TYPES: Final[tuple[QuestionType, ...]] = get_args(QuestionType)

ValueType = Literal["number", "set", "bool", "text", "date", "none"]
VALUE_TYPES: Final[tuple[ValueType, ...]] = get_args(ValueType)

DEFAULT_REL_TOLERANCE: Final = 0.005  # ±0.5% (T3)

QID: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]*")


class Gold(BaseModel):
    """The gold label of a golden item.

    ``value`` must fit ``value_type``: number → int/float, set → list of strings, bool → bool,
    date → ISO ``YYYY-MM-DD`` string, text → string (scored by exact match after normalisation)
    or ``None`` (free text, scored by the judge against ``answer``), none → ``None``.
    ``value_type == "none"`` exactly when ``abstain`` (the item is unanswerable).
    ``tolerance`` is the relative tolerance for numbers (``None`` = ±0.5%).
    """

    model_config = ConfigDict(extra="forbid")

    answer: str
    value: AnswerValue = None
    value_type: ValueType
    tolerance: float | None = Field(default=None, ge=0)
    evidence_ids: list[str] = Field(default_factory=list)
    stores: list[Store] = Field(default_factory=list)
    abstain: bool = False

    @field_validator("evidence_ids")
    @classmethod
    def _evidence_ids_well_formed(cls, ids: list[str]) -> list[str]:
        bad = [i for i in ids if not is_evidence_id(i)]
        if bad:
            raise ValueError(f"malformed evidence ids: {bad}")
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate evidence ids")
        return ids

    @field_validator("stores")
    @classmethod
    def _stores_unique(cls, stores: list[Store]) -> list[Store]:
        if len(set(stores)) != len(stores):
            raise ValueError("duplicate stores")
        return stores

    @model_validator(mode="after")
    def _value_fits_type(self) -> Gold:
        v, vt = self.value, self.value_type
        ok = {
            "number": isinstance(v, int | float) and not isinstance(v, bool),
            "set": isinstance(v, list),
            "bool": isinstance(v, bool),
            "date": isinstance(v, str) and _is_iso_date(v),
            "text": v is None or isinstance(v, str),
            "none": v is None,
        }[vt]
        if not ok:
            raise ValueError(f"value {v!r} does not fit value_type {vt!r}")
        if self.abstain != (vt == "none"):
            raise ValueError("value_type 'none' is used exactly for abstain items")
        if self.tolerance is not None and vt != "number":
            raise ValueError("tolerance applies to numbers only")
        return self

    @property
    def rel_tolerance(self) -> float:
        return DEFAULT_REL_TOLERANCE if self.tolerance is None else self.tolerance


def _is_iso_date(text: str) -> bool:
    try:
        date.fromisoformat(text)
    except ValueError:
        return False
    return len(text) == 10


class GoldenItem(BaseModel):
    """One golden-set question. T6 items, and only they, are abstain items.

    ``template_id`` is the generating template (``None`` for LLM-drafted T1/T4 items, which are
    clustered by source document instead); ``source_ids`` are the source documents
    (``data/manifests/sources.yaml``) the gold evidence comes from.
    """

    model_config = ConfigDict(extra="forbid")

    qid: str
    type: QuestionType
    question: str = Field(min_length=1)
    gold: Gold
    template_id: str | None = None
    source_ids: list[str] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)

    @field_validator("qid")
    @classmethod
    def _qid_format(cls, qid: str) -> str:
        if not QID.fullmatch(qid):
            raise ValueError(f"bad qid {qid!r}")
        return qid

    @model_validator(mode="after")
    def _t6_iff_abstain(self) -> GoldenItem:
        if (self.type == "T6") != self.gold.abstain:
            raise ValueError("gold.abstain must be true exactly for T6 items")
        return self

    def cluster_key(self, by: Literal["template", "source"] = "template") -> str:
        """Clustering unit for cluster-robust SEs.

        ``template``: the template id, falling back to the source documents, then the qid
        (a singleton cluster). ``source``: the sorted source ids, falling back to the qid.
        """
        if by == "template" and self.template_id:
            return f"template:{self.template_id}"
        if self.source_ids:
            return "source:" + "+".join(sorted(self.source_ids))
        return f"qid:{self.qid}"


def check_golden_set(items: Sequence[GoldenItem]) -> list[str]:
    """Set-level problems (empty list = fine): duplicate qids; answerable items without gold
    stores or gold evidence (every item has gold stores and evidence)."""
    problems: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item.qid in seen:
            problems.append(f"{item.qid}: duplicate qid")
        seen.add(item.qid)
        if not item.gold.abstain:
            if not item.gold.stores:
                problems.append(f"{item.qid}: no gold stores")
            if not item.gold.evidence_ids:
                problems.append(f"{item.qid}: no gold evidence ids")
    return problems


# ---------------------------------------------------------------------------------------------
# Result records
# ---------------------------------------------------------------------------------------------


class Tokens(BaseModel):
    """Token counts summed over every LLM call for one question. ``in`` is a Python keyword, so
    the attribute is ``in_``; JSON uses ``in``."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True, serialize_by_alias=True)

    in_: int = Field(default=0, ge=0, alias="in")
    out: int = Field(default=0, ge=0)
    cache_read: int = Field(default=0, ge=0)
    cache_write: int = Field(default=0, ge=0)

    @property
    def total_input(self) -> int:
        """Prompt tokens including cache reads and writes."""
        return self.in_ + self.cache_read + self.cache_write


class Latency(BaseModel):
    """Wall-clock milliseconds: retrieval (all stores), LLM (incl. CLI overhead) and total."""

    model_config = ConfigDict(extra="forbid")

    retrieval: float = Field(default=0.0, ge=0)
    llm: float = Field(default=0.0, ge=0)
    total: float = Field(default=0.0, ge=0)


class ResultRecord(BaseModel):
    """One (experiment, arm, question) outcome.

    ``answer`` is ``None`` only when the run failed before producing one (then ``error`` says
    why). ``route`` is the stores the arm's router chose (``None`` for arms that do not route).
    ``evidence_ids`` are the retrieved evidence ids in rank order (fused order for multi-store
    arms), used for retrieval metrics; citations live in ``answer.citations``.
    """

    model_config = ConfigDict(extra="forbid", serialize_by_alias=True)

    exp: str
    arm: str
    qid: str
    answer: Answer | None
    route: list[Store] | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    llm_calls: int = Field(default=0, ge=0)
    tokens: Tokens = Field(default_factory=Tokens)
    notional_usd: float = Field(default=0.0, ge=0)
    latency_ms: Latency = Field(default_factory=Latency)
    error: str | None = None

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.exp, self.arm, self.qid)

    @model_validator(mode="after")
    def _answer_or_error(self) -> ResultRecord:
        if self.answer is None and not self.error:
            raise ValueError("a record without an answer needs an error")
        return self


# ---------------------------------------------------------------------------------------------
# JSONL I/O and hashing
# ---------------------------------------------------------------------------------------------


def _dump(model: BaseModel) -> str:
    return json.dumps(
        model.model_dump(mode="json", by_alias=True),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def load_jsonl[M: BaseModel](path: Path, model: type[M]) -> list[M]:
    """Parse every non-blank line of a JSONL file; errors name the line number."""
    items: list[M] = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                items.append(model.model_validate_json(line))
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from exc
    return items


def save_jsonl(path: Path, items: Iterable[BaseModel]) -> None:
    """Write one canonical JSON object per line (keys sorted, compact), atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for item in items:
            fh.write(_dump(item) + "\n")
    tmp.replace(path)


def append_jsonl(path: Path, item: BaseModel) -> None:
    """Append one record and flush (the runner's resumable write)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(_dump(item) + "\n")
        fh.flush()


def canonical_golden_jsonl(items: Iterable[GoldenItem]) -> bytes:
    """Canonical bytes of a golden set: sorted by qid, one canonical JSON object per line."""
    ordered = sorted(items, key=lambda i: i.qid)
    return "".join(_dump(i) + "\n" for i in ordered).encode("utf-8")


def golden_sha256(items: Iterable[GoldenItem]) -> str:
    """The freeze hash of a golden set (independent of item order and file formatting)."""
    return hashlib.sha256(canonical_golden_jsonl(items)).hexdigest()


def load_golden(path: Path) -> list[GoldenItem]:
    return load_jsonl(path, GoldenItem)


def save_golden(path: Path, items: Iterable[GoldenItem]) -> str:
    """Write the canonical form (so the file's sha256 is the freeze hash) and return the hash."""
    data = canonical_golden_jsonl(items)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return hashlib.sha256(data).hexdigest()


def golden_file_sha256(path: Path) -> str:
    """Freeze hash of a golden-set file (parsed and re-canonicalised, so formatting is ignored)."""
    return golden_sha256(load_golden(path))


def load_results(path: Path) -> list[ResultRecord]:
    return load_jsonl(path, ResultRecord)
