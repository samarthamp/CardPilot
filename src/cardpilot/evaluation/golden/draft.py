"""Draft items, the deterministic post-checks and the draft files (shared by T1, T4 and T6).

A builder produces :class:`Candidate` objects (question, gold fields, evidence, ``meta``), sends
them through the critic, and hands them to :func:`finalize`, which

1. coerces each value to its ``value_type`` (a mismatch becomes free text and is flagged),
2. checks that every evidence id is well formed and exists (chunk ids in the chunk files;
   graph keys in the clause set when the builder passes one),
3. flags leakage (a long run of content words shared by the question and its support chunk),
4. removes near-duplicates (same normalised text, or content-token Jaccard above a threshold),
5. validates every item as a :class:`~cardpilot.evaluation.schema.GoldenItem` and runs
   :func:`~cardpilot.evaluation.schema.check_golden_set` on the kept set.

Rejected items stay :class:`GoldenItem` records too (``meta.reject`` says which stage rejected
them and why), so the H2 review tab can load ``t1.jsonl`` and ``rejected_t1.jsonl`` with the
same loader for the filter audit.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Final, Literal, get_args

from cardpilot.agent.state import Store, parse_evidence_id
from cardpilot.evaluation.golden.corpus import Corpus, content_tokens, squash, tokens
from cardpilot.evaluation.schema import (
    GoldenItem,
    QuestionType,
    ValueType,
    check_golden_set,
    load_golden,
    save_golden,
)

# "Today" for every golden question (matches ``sql.as_of`` in configs/default.yaml).
AS_OF: Final = date(2026, 11, 21)

ReasonCode = Literal[
    "NOT_SUPPORTED",
    "WRONG_ANSWER",
    "AMBIGUOUS",
    "LEAKY",
    "UNREALISTIC",
    "WRONG_TYPE",
    "DUPLICATE",
]
REASON_CODES: Final[tuple[ReasonCode, ...]] = get_args(ReasonCode)
Stage = Literal["generator", "critic", "postcheck", "dedupe"]

LEAK_RUN: Final = 4  # this many consecutive shared content words flags an item as leaky
DUP_JACCARD: Final = 0.7  # content-token Jaccard at or above this is a near-duplicate


@dataclass
class Rejection:
    stage: Stage
    reason_code: ReasonCode
    note: str

    def as_meta(self) -> dict[str, str]:
        return {"stage": self.stage, "reason_code": self.reason_code, "note": self.note}


@dataclass
class Candidate:
    """One drafted question before it becomes a :class:`GoldenItem`.

    ``local_id`` is the id the critic sees (short and unique within one build). ``support_text``
    is the evidence text the leakage check compares the question against (not saved).
    """

    local_id: str
    type: QuestionType
    question: str
    answer: str
    value: Any
    value_type: ValueType
    evidence_ids: list[str]
    stores: list[Store]
    template_id: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    support_text: str = ""
    rejection: Rejection | None = None

    @property
    def rejected(self) -> bool:
        return self.rejection is not None

    def reject(self, stage: Stage, code: ReasonCode, note: str) -> None:
        if self.rejection is None:
            self.rejection = Rejection(stage, code, note)

    def flag(self, name: str) -> None:
        flags: list[str] = self.meta.setdefault("flags", [])
        if name not in flags:
            flags.append(name)

    @property
    def source_ids(self) -> list[str]:
        found = []
        for eid in self.evidence_ids:
            parsed = parse_evidence_id(eid)
            source = parsed.source_id or (
                parsed.key.split("#", 1)[0] if "#" in parsed.key else None
            )
            if source and source not in found:
                found.append(source)
        return found


# ---------------------------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------------------------


def parse_value(value_type: str, value_json: str) -> tuple[ValueType, Any, str | None]:
    """(value_type, value, problem) from the generator's JSON-encoded value.

    Free text always gets ``value = None`` (scored by the judge against the answer). A value that
    does not fit its type falls back to free text, and ``problem`` says why.
    """
    vt = value_type if value_type in ("number", "set", "bool", "date", "text") else "text"
    if vt == "text":
        return "text", None, None
    try:
        value = json.loads(value_json) if value_json.strip() else None
    except json.JSONDecodeError:
        return "text", None, f"value_json does not parse: {value_json[:80]!r}"
    if vt == "number":
        if isinstance(value, str):
            try:
                value = float(value.replace(",", "").replace("₹", "").strip())
            except ValueError:
                value = None
        if isinstance(value, int | float) and not isinstance(value, bool):
            return "number", value, None
    elif vt == "bool" and isinstance(value, bool):
        return "bool", value, None
    elif vt == "set" and isinstance(value, list) and value:
        return "set", [str(v) for v in value], None
    elif vt == "date" and isinstance(value, str):
        try:
            if len(value) == 10:
                date.fromisoformat(value)
                return "date", value, None
        except ValueError:
            pass
    return "text", None, f"value {value!r} does not fit value_type {vt!r}"


# ---------------------------------------------------------------------------------------------
# Leakage and near-duplicates
# ---------------------------------------------------------------------------------------------


def longest_shared_run(question: str, support: str) -> tuple[int, str]:
    """Longest run of consecutive content words the question shares with the support text."""
    q = content_tokens(question)
    s = content_tokens(support)
    if not q or not s:
        return 0, ""
    best, end = 0, 0
    prev = [0] * (len(s) + 1)
    for i in range(1, len(q) + 1):
        cur = [0] * (len(s) + 1)
        qi = q[i - 1]
        for j in range(1, len(s) + 1):
            if qi == s[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best, end = cur[j], i
        prev = cur
    return best, " ".join(q[end - best : end])


def leakage_check(candidates: Iterable[Candidate], threshold: int = LEAK_RUN) -> None:
    """Record the longest shared content-word run in ``meta.leak``; flag ``leaky_ngram`` at or
    above ``threshold``. A flag is advice for the critic's LEAKY judgement and the reviewer."""
    for c in candidates:
        if not c.support_text:
            continue
        n, gram = longest_shared_run(c.question, c.support_text)
        c.meta["leak"] = {"longest_shared_run": n, "ngram": gram}
        if n >= threshold:
            c.flag("leaky_ngram")


def normalize_question(text: str) -> str:
    return " ".join(tokens(text))


def jaccard(a: str, b: str) -> float:
    sa, sb = set(content_tokens(a)), set(content_tokens(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def dedupe(candidates: Sequence[Candidate], threshold: float = DUP_JACCARD) -> None:
    """Reject later near-duplicates of earlier surviving items (order = priority)."""
    survivors: list[Candidate] = []
    for c in candidates:
        if c.rejected:
            continue
        twin = next(
            (
                s
                for s in survivors
                if normalize_question(s.question) == normalize_question(c.question)
                or jaccard(s.question, c.question) >= threshold
            ),
            None,
        )
        if twin is not None:
            c.reject("dedupe", "DUPLICATE", f"near-duplicate of {twin.local_id}: {twin.question}")
        else:
            survivors.append(c)


# ---------------------------------------------------------------------------------------------
# Evidence checks and finalisation
# ---------------------------------------------------------------------------------------------


def check_evidence(
    candidates: Iterable[Candidate],
    corpus: Corpus,
    *,
    graph_keys: Callable[[str], bool] | None = None,
) -> None:
    """Reject items citing unknown chunk ids; flag graph keys missing from ``graph_keys``."""
    for c in candidates:
        missing_chunks, missing_keys = [], []
        for eid in c.evidence_ids:
            parsed = parse_evidence_id(eid)
            if parsed.store == "vector" and not corpus.has(parsed.key):
                missing_chunks.append(parsed.key)
            elif parsed.store == "graph" and graph_keys is not None and not graph_keys(parsed.key):
                missing_keys.append(parsed.key)
        if missing_chunks:
            c.reject("postcheck", "NOT_SUPPORTED", f"unknown chunk ids {missing_chunks}")
        if missing_keys:
            c.meta["kg_keys_not_in_graph"] = missing_keys
            c.flag("kg_key_not_in_graph")


def qid_for(c: Candidate) -> str:
    digest = hashlib.sha256(
        f"{c.type}|{normalize_question(c.question)}|{'|'.join(c.evidence_ids)}".encode()
    ).hexdigest()
    return f"{c.type.lower()}-{digest[:8]}"


def to_item(c: Candidate) -> GoldenItem:
    """The :class:`GoldenItem` of a candidate (raises ``ValueError`` if it is not valid)."""
    meta = dict(c.meta)
    meta["status"] = "draft"
    meta["local_id"] = c.local_id
    if c.rejection is not None:
        meta["reject"] = c.rejection.as_meta()
    return GoldenItem.model_validate(
        {
            "qid": qid_for(c),
            "type": c.type,
            "question": c.question,
            "gold": {
                "answer": c.answer,
                "value": c.value,
                "value_type": c.value_type,
                "evidence_ids": c.evidence_ids,
                "stores": c.stores,
                "abstain": c.type == "T6",
            },
            "template_id": c.template_id,
            "source_ids": c.source_ids,
            "meta": meta,
        }
    )


@dataclass
class DraftResult:
    type: QuestionType
    kept: list[GoldenItem]
    rejected: list[GoldenItem]
    problems: list[str]

    def reason_counts(self) -> dict[str, int]:
        counts: Counter[str] = Counter(
            f"{i.meta['reject']['stage']}:{i.meta['reject']['reason_code']}" for i in self.rejected
        )
        return dict(sorted(counts.items()))


def finalize(
    qtype: QuestionType,
    candidates: Sequence[Candidate],
    corpus: Corpus,
    *,
    graph_keys: Callable[[str], bool] | None = None,
    leak_check: bool = True,
) -> DraftResult:
    """Run the deterministic post-checks and split the candidates into kept and rejected."""
    check_evidence(candidates, corpus, graph_keys=graph_keys)
    if leak_check:
        leakage_check(candidates)
    dedupe(candidates)
    kept: list[GoldenItem] = []
    rejected: list[GoldenItem] = []
    for c in candidates:
        if not c.rejected:
            try:
                kept.append(to_item(c))
                continue
            except ValueError as exc:
                c.reject("postcheck", "NOT_SUPPORTED", f"schema: {exc}"[:400])
        rejected.append(_rejected_item(c))
    used = {i.qid for i in kept}
    for n, item in enumerate(rejected):  # a duplicate can hash to its twin's qid
        qid, k = item.qid, 2
        while qid in used:
            qid, k = f"{item.qid}-{k}", k + 1
        used.add(qid)
        if qid != item.qid:
            rejected[n] = item.model_copy(update={"qid": qid})
    problems = check_golden_set(kept)
    return DraftResult(qtype, kept, rejected, problems)


def _rejected_item(c: Candidate) -> GoldenItem:
    try:
        return to_item(c)
    except ValueError as exc:  # keep the record loadable: fall back to free text, keep the raw
        c.meta["raw_gold"] = {"value": c.value, "value_type": c.value_type}
        c.meta["schema_error"] = str(exc)[:400]
        c.value_type = "none" if c.type == "T6" else "text"
        c.value = None
        c.evidence_ids = [e for e in c.evidence_ids if _well_formed(e)]
        return to_item(c)


def _well_formed(eid: str) -> bool:
    try:
        parse_evidence_id(eid)
    except ValueError:
        return False
    return True


# ---------------------------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------------------------


def draft_paths(out_dir: Path, qtype: QuestionType) -> tuple[Path, Path]:
    name = qtype.lower()
    return out_dir / f"{name}.jsonl", out_dir / f"rejected_{name}.jsonl"


def write_draft(result: DraftResult, out_dir: Path) -> tuple[Path, Path]:
    kept_path, rejected_path = draft_paths(out_dir, result.type)
    save_golden(kept_path, result.kept)
    save_golden(rejected_path, result.rejected)
    return kept_path, rejected_path


def load_draft(out_dir: Path, qtype: QuestionType) -> tuple[list[GoldenItem], list[GoldenItem]]:
    kept_path, rejected_path = draft_paths(out_dir, qtype)
    kept = load_golden(kept_path) if kept_path.exists() else []
    rejected = load_golden(rejected_path) if rejected_path.exists() else []
    return kept, rejected


def plain(text: str) -> str:
    """Collapse whitespace (prompt rendering of chunk text)."""
    return re.sub(r"[ \t]+", " ", text).strip()


__all__ = [
    "AS_OF",
    "REASON_CODES",
    "Candidate",
    "DraftResult",
    "ReasonCode",
    "Rejection",
    "dedupe",
    "draft_paths",
    "finalize",
    "jaccard",
    "leakage_check",
    "load_draft",
    "longest_shared_run",
    "parse_value",
    "squash",
    "write_draft",
]
