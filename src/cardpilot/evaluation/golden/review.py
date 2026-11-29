"""H2 golden-set review: the review queue, the reviewer's decisions, and how they become
the item list that the freeze step freezes.

**Decisions** are appended to ``evals/golden/v1/review/decisions.jsonl``, one
:class:`GoldenDecision` per line, the moment they are made, so a review can stop and resume at
any point. The latest decision per qid wins. Every decision carries the sha256 of what the
reviewer judged (:func:`item_sha256`: the item minus the chunk ids that ``cardpilot golden remap``
rewrites); if that changes afterwards (e.g. a builder re-run), the decision is *stale*: it is
shown again for a new decision and is never applied silently. A remap alone keeps decisions.

**The queue** (:func:`build_queue`) has four parts (the H2 human review):

* ``t1``: every kept T1 item (full review);
* ``t4``: every kept T4 item (full review);
* ``spot``: :data:`SPOT_PER_TYPE` kept items of each templated type present (T2, T3, T5, T6),
  stratified by ``template_id``;
* ``audit``: :data:`AUDIT_SIZE` items the critic rejected (``meta.reject.stage == "critic"``),
  stratified by type across the ``rejected_*.jsonl`` files.

Samples are deterministic (each stratum ordered by a sha256 of the qid, strata visited
round-robin) and *sticky*: an item already decided in a sampled part stays in that part while
its draft exists, so a type that arrives later (T2, T3, T5 after H1) never pushes reviewed items
out of the sample.

**Freezing** (:func:`apply_decisions`): accepted items pass through, edited items get their
edits (re-validated as :class:`GoldenItem`, original values in ``meta.h2``), rejected items are
dropped. An undecided T1/T4 item or a stale decision is an error. Undecided templated items pass,
since the spot-check only samples them. Audit items the reviewer accepts are *not* added back;
:func:`audit_rescues` lists them for a decision at freeze time.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal, get_args

from pydantic import BaseModel, ConfigDict, model_validator

from cardpilot.config import REPO_ROOT
from cardpilot.evaluation.golden.draft import REASON_CODES, ReasonCode, load_draft
from cardpilot.evaluation.schema import (
    QUESTION_TYPES,
    GoldenItem,
    QuestionType,
    canonical_golden_jsonl,
    check_golden_set,
)

GOLDEN_V1: Final = REPO_ROOT / "evals" / "golden" / "v1"
# Module-level (not Final) so tests and the app's AppTest can point them elsewhere.
DRAFT_DIR: Path = GOLDEN_V1 / "draft"
DECISIONS: Path = GOLDEN_V1 / "review" / "decisions.jsonl"

Part = Literal["t1", "t4", "spot", "audit"]
PARTS: Final[tuple[Part, ...]] = get_args(Part)
PART_LABELS: Final[dict[Part, str]] = {
    "t1": "T1 lookup · full review",
    "t4": "T4 temporal · full review",
    "spot": "Templated spot-check",
    "audit": "Filter audit",
}
FULL_REVIEW: Final[dict[Part, QuestionType]] = {"t1": "T1", "t4": "T4"}
FULL_REVIEW_TYPES: Final[frozenset[QuestionType]] = frozenset(FULL_REVIEW.values())
TEMPLATED_TYPES: Final[tuple[QuestionType, ...]] = ("T2", "T3", "T5", "T6")
SPOT_PER_TYPE: Final = 10
AUDIT_SIZE: Final = 10
KEEP_TARGETS: Final[dict[QuestionType, int]] = {"T1": 40, "T4": 25}  # H2 targets

Verdict = Literal["accept", "edit", "reject"]
VERDICTS: Final[tuple[Verdict, ...]] = get_args(Verdict)
EDITABLE: Final = ("question", "answer", "value", "value_type")
Status = Literal["undecided", "decided", "stale"]

REASON_MEANINGS: Final[dict[ReasonCode, str]] = {
    "NOT_SUPPORTED": "The evidence doesn't contain the answer",
    "WRONG_ANSWER": "The evidence contains the answer, but the reference gets it wrong",
    "AMBIGUOUS": "More than one reasonable answer",
    "LEAKY": "The question copies the chunk's wording, so keyword search wins trivially",
    "UNREALISTIC": "No real cardholder would ask this",
    "WRONG_TYPE": "For example, labeled a lookup but actually needs several hops",
    "DUPLICATE": "Near-identical to another item",
}
assert tuple(REASON_MEANINGS) == REASON_CODES


class ReviewIncompleteError(ValueError):
    """The decisions cannot be applied yet; ``problems`` lists every reason."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = list(problems)
        shown = "; ".join(self.problems[:10])
        more = f" (+{len(self.problems) - 10} more)" if len(self.problems) > 10 else ""
        super().__init__(f"{len(self.problems)} problem(s): {shown}{more}")


# ---------------------------------------------------------------------------------------------
# Drafts and the queue
# ---------------------------------------------------------------------------------------------


@dataclass
class Drafts:
    """Kept and rejected draft items per type (types without draft files are empty)."""

    kept: dict[QuestionType, list[GoldenItem]] = field(default_factory=dict)
    rejected: dict[QuestionType, list[GoldenItem]] = field(default_factory=dict)

    @classmethod
    def load(cls, draft_dir: Path | None = None) -> Drafts:
        directory = DRAFT_DIR if draft_dir is None else draft_dir
        drafts = cls()
        for qtype in QUESTION_TYPES:
            kept, rejected = load_draft(directory, qtype)
            drafts.kept[qtype] = kept
            drafts.rejected[qtype] = rejected
        return drafts

    def all_kept(self) -> list[GoldenItem]:
        return [i for qtype in QUESTION_TYPES for i in self.kept.get(qtype, [])]

    def all_rejected(self) -> list[GoldenItem]:
        return [i for qtype in QUESTION_TYPES for i in self.rejected.get(qtype, [])]


# What ``cardpilot golden remap`` rewrites when re-chunking shifts chunk ids (evaluation/golden/
# remap.py): chunk evidence ids, these meta keys, and the chunk ids of T4's version anchors.
# None of it is what the reviewer judges.
_REMAP_META: Final = ("remap", "chunk_id", "span_chunk_ids")


def judged_view(item: GoldenItem) -> GoldenItem:
    """The item without the fields ``cardpilot golden remap`` rewrites: what a decision is about
    (question, gold answer and value, verbatim quotes, clause keys, dates, sources)."""
    gold = item.gold.model_copy(
        update={"evidence_ids": [e for e in item.gold.evidence_ids if not e.startswith("chunk:")]}
    )
    meta = {k: v for k, v in item.meta.items() if k not in _REMAP_META}
    versions = meta.get("versions")
    if isinstance(versions, list):
        meta["versions"] = [
            {k: v for k, v in version.items() if k != "chunk_ids"}
            if isinstance(version, dict)
            else version
            for version in versions
        ]
    return item.model_copy(update={"gold": gold, "meta": meta})


def item_sha256(item: GoldenItem) -> str:
    """sha256 of :func:`judged_view` in canonical JSON. A re-chunk followed by ``cardpilot golden
    remap`` (planned after H1 for the bank documents) keeps H2 decisions valid; any change to
    what the reviewer judged makes them stale. Whether remapped evidence still resolves is
    checked at freeze time, not here."""
    return hashlib.sha256(canonical_golden_jsonl([judged_view(item)])).hexdigest()


@dataclass(frozen=True)
class QueueItem:
    part: Part
    item: GoldenItem
    sha256: str

    @classmethod
    def of(cls, part: Part, item: GoldenItem) -> QueueItem:
        return cls(part, item, item_sha256(item))

    @property
    def qid(self) -> str:
        return self.item.qid


def _rank(qid: str, salt: str) -> str:
    return hashlib.sha256(f"h2|{salt}|{qid}".encode()).hexdigest()


def stratified_sample(
    items: Iterable[GoldenItem],
    size: int,
    stratum: Callable[[GoldenItem], str],
    *,
    salt: str,
    sticky: Iterable[str] = (),
) -> list[GoldenItem]:
    """``size`` items, deterministic and stratified: each stratum is ordered by a sha256 of the
    qid, and strata (sorted by name) are visited round-robin. Items whose qid is in ``sticky``
    are always included (and count towards ``size``)."""
    groups: dict[str, list[GoldenItem]] = {}
    for item in items:
        groups.setdefault(stratum(item), []).append(item)
    for members in groups.values():
        members.sort(key=lambda i: _rank(i.qid, salt))
    order: list[GoldenItem] = []
    queues = [groups[name] for name in sorted(groups)]
    depth = 0
    while any(depth < len(q) for q in queues):
        order.extend(q[depth] for q in queues if depth < len(q))
        depth += 1
    keep = set(sticky)
    chosen = {i.qid for i in order if i.qid in keep}
    for item in order:
        if len(chosen) >= size:
            break
        chosen.add(item.qid)
    return [i for i in order if i.qid in chosen]


def _review_order(item: GoldenItem) -> tuple[bool, str, str]:
    """Flagged items first (as in H1), then items sharing a seed or chunk together."""
    group = str(item.meta.get("seed_id") or item.meta.get("chunk_id") or "")
    return (not item.meta.get("flags"), group, item.qid)


def critic_rejected(item: GoldenItem) -> bool:
    reject = item.meta.get("reject")
    return isinstance(reject, dict) and reject.get("stage") == "critic"


def build_queue(
    drafts: Drafts, decisions: Mapping[str, GoldenDecision] | None = None
) -> list[QueueItem]:
    """The four parts in order (see the module docstring). ``decisions`` makes samples sticky."""
    decisions = decisions or {}

    def sticky(part: Part) -> set[str]:
        return {qid for qid, d in decisions.items() if d.part == part}

    queue: list[QueueItem] = []
    for part, qtype in FULL_REVIEW.items():
        ordered = sorted(drafts.kept.get(qtype, []), key=_review_order)
        queue += [QueueItem.of(part, i) for i in ordered]
    spot_sticky = sticky("spot")
    for qtype in TEMPLATED_TYPES:
        sample = stratified_sample(
            drafts.kept.get(qtype, []),
            SPOT_PER_TYPE,
            lambda i: i.template_id or "",
            salt=f"spot-{qtype}",
            sticky=spot_sticky,
        )
        queue += [QueueItem.of("spot", i) for i in sample]
    audit = stratified_sample(
        [i for i in drafts.all_rejected() if critic_rejected(i)],
        AUDIT_SIZE,
        lambda i: i.type,
        salt="audit",
        sticky=sticky("audit"),
    )
    queue += [QueueItem.of("audit", i) for i in audit]
    counts = Counter(e.qid for e in queue)
    clashes = sorted(q for q, n in counts.items() if n > 1)
    if clashes:
        raise ValueError(f"qids appear twice in the H2 queue: {clashes}")
    return queue


# ---------------------------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------------------------


class GoldenDecision(BaseModel):
    """One reviewer decision. ``reason`` is required exactly for ``reject``; ``edits`` (a subset
    of :data:`EDITABLE`, only the fields that changed) exactly for ``edit``."""

    model_config = ConfigDict(extra="forbid")

    qid: str
    part: Part
    decision: Verdict
    reason: ReasonCode | None = None
    edits: dict[str, Any] | None = None
    note: str = ""
    ts: float
    item_sha256: str

    @model_validator(mode="after")
    def _consistent(self) -> GoldenDecision:
        if (self.decision == "reject") != (self.reason is not None):
            raise ValueError("a reason code is required for reject, and only for reject")
        if self.decision == "edit":
            if not self.edits:
                raise ValueError("an edit decision needs at least one edited field")
            unknown = sorted(set(self.edits) - set(EDITABLE))
            if unknown:
                raise ValueError(f"fields that cannot be edited: {unknown}")
        elif self.edits:
            raise ValueError("edits are only allowed with the edit decision")
        return self


def _decisions_path(path: Path | None) -> Path:
    return DECISIONS if path is None else path


def load_decisions(path: Path | None = None) -> dict[str, GoldenDecision]:
    """Latest decision per qid (file order: each decision is appended)."""
    path = _decisions_path(path)
    decisions: dict[str, GoldenDecision] = {}
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    decision = GoldenDecision.model_validate_json(line)
                except ValueError as exc:
                    raise ValueError(f"{path}:{lineno}: {exc}") from exc
                decisions[decision.qid] = decision
    return decisions


def apply_edit(item: GoldenItem, edits: Mapping[str, Any], *, note: str = "") -> GoldenItem:
    """The item with ``edits`` applied and the original values in ``meta.h2`` (raises
    ``ValueError`` if the result is not a valid :class:`GoldenItem`)."""
    unknown = sorted(set(edits) - set(EDITABLE))
    if unknown:
        raise ValueError(f"fields that cannot be edited: {unknown}")
    data = item.model_dump(mode="json")
    original: dict[str, Any] = {}
    for key, value in edits.items():
        target = data if key == "question" else data["gold"]
        original[key] = target[key]
        target[key] = value
    data["meta"]["h2"] = {"decision": "edit", "original": original, "note": note}
    return GoldenItem.model_validate(data)


def record_decision(
    entry: QueueItem,
    decision: Verdict,
    *,
    reason: ReasonCode | None = None,
    edits: Mapping[str, Any] | None = None,
    note: str = "",
    path: Path | None = None,
) -> GoldenDecision:
    """Validate and append one decision (an edit must produce a valid item, or nothing is
    written)."""
    record = GoldenDecision(
        qid=entry.qid,
        part=entry.part,
        decision=decision,
        reason=reason,
        edits=dict(edits) if edits else None,
        note=note,
        ts=time.time(),
        item_sha256=entry.sha256,
    )
    if record.edits:
        apply_edit(entry.item, record.edits, note=note)
    path = _decisions_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record.model_dump(mode="json"), ensure_ascii=False) + "\n")
        handle.flush()
    return record


def status(entry: QueueItem, decisions: Mapping[str, GoldenDecision]) -> Status:
    decision = decisions.get(entry.qid)
    if decision is None:
        return "undecided"
    return "decided" if decision.item_sha256 == entry.sha256 else "stale"


def current(entry: QueueItem, decisions: Mapping[str, GoldenDecision]) -> GoldenDecision | None:
    """The decision that applies to the item as it is now (``None`` if undecided or stale)."""
    return decisions[entry.qid] if status(entry, decisions) == "decided" else None


# ---------------------------------------------------------------------------------------------
# Applying decisions (the freeze step's input)
# ---------------------------------------------------------------------------------------------


def apply_decisions(drafts: Drafts, decisions: Mapping[str, GoldenDecision]) -> list[GoldenItem]:
    """The golden items the freeze step freezes: every kept draft item of every type, with the
    decisions applied. Raises :class:`ReviewIncompleteError` for undecided T1/T4 items, stale
    decisions and set-level problems (:func:`~cardpilot.evaluation.schema.check_golden_set`)."""
    problems: list[str] = []
    items: list[GoldenItem] = []
    for item in drafts.all_kept():
        decision = decisions.get(item.qid)
        if decision is None:
            if item.type in FULL_REVIEW_TYPES:
                problems.append(f"{item.qid}: undecided ({item.type} needs a full review)")
            else:
                items.append(item)  # templated and not (yet) spot-checked: passes
            continue
        if decision.item_sha256 != item_sha256(item):
            problems.append(f"{item.qid}: the draft changed after the {decision.decision} decision")
            continue
        if decision.decision == "reject":
            continue
        if decision.decision == "edit":
            assert decision.edits is not None
            try:
                items.append(apply_edit(item, decision.edits, note=decision.note))
            except ValueError as exc:
                problems.append(f"{item.qid}: the edit no longer validates: {exc}")
            continue
        items.append(item)
    problems += check_golden_set(items)
    if problems:
        raise ReviewIncompleteError(problems)
    return items


def audit_rescues(drafts: Drafts, decisions: Mapping[str, GoldenDecision]) -> list[GoldenItem]:
    """Critic-rejected items the reviewer accepted (or fixed) in the filter audit, edits
    applied. They are *not* in :func:`apply_decisions`'s output: adding them back is a decision
    for the freeze step."""
    rescued: list[GoldenItem] = []
    for item in drafts.all_rejected():
        decision = decisions.get(item.qid)
        if decision is None or decision.item_sha256 != item_sha256(item):
            continue
        if decision.decision == "accept":
            rescued.append(item)
        elif decision.decision == "edit" and decision.edits:
            rescued.append(apply_edit(item, decision.edits, note=decision.note))
    return rescued


# ---------------------------------------------------------------------------------------------
# Progress and summary
# ---------------------------------------------------------------------------------------------


def _blank_counts() -> dict[str, int]:
    return {"total": 0, "decided": 0, "accept": 0, "edit": 0, "reject": 0, "stale": 0}


def progress(
    queue: Sequence[QueueItem], decisions: Mapping[str, GoldenDecision]
) -> dict[Part, dict[str, int]]:
    """Per part: total, decided (non-stale), accept / edit / reject, stale."""
    counts: dict[Part, dict[str, int]] = {part: _blank_counts() for part in PARTS}
    for entry in queue:
        row = counts[entry.part]
        row["total"] += 1
        state = status(entry, decisions)
        if state == "stale":
            row["stale"] += 1
        elif state == "decided":
            row["decided"] += 1
            row[decisions[entry.qid].decision] += 1
    return counts


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 3) if denominator else None


def summary(queue: Sequence[QueueItem], decisions: Mapping[str, GoldenDecision]) -> dict[str, Any]:
    """The H2 numbers for the README: progress per part, acceptance per type, reject reasons,
    and the critic's false-rejection rate from the blind filter audit."""
    parts = progress(queue, decisions)
    by_type: dict[str, dict[str, Any]] = {}
    reasons: Counter[str] = Counter()
    audit: dict[str, Any] = {"decided": 0, "accept": 0, "edit": 0, "reject": 0}
    audit_by_type: dict[str, Counter[str]] = {}
    reason_agreement = 0
    for entry in queue:
        decision = current(entry, decisions)
        if decision is None:
            continue
        if entry.part == "audit":
            audit["decided"] += 1
            audit[decision.decision] += 1
            audit_by_type.setdefault(entry.item.type, Counter())[decision.decision] += 1
            critic_code = (entry.item.meta.get("reject") or {}).get("reason_code")
            if decision.decision == "reject" and decision.reason == critic_code:
                reason_agreement += 1
            continue
        row = by_type.setdefault(
            entry.item.type, {"decided": 0, "accept": 0, "edit": 0, "reject": 0}
        )
        row["decided"] += 1
        row[decision.decision] += 1
        if decision.reason:
            reasons[decision.reason] += 1
    for row in by_type.values():
        row["accept_rate"] = _rate(row["accept"], row["decided"])
        row["keep_rate"] = _rate(row["accept"] + row["edit"], row["decided"])
    # A false rejection: the reviewer accepts, as drafted, an item the critic rejected. An edit
    # means the critic had a point, so it is reported separately (lenient rate).
    audit["false_rejection_rate"] = _rate(audit["accept"], audit["decided"])
    audit["false_rejection_rate_lenient"] = _rate(audit["accept"] + audit["edit"], audit["decided"])
    audit["reason_agreement"] = reason_agreement
    audit["by_type"] = {t: dict(c) for t, c in sorted(audit_by_type.items())}
    audit["rescue_candidates"] = [
        e.qid
        for e in queue
        if e.part == "audit" and (d := current(e, decisions)) and d.decision != "reject"
    ]

    targets: dict[str, dict[str, int | bool]] = {}
    for part, qtype in FULL_REVIEW.items():
        row = parts[part]
        kept = row["accept"] + row["edit"]
        open_items = row["total"] - row["decided"]
        targets[qtype] = {
            "kept": kept,
            "open": open_items,
            "target": KEEP_TARGETS[qtype],
            "reachable": kept + open_items >= KEEP_TARGETS[qtype],
        }
    in_queue = {e.qid for e in queue}
    complete = {part: parts[part]["decided"] == parts[part]["total"] for part in PARTS}
    return {
        "parts": parts,
        "types": dict(sorted(by_type.items())),
        "reasons": dict(sorted(reasons.items())),
        "audit": audit,
        "targets": targets,
        "stale": [e.qid for e in queue if status(e, decisions) == "stale"],
        "orphans": sorted(q for q in decisions if q not in in_queue),
        "complete": complete,
        # H2 "done when": every T1/T4 item decided and the spot-checks finished.
        "done": complete["t1"] and complete["t4"] and complete["spot"],
    }


def _pct(rate: float | None) -> str:
    return "n/a" if rate is None else f"{100 * rate:.1f}%"


def summary_markdown(numbers: Mapping[str, Any]) -> str:
    """:func:`summary` as Markdown (for the golden set's README)."""
    lines = [
        "| part | items | decided | accept | edit | reject | stale |",
        "|---|---|---|---|---|---|---|",
    ]
    for part in PARTS:
        row = numbers["parts"][part]
        lines.append(
            f"| {PART_LABELS[part]} | {row['total']} | {row['decided']} | {row['accept']} | "
            f"{row['edit']} | {row['reject']} | {row['stale']} |"
        )
    lines += ["", "| type | decided | accept rate | kept (accept + edit) |", "|---|---|---|---|"]
    for qtype, row in numbers["types"].items():
        lines.append(
            f"| {qtype} | {row['decided']} | {_pct(row['accept_rate'])} | "
            f"{_pct(row['keep_rate'])} |"
        )
    reasons = ", ".join(f"{code} {n}" for code, n in numbers["reasons"].items()) or "none"
    audit = numbers["audit"]
    lines += [
        "",
        f"Reject reasons (full review and spot-check): {reasons}.",
        "",
        f"Filter audit (blind): {audit['decided']} decided; the reviewer accepted "
        f"{audit['accept']}, edited {audit['edit']} and agreed with the rejection of "
        f"{audit['reject']} ({audit['reason_agreement']} with the critic's reason code). "
        f"Critic false-rejection rate {_pct(audit['false_rejection_rate'])} "
        f"({_pct(audit['false_rejection_rate_lenient'])} counting edits).",
    ]
    for qtype, row in numbers["targets"].items():
        lines.append(
            f"\n{qtype}: {row['kept']} kept, {row['open']} open, target ≥ {row['target']}"
            + ("" if row["reachable"] else " (no longer reachable)")
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# Highlighting (pure helpers for the tab)
# ---------------------------------------------------------------------------------------------

_ALNUM: Final = re.compile(r"[0-9a-z]")


def quote_span(text: str, quote: str) -> tuple[int, int] | None:
    """``(start, end)`` of ``quote`` in ``text``, compared in
    :func:`~cardpilot.evaluation.golden.corpus.squash` form (case, spacing, line breaks and
    punctuation ignored), the same test the builders used; ``None`` if it is not there."""
    positions: list[int] = []
    chars: list[str] = []
    for index, char in enumerate(text):
        for low in char.lower():
            if _ALNUM.fullmatch(low):
                chars.append(low)
                positions.append(index)
    needle = "".join(c for c in quote.lower() if _ALNUM.fullmatch(c))
    if not needle:
        return None
    start = "".join(chars).find(needle)
    if start < 0:
        return None
    return positions[start], positions[start + len(needle) - 1] + 1


def mark_quote(text: str, quote: str | None) -> str:
    """HTML-escaped ``text`` with ``quote`` wrapped in ``<mark>`` (when found)."""
    span = quote_span(text, quote) if quote else None
    if span is None:
        return html.escape(text)
    start, end = span
    return (
        html.escape(text[:start])
        + "<mark>"
        + html.escape(text[start:end])
        + "</mark>"
        + html.escape(text[end:])
    )


__all__ = [
    "AUDIT_SIZE",
    "DECISIONS",
    "DRAFT_DIR",
    "PARTS",
    "PART_LABELS",
    "REASON_CODES",
    "REASON_MEANINGS",
    "SPOT_PER_TYPE",
    "Drafts",
    "GoldenDecision",
    "QueueItem",
    "ReviewIncompleteError",
    "apply_decisions",
    "apply_edit",
    "audit_rescues",
    "build_queue",
    "current",
    "item_sha256",
    "load_decisions",
    "mark_quote",
    "progress",
    "quote_span",
    "record_decision",
    "status",
    "stratified_sample",
    "summary",
    "summary_markdown",
]
