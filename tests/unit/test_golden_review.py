"""H2 golden-set review store: decisions, the queue, sampling, apply_decisions, summary."""

from __future__ import annotations

import json
import random
import zlib
from pathlib import Path
from typing import Any

import pytest

from cardpilot.evaluation.golden import review
from cardpilot.evaluation.golden.draft import draft_paths
from cardpilot.evaluation.golden.review import (
    Drafts,
    GoldenDecision,
    QueueItem,
    ReviewIncompleteError,
    apply_decisions,
    audit_rescues,
    build_queue,
    load_decisions,
    record_decision,
    stratified_sample,
)
from cardpilot.evaluation.schema import GoldenItem, QuestionType, save_golden


def _item(
    qid: str,
    qtype: QuestionType,
    *,
    template: str | None = None,
    flags: list[str] | None = None,
    reject: str | None = None,
    value: Any = 5,
    value_type: str = "number",
) -> GoldenItem:
    abstain = qtype == "T6"
    meta: dict[str, Any] = {"status": "draft"}
    if flags:
        meta["flags"] = flags
    if reject:
        meta["reject"] = {"stage": reject, "reason_code": "LEAKY", "note": "copies the chunk"}
    return GoldenItem.model_validate(
        {
            "qid": qid,
            "type": qtype,
            "question": f"Question {qid}?",
            "gold": {
                "answer": "Abstain." if abstain else f"Answer {qid}.",
                "value": None if abstain else value,
                "value_type": "none" if abstain else value_type,
                "evidence_ids": []
                if abstain
                else [f"chunk:doc-a:structural:{zlib.crc32(qid.encode()) % 10000:04d}"],
                "stores": [] if abstain else ["vector"],
                "abstain": abstain,
            },
            "template_id": template,
            "source_ids": [] if abstain else ["doc-a"],
            "meta": meta,
        }
    )


def _write(directory: Path, qtype: QuestionType, kept: list[GoldenItem], rejected=()) -> None:
    kept_path, rejected_path = draft_paths(directory, qtype)
    save_golden(kept_path, kept)
    save_golden(rejected_path, list(rejected))


@pytest.fixture
def drafts_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "draft"
    _write(
        directory,
        "T1",
        [_item(f"t1-{n:04d}", "T1", flags=["leaky_ngram"] if n == 3 else None) for n in range(6)],
        [
            _item("t1-r001", "T1", reject="critic"),
            _item("t1-r002", "T1", reject="postcheck"),
        ],
    )
    _write(
        directory,
        "T4",
        [_item(f"t4-{n:04d}", "T4", value=True, value_type="bool") for n in range(4)],
        [_item(f"t4-r{n:03d}", "T4", reject="critic") for n in range(12)],
    )
    templates = ["t6-a", "t6-b", "t6-c", "t6-d", "t6-e"]
    _write(
        directory,
        "T6",
        [_item(f"t6-{n:04d}", "T6", template=templates[n % 5]) for n in range(20)],
        [_item("t6-r001", "T6", template="t6-a", reject="critic")],
    )
    return directory


@pytest.fixture
def decisions_path(tmp_path: Path) -> Path:
    return tmp_path / "review" / "decisions.jsonl"


def _entry(queue: list[QueueItem], qid: str) -> QueueItem:
    return next(e for e in queue if e.qid == qid)


# --- decisions -------------------------------------------------------------------------------


def test_decisions_append_latest_wins_and_resume(drafts_dir: Path, decisions_path: Path) -> None:
    queue = build_queue(Drafts.load(drafts_dir))
    entry = _entry(queue, "t1-0000")
    record_decision(entry, "reject", reason="AMBIGUOUS", path=decisions_path)
    record_decision(entry, "accept", note="second look", path=decisions_path)
    lines = decisions_path.read_text().splitlines()
    assert len(lines) == 2  # both appended, nothing rewritten
    first = json.loads(lines[0])
    assert set(first) == {
        "qid",
        "part",
        "decision",
        "reason",
        "edits",
        "note",
        "ts",
        "item_sha256",
    }
    assert first["item_sha256"] == entry.sha256 == review.item_sha256(entry.item)
    # A restart reads the file again: the latest decision wins.
    loaded = load_decisions(decisions_path)
    assert loaded["t1-0000"].decision == "accept"
    assert loaded["t1-0000"].note == "second look"
    assert review.status(entry, loaded) == "decided"


@pytest.mark.parametrize(
    "fields",
    [
        {"decision": "reject"},  # reject needs a reason
        {"decision": "accept", "reason": "LEAKY"},  # only reject takes a reason
        {"decision": "reject", "reason": "TYPO"},  # one of the 7 codes
        {"decision": "edit"},  # edit needs edits
        {"decision": "edit", "edits": {"qid": "x"}},  # not an editable field
        {"decision": "accept", "edits": {"answer": "x"}},  # edits only with edit
    ],
)
def test_decision_rules(fields: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="validation error"):
        GoldenDecision(qid="t1-0000", part="t1", ts=0.0, item_sha256="0" * 64, **fields)


def test_invalid_edit_is_refused_and_not_written(drafts_dir: Path, decisions_path: Path) -> None:
    entry = _entry(build_queue(Drafts.load(drafts_dir)), "t1-0001")
    with pytest.raises(ValueError, match="value_type"):
        record_decision(entry, "edit", edits={"value": "five"}, path=decisions_path)
    assert not decisions_path.exists()


# --- the queue ---------------------------------------------------------------------------------


def test_queue_parts(drafts_dir: Path) -> None:
    queue = build_queue(Drafts.load(drafts_dir))
    parts = {p: [e for e in queue if e.part == p] for p in review.PARTS}
    # Full review: every kept T1/T4 item, flagged items first.
    assert parts["t1"][0].qid == "t1-0003"
    assert len(parts["t1"]) == 6
    assert len(parts["t4"]) == 4
    # Spot-check: 10 T6 items, 2 per template (stratified).
    spot = parts["spot"]
    assert len(spot) == 10
    assert {e.item.type for e in spot} == {"T6"}
    templates = [e.item.template_id for e in spot]
    assert all(templates.count(t) == 2 for t in set(templates))
    # Audit: 10 critic rejections across the files (the postcheck rejection is not the critic's).
    audit = parts["audit"]
    assert len(audit) == 10
    assert "t1-r002" not in {e.qid for e in audit}
    assert {e.item.type for e in audit} == {"T1", "T4", "T6"}  # round-robin across types


def test_sampling_is_deterministic_and_order_independent() -> None:
    items = [_item(f"t2-{n:04d}", "T2", template=f"t2-{n % 3}") for n in range(30)]
    first = stratified_sample(items, 10, lambda i: i.template_id or "", salt="spot-T2")
    shuffled = items[:]
    random.Random(7).shuffle(shuffled)
    second = stratified_sample(shuffled, 10, lambda i: i.template_id or "", salt="spot-T2")
    assert [i.qid for i in first] == [i.qid for i in second]
    counts = sorted([i.template_id for i in first].count(f"t2-{k}") for k in range(3))
    assert counts == [3, 3, 4]
    assert len(stratified_sample(items[:4], 10, lambda i: "", salt="x")) == 4  # fewer: all


def test_later_types_join_without_code_changes_and_samples_are_sticky(
    drafts_dir: Path, decisions_path: Path
) -> None:
    queue = build_queue(Drafts.load(drafts_dir))
    audited = [e for e in queue if e.part == "audit"][:4]
    for entry in audited:
        record_decision(entry, "reject", reason="LEAKY", path=decisions_path)
    # T2, T3 and T5 arrive after H1, with critic rejections of their own.
    _write(
        drafts_dir,
        "T2",
        [_item(f"t2-{n:04d}", "T2", template=f"t2-{n % 2}") for n in range(15)],
        [_item(f"t2-r{n:03d}", "T2", reject="critic") for n in range(6)],
    )
    _write(drafts_dir, "T5", [_item(f"t5-{n:04d}", "T5", template="t5-x") for n in range(3)])
    decisions = load_decisions(decisions_path)
    later = build_queue(Drafts.load(drafts_dir), decisions)
    spot_types = [e.item.type for e in later if e.part == "spot"]
    assert spot_types.count("T2") == 10
    assert spot_types.count("T5") == 3
    assert spot_types.count("T6") == 10
    audit = {e.qid for e in later if e.part == "audit"}
    assert len(audit) == 10
    assert {e.qid for e in audited} <= audit  # decided audit items keep their place
    assert any(q.startswith("t2-r") for q in audit)


# --- applying decisions ----------------------------------------------------------------------


def _decide_all_full_review(queue: list[QueueItem], path: Path) -> None:
    for entry in queue:
        if entry.part in ("t1", "t4"):
            record_decision(entry, "accept", path=path)


def test_apply_decisions(drafts_dir: Path, decisions_path: Path) -> None:
    drafts = Drafts.load(drafts_dir)
    queue = build_queue(drafts)
    _decide_all_full_review(queue, decisions_path)
    record_decision(_entry(queue, "t1-0000"), "reject", reason="LEAKY", path=decisions_path)
    record_decision(
        _entry(queue, "t1-0001"),
        "edit",
        edits={"answer": "Seven.", "value": 7},
        note="unit fix",
        path=decisions_path,
    )
    spot = [e for e in queue if e.part == "spot"]
    record_decision(spot[0], "reject", reason="UNREALISTIC", path=decisions_path)
    audit = [e for e in queue if e.part == "audit"]
    record_decision(audit[0], "accept", path=decisions_path)
    record_decision(audit[1], "edit", edits={"question": "Better?"}, path=decisions_path)

    decisions = load_decisions(decisions_path)
    items = apply_decisions(drafts, decisions)
    by_qid = {i.qid: i for i in items}
    assert all(isinstance(i, GoldenItem) for i in items)
    assert "t1-0000" not in by_qid  # rejected
    assert spot[0].qid not in by_qid  # rejected in the spot-check
    edited = by_qid["t1-0001"]
    assert (edited.gold.answer, edited.gold.value) == ("Seven.", 7)
    assert edited.meta["h2"] == {
        "decision": "edit",
        "original": {"answer": "Answer t1-0001.", "value": 5},
        "note": "unit fix",
    }
    assert by_qid["t1-0002"] == next(i for i in drafts.kept["T1"] if i.qid == "t1-0002")
    # Undecided spot-check items and unsampled templated items pass.
    assert sum(i.type == "T6" for i in items) == 19
    # Audit accepts are not added back, but reported for the freeze step.
    assert audit[0].qid not in by_qid
    assert audit[1].qid not in by_qid
    rescued = audit_rescues(drafts, decisions)
    assert {i.qid for i in rescued} == {audit[0].qid, audit[1].qid}
    assert next(i for i in rescued if i.qid == audit[1].qid).question == "Better?"
    assert len(items) == 6 - 1 + 4 + 20 - 1


def test_undecided_full_review_items_are_an_error(drafts_dir: Path, decisions_path: Path) -> None:
    drafts = Drafts.load(drafts_dir)
    queue = build_queue(drafts)
    _decide_all_full_review([e for e in queue if e.qid != "t4-0002"], decisions_path)
    with pytest.raises(ReviewIncompleteError) as excinfo:
        apply_decisions(drafts, load_decisions(decisions_path))
    assert excinfo.value.problems == ["t4-0002: undecided (T4 needs a full review)"]


def test_a_changed_draft_flags_the_decision(drafts_dir: Path, decisions_path: Path) -> None:
    drafts = Drafts.load(drafts_dir)
    queue = build_queue(drafts)
    _decide_all_full_review(queue, decisions_path)
    # The draft changes after the decision (a builder re-run or a remap).
    changed = [
        i.model_copy(update={"question": "Reworded?"}) if i.qid == "t1-0004" else i
        for i in drafts.kept["T1"]
    ]
    save_golden(draft_paths(drafts_dir, "T1")[0], changed)
    drafts = Drafts.load(drafts_dir)
    decisions = load_decisions(decisions_path)
    queue = build_queue(drafts, decisions)
    entry = _entry(queue, "t1-0004")
    assert review.status(entry, decisions) == "stale"
    assert review.current(entry, decisions) is None
    assert review.progress(queue, decisions)["t1"]["stale"] == 1
    assert review.summary(queue, decisions)["stale"] == ["t1-0004"]
    with pytest.raises(ReviewIncompleteError, match="t1-0004: the draft changed"):
        apply_decisions(drafts, decisions)
    record_decision(entry, "accept", path=decisions_path)  # decided again: fine
    assert len(apply_decisions(drafts, load_decisions(decisions_path))) == 6 + 4 + 20


def test_a_remap_of_chunk_ids_keeps_the_decisions(drafts_dir: Path, decisions_path: Path) -> None:
    # After H1 the bank documents are re-chunked and `cardpilot golden remap` rewrites chunk ids
    # (evaluation/golden/remap.py). Nothing the reviewer judged changes, so H2 decisions made
    # before the remap must survive it, and the frozen items must carry the new ids.
    drafts = Drafts.load(drafts_dir)
    _decide_all_full_review(build_queue(drafts), decisions_path)

    def remapped(item: GoldenItem) -> GoldenItem:
        graph = [e for e in item.gold.evidence_ids if not e.startswith("chunk:")]
        gold = item.gold.model_copy(
            update={"evidence_ids": [*graph, "chunk:doc-a:structural:9999"]}
        )
        meta = {
            **item.meta,
            "remap": {"statuses": ["ok"]},
            "chunk_id": "doc-a:structural:9999",
            "span_chunk_ids": ["doc-a:structural:9999", "doc-a:fixed:0001"],
        }
        return item.model_copy(update={"gold": gold, "meta": meta})

    for qtype in ("T1", "T4"):
        save_golden(draft_paths(drafts_dir, qtype)[0], [remapped(i) for i in drafts.kept[qtype]])
    drafts = Drafts.load(drafts_dir)
    decisions = load_decisions(decisions_path)
    queue = build_queue(drafts, decisions)
    assert {review.status(e, decisions) for e in queue if e.part in ("t1", "t4")} == {"decided"}
    frozen = apply_decisions(drafts, decisions)
    t1 = next(i for i in frozen if i.qid == "t1-0000")
    assert t1.gold.evidence_ids == ["chunk:doc-a:structural:9999"]

    # T4 version anchors: their chunk ids may move, their dates may not
    base = drafts.kept["T4"][0]
    version = {"source_id": "doc-a", "effective_from": "2025-11-28", "chunk_ids": ["doc-a:x:1"]}
    t4 = base.model_copy(update={"meta": {**base.meta, "versions": [version]}})
    moved = t4.model_copy(
        update={"meta": {**t4.meta, "versions": [{**version, "chunk_ids": ["doc-a:x:42"]}]}}
    )
    redated = t4.model_copy(
        update={"meta": {**t4.meta, "versions": [{**version, "effective_from": "2025-12-01"}]}}
    )
    assert review.item_sha256(moved) == review.item_sha256(t4)
    assert review.item_sha256(redated) != review.item_sha256(t4)

    # what the reviewer judged still counts: quotes, clause keys, answers
    item = drafts.kept["T1"][0]
    quote = item.model_copy(update={"meta": {**item.meta, "support_quote": "other words"}})
    clause = item.model_copy(
        update={
            "gold": item.gold.model_copy(
                update={"evidence_ids": [*item.gold.evidence_ids, "kg:Clause:doc-a#1"]}
            )
        }
    )
    answer = item.model_copy(update={"gold": item.gold.model_copy(update={"answer": "No."})})
    for changed in (quote, clause, answer):
        assert review.item_sha256(changed) != review.item_sha256(item)


# --- progress and summary --------------------------------------------------------------------


def test_progress_and_summary(drafts_dir: Path, decisions_path: Path) -> None:
    queue = build_queue(Drafts.load(drafts_dir))
    t1 = [e for e in queue if e.part == "t1"]
    record_decision(t1[0], "accept", path=decisions_path)
    record_decision(t1[1], "accept", path=decisions_path)
    record_decision(t1[2], "edit", edits={"answer": "Fixed."}, path=decisions_path)
    record_decision(t1[3], "reject", reason="LEAKY", path=decisions_path)
    audit = [e for e in queue if e.part == "audit"]
    record_decision(audit[0], "accept", path=decisions_path)
    record_decision(audit[1], "reject", reason="LEAKY", path=decisions_path)  # = critic's code
    record_decision(audit[2], "reject", reason="AMBIGUOUS", path=decisions_path)
    record_decision(audit[3], "edit", edits={"answer": "Fixed."}, path=decisions_path)
    decisions = load_decisions(decisions_path)

    counts = review.progress(queue, decisions)
    assert counts["t1"] == {
        "total": 6,
        "decided": 4,
        "accept": 2,
        "edit": 1,
        "reject": 1,
        "stale": 0,
    }
    assert counts["audit"]["decided"] == 4
    numbers = review.summary(queue, decisions)
    assert numbers["types"]["T1"]["accept_rate"] == 0.5
    assert numbers["types"]["T1"]["keep_rate"] == 0.75
    assert numbers["reasons"] == {"LEAKY": 1}  # audit rejects are counted under the audit
    assert numbers["audit"]["false_rejection_rate"] == 0.25
    assert numbers["audit"]["false_rejection_rate_lenient"] == 0.5
    assert numbers["audit"]["reason_agreement"] == 1
    assert set(numbers["audit"]["rescue_candidates"]) == {audit[0].qid, audit[3].qid}
    assert numbers["targets"]["T1"] == {"kept": 3, "open": 2, "target": 40, "reachable": False}
    assert not numbers["done"]
    text = review.summary_markdown(numbers)
    assert "| T1 lookup · full review | 6 | 4 | 2 | 1 | 1 | 0 |" in text
    assert "Critic false-rejection rate 25.0% (50.0% counting edits)" in text


def test_done_when_full_review_and_spot_check_are_decided(
    drafts_dir: Path, decisions_path: Path
) -> None:
    queue = build_queue(Drafts.load(drafts_dir))
    for entry in queue:
        if entry.part != "audit":
            record_decision(entry, "accept", path=decisions_path)
    numbers = review.summary(queue, load_decisions(decisions_path))
    assert numbers["done"]
    assert not numbers["complete"]["audit"]


# --- highlighting ------------------------------------------------------------------------------


def test_quote_span_ignores_case_spacing_and_punctuation() -> None:
    text = "Card-issuers shall\nNOT levy   charges; the penalty is ₹500 per day."
    span = review.quote_span(text, "shall not levy charges the penalty")
    assert span is not None
    assert text[span[0] : span[1]] == "shall\nNOT levy   charges; the penalty"
    assert review.quote_span(text, "per month") is None
    assert review.quote_span(text, "  ") is None


def test_mark_quote_escapes_html() -> None:
    marked = review.mark_quote("a < b and c > d", "c > d")
    assert marked == "a &lt; b and <mark>c &gt; d</mark>"
    assert review.mark_quote("<x>", None) == "&lt;x&gt;"


# --- the real drafts -------------------------------------------------------------------------


def test_current_drafts_queue_and_apply() -> None:
    if not draft_paths(review.DRAFT_DIR, "T1")[0].exists():
        pytest.skip("no golden-set drafts")
    drafts = Drafts.load()
    queue = build_queue(drafts)
    counts = {p: sum(e.part == p for e in queue) for p in review.PARTS}
    assert counts["t1"] == len(drafts.kept["T1"])
    assert counts["t4"] == len(drafts.kept["T4"])
    templated = [t for t in review.TEMPLATED_TYPES if drafts.kept[t]]
    assert counts["spot"] == sum(min(10, len(drafts.kept[t])) for t in templated)
    assert counts["audit"] == min(10, sum(review.critic_rejected(i) for i in drafts.all_rejected()))
    decisions = {
        e.qid: GoldenDecision(
            qid=e.qid, part=e.part, decision="accept", ts=0.0, item_sha256=e.sha256
        )
        for e in queue
        if e.part in ("t1", "t4")
    }
    items = apply_decisions(drafts, decisions)
    assert len(items) == len(drafts.all_kept())
