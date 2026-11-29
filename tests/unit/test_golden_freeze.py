"""Freezing golden set v1 from drafts + H2 decisions."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_golden_review import _item, _write

from cardpilot.evaluation.golden import freeze, review
from cardpilot.evaluation.golden.review import Drafts, ReviewIncompleteError, build_queue
from cardpilot.evaluation.schema import GoldenItem, golden_file_sha256


@pytest.fixture
def paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    draft = tmp_path / "draft"
    set_item = _item("t1-c795c5fa", "T1", value=["Name", "Email ID"], value_type="set")
    _write(draft, "T1", [_item("t1-0001", "T1"), set_item])
    _write(draft, "T4", [_item("t4-0001", "T4", value=True, value_type="bool")])
    _write(draft, "T3", [_item("t3-0001", "T3", template="t3-x.a")])
    config = tmp_path / "e1.yaml"
    config.write_text("name: e1\ngolden_sha256: null   # set at the freeze\n")
    out = {
        "draft": draft,
        "decisions": tmp_path / "decisions.jsonl",
        "config": config,
        "questions": tmp_path / "questions.jsonl",
        "log": tmp_path / "build_log.json",
    }
    monkeypatch.setattr(review, "DRAFT_DIR", draft)
    monkeypatch.setattr(review, "DECISIONS", out["decisions"])
    monkeypatch.setattr(freeze, "QUESTIONS", out["questions"])
    monkeypatch.setattr(freeze, "BUILD_LOG", out["log"])
    monkeypatch.setattr(freeze, "EXPERIMENT_CONFIGS", (config,))
    return out


def _accept_full_review(path: Path) -> None:
    for entry in build_queue(Drafts.load()):
        if entry.part in ("t1", "t4"):
            review.record_decision(entry, "accept", path=path)


def test_undecided_full_review_blocks_the_freeze(paths: dict[str, Path]) -> None:
    with pytest.raises(ReviewIncompleteError, match="undecided"):
        freeze.build_frozen()


def test_freeze_applies_the_documented_fix_and_records_the_hash(paths: dict[str, Path]) -> None:
    _accept_full_review(paths["decisions"])
    items, report = freeze.build_frozen()
    fixed = next(i for i in items if i.qid == "t1-c795c5fa")
    assert (fixed.gold.value_type, fixed.gold.value) == ("text", None)
    assert report["fixes"][0]["qid"] == "t1-c795c5fa"
    assert report["counts"] == {"T1": 2, "T3": 1, "T4": 1}  # undecided templated items pass
    sha = freeze.write_frozen(items, report)
    assert golden_file_sha256(paths["questions"]) == sha
    assert f"golden_sha256: {sha}" in paths["config"].read_text()
    assert '"freeze"' in paths["log"].read_text()


def test_missing_remapped_evidence_is_refused(
    paths: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    _accept_full_review(paths["decisions"])
    original = review.apply_decisions

    def with_missing(drafts: Drafts, decisions: dict[str, object]) -> list[GoldenItem]:
        items = original(drafts, decisions)  # type: ignore[arg-type]
        bad = items[0].model_copy(
            update={"meta": {**items[0].meta, "remap": {"statuses": ["missing"]}}}
        )
        return [bad, *items[1:]]

    monkeypatch.setattr(freeze, "apply_decisions", with_missing)
    with pytest.raises(freeze.FreezeError, match="remapped evidence missing"):
        freeze.build_frozen()
