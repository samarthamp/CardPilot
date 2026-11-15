"""The H1 labeling app shared between reviewers (2026-11-28): the decision store records who
decided and survives concurrent sessions; the app splits the cards into shares, needs a name
before recording, and can require a password."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from cardpilot.catalog import batches as work
from cardpilot.catalog import review
from cardpilot.catalog.review import load_decisions, load_queue, record_decision
from cardpilot.catalog.schema import ReviewDecision, ReviewItem
from cardpilot.paths import CATALOG_DIR, PARSED_DIR

APP = Path(__file__).resolve().parents[2] / "app" / "label.py"

# --- decision store ---------------------------------------------------------------------------


def test_decisions_record_the_reviewer_and_old_lines_still_load(tmp_path: Path) -> None:
    path = tmp_path / "decisions.jsonl"
    # a line written before H1 was shared has no reviewer field
    path.write_text(json.dumps({"item_id": "a", "decision": "accept", "ts": 1.0}) + "\n")
    record_decision("b", "reject", note="other card", reviewer="  Friend ", path=path)

    decisions = load_decisions(path)
    assert decisions["a"].reviewer == ""
    assert decisions["b"].reviewer == "Friend"
    assert decisions["b"].note == "other card"


def test_concurrent_sessions_never_interleave_lines(tmp_path: Path) -> None:
    # Streamlit runs every browser session as a thread of one server process.
    path = tmp_path / "decisions.jsonl"
    long_note = "x" * 20_000  # bigger than one buffered write

    def session(name: str) -> None:
        for n in range(40):
            record_decision(f"{name}-{n}", "edit", note=long_note, reviewer=name, path=path)

    threads = [threading.Thread(target=session, args=(f"r{k}",)) for k in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 240
    assert all(json.loads(line)["note"] == long_note for line in lines)
    assert len(load_decisions(path)) == 240


# --- the app ----------------------------------------------------------------------------------

REAL_QUEUE = CATALOG_DIR / "review" / "queue.jsonl"
needs_data = pytest.mark.skipif(
    not (REAL_QUEUE.exists() and PARSED_DIR.is_dir()),
    reason="needs the catalog queue and the parsed documents (`make data`)",
)


@pytest.fixture
def small_queue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Two facts each from an Axis and an HDFC card, copied from the real queue."""
    items = load_queue(REAL_QUEUE)
    picked = [i for i in items if i.card_id == "axis-ace"][:2]
    picked += [i for i in items if i.card_id == "hdfc-millennia"][:2]
    queue = tmp_path / "queue.jsonl"
    queue.write_text("".join(i.model_dump_json() + "\n" for i in picked))
    decisions = tmp_path / "decisions.jsonl"
    monkeypatch.setattr(review, "QUEUE", queue)
    monkeypatch.setattr(review, "DECISIONS", decisions)
    monkeypatch.delenv("LABEL_PASSWORD", raising=False)
    return decisions


def _button(at: AppTest, label: str):  # type: ignore[no-untyped-def]
    return next(b for b in at.button if b.label.startswith(label))


@needs_data
def test_decisions_need_a_name(small_queue: Path) -> None:
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert any("Enter your name" in w.value for w in at.warning)
    for label in ("Accept", "Edit", "Reject", "Ambiguous"):
        assert _button(at, label).disabled
    assert not _button(at, "Skip").disabled


@needs_data
def test_a_share_shows_only_its_cards_and_records_the_reviewer(small_queue: Path) -> None:
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.query_params["reviewer"] = "Friend"
    at.query_params["share"] = "hdfc-icici"
    at.run()
    assert not at.exception
    assert any("Your share (HDFC + ICICI cards): 0 / 2" in c.value for c in at.caption)
    assert "HDFC" in at.subheader[0].value

    _button(at, "Accept").click().run()
    _button(at, "Accept").click().run()
    decisions = load_decisions(small_queue)
    assert len(decisions) == 2
    assert {d.reviewer for d in decisions.values()} == {"Friend"}
    assert all(d.item_id.startswith("hdfc-millennia") for d in decisions.values())
    assert any("All facts in your share" in s.value for s in at.success)


@needs_data
def test_a_password_is_asked_when_configured(
    small_queue: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LABEL_PASSWORD", "correct horse")
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.tabs  # nothing behind the gate yet
    at.text_input[0].input("wrong").run()
    assert any("Wrong password" in e.value for e in at.error)
    at.text_input[0].input("correct horse").run()
    assert at.tabs


# --- batches (claim as you go) ------------------------------------------------------------------


def _items(card: str, n: int) -> list[ReviewItem]:
    return [
        ReviewItem(
            item_id=f"{card}:f:{k:02d}",
            card_id=card,
            card_name=card,
            field="annual_fee_inr",
            value=k,
            quote="q",
            source_id="s",
            page=1,
            url="https://example.com",
        )
        for k in range(n)
    ]


def _decided(*ids: str) -> dict[str, ReviewDecision]:
    return {i: ReviewDecision(item_id=i, decision="accept", ts=1.0) for i in ids}


def test_batches_are_per_card_near_equal_and_skip_decided_facts() -> None:
    items = _items("axis-atlas", 21) + _items("sbi-bpcl", 3)
    decided = _decided("axis-atlas:f:00")  # 20 left on Atlas
    made = work.make_batches(items, decided, target_size=10)
    assert [(b.batch_id, len(b.item_ids)) for b in made] == [
        ("axis-atlas-1", 10),
        ("axis-atlas-2", 10),
        ("sbi-bpcl-1", 3),
    ]
    assert "axis-atlas:f:00" not in {i for b in made for i in b.item_ids}
    made = work.make_batches(_items("c", 23), {}, target_size=10)
    assert [len(b.item_ids) for b in made] == [8, 8, 7]
    assert made == work.make_batches(_items("c", 23), {}, target_size=10)  # deterministic


def test_claims_first_come_release_and_done(tmp_path: Path) -> None:
    claims = tmp_path / "claims.jsonl"
    made = work.make_batches(_items("a", 4) + _items("b", 2), {}, target_size=2)
    first = work.claim_next("R1", made, {}, path=claims)
    second = work.claim_next("R2", made, {}, path=claims)
    assert (first and first.batch_id, second and second.batch_id) == ("a-1", "a-2")
    assert not work.release("a-1", "R2", path=claims)  # not his
    assert work.release("a-1", " r1 ", path=claims)  # names match case-insensitively
    owner = work.owners(work.load_claims(claims))
    assert owner == {"a-2": "R2"}
    # a done batch is never handed out; the released one is next
    decided = _decided(*made[2].item_ids)
    assert work.status(made[2], owner, decided) == ("done", 2)
    third = work.claim_next("R2", made, decided, path=claims)
    assert third is not None
    assert third.batch_id == "a-1"
    assert work.claim_next("R1", made, decided, path=claims) is None


def test_concurrent_claims_never_share_a_batch(tmp_path: Path) -> None:
    claims = tmp_path / "claims.jsonl"
    made = work.make_batches(_items("a", 40), {}, target_size=2)  # 20 batches
    got: list[str] = []

    def session(name: str) -> None:
        for _ in range(5):
            batch = work.claim_next(name, made, {}, path=claims)
            if batch is not None:
                got.append(batch.batch_id)

    threads = [threading.Thread(target=session, args=(f"r{k}",)) for k in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(got) == 20
    assert len(set(got)) == 20


@pytest.fixture
def small_batches(
    small_queue: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> list[work.Batch]:
    monkeypatch.setattr(work, "BATCHES", tmp_path / "batches.json")
    monkeypatch.setattr(work, "CLAIMS", tmp_path / "claims.jsonl")
    made = work.make_batches(load_queue(), {}, target_size=2)  # axis-ace-1, hdfc-millennia-1
    work.save_batches(made)
    return made


@needs_data
def test_batch_mode_claims_works_through_and_hides_others_batches(
    small_batches: list[work.Batch], small_queue: Path
) -> None:
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.query_params["reviewer"] = "R1"
    at.query_params["share"] = "batches"
    at.run()
    assert not at.exception
    assert any("Claim a batch" in i.value for i in at.info)

    at.button(key="claim_sidebar").click().run()
    assert any("Your batches: 0 / 2" in c.value for c in at.caption)
    assert "ACE" in at.subheader[0].value  # axis-ace-1 comes first

    # someone else, on the old "all" link, no longer sees the claimed batch
    other = AppTest.from_file(str(APP), default_timeout=60)
    other.query_params["reviewer"] = "R2"
    other.query_params["share"] = "all"
    other.run()
    assert "Millennia" in other.subheader[0].value

    _button(at, "Accept").click().run()
    _button(at, "Accept").click().run()
    assert {d.reviewer for d in load_decisions(small_queue).values()} == {"R1"}
    at.button(key="claim_main").click().run()  # finished: take the next one
    assert "Millennia" in at.subheader[0].value
