"""The H2 review tab under Streamlit's headless AppTest, on the current golden-set drafts.

Decisions go to a temporary file; the drafts are only read. Without the (gitignored) chunk files
the tab still runs and shows evidence ids instead of chunk text.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from cardpilot.evaluation.golden import review
from cardpilot.evaluation.golden.draft import draft_paths

APP = Path(__file__).resolve().parents[2] / "app" / "golden_review.py"

pytestmark = pytest.mark.skipif(
    not draft_paths(review.DRAFT_DIR, "T1")[0].exists(), reason="no golden-set drafts"
)


@pytest.fixture
def decisions_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "decisions.jsonl"
    monkeypatch.setattr(review, "DECISIONS", path)
    return path


def start() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def current_qid(at: AppTest) -> str:
    caption = next(c.value for c in at.caption if " · item " in c.value)
    return caption.rsplit(" ", 1)[1]


def bars(at: AppTest) -> list[str]:
    return [p.proto.text for p in at.get("progress")]


def written(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def markdown(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown)


def test_walkthrough_accept_edit_reject_skip_back_and_resume(decisions_path: Path) -> None:
    drafts = review.Drafts.load()
    n_t1 = len(drafts.kept["T1"])
    at = start()
    assert bars(at)[0].startswith(f"T1 lookup · full review: 0 / {n_t1}")
    assert at.radio(key="h2_part").value == "t1"

    # Accept.
    first = current_qid(at)
    at.button(key="h2_accept").click().run()
    assert not at.exception, at.exception
    assert written(decisions_path)[-1]["qid"] == first
    assert written(decisions_path)[-1]["decision"] == "accept"
    assert current_qid(at) != first  # decided items leave the queue

    # Reject: a reason code is required.
    second = current_qid(at)
    at.button(key="h2_reject").click().run()
    at.button(key="h2_reject_submit").click().run()
    assert "Pick a reason code first." in [e.value for e in at.error]
    assert len(written(decisions_path)) == 1
    at.selectbox(key=f"h2_reason:{second}").set_value("LEAKY")
    at.text_input(key=f"h2_reject_note:{second}").input("copies the chunk")
    at.button(key="h2_reject_submit").click().run()
    assert not at.exception, at.exception
    last = written(decisions_path)[-1]
    assert (last["qid"], last["decision"], last["reason"]) == (second, "reject", "LEAKY")
    assert last["note"] == "copies the chunk"

    # Edit: the value must be valid JSON, and the edited item must validate.
    third = current_qid(at)
    at.button(key="h2_edit").click().run()
    at.text_area(key=f"h2_edit_value:{third}").input("{not json")
    at.button(key="h2_edit_submit").click().run()
    assert any("not valid JSON" in e.value for e in at.error)
    at.text_area(key=f"h2_edit_value:{third}").input('"three"')
    at.selectbox(key=f"h2_edit_value_type:{third}").set_value("number")
    at.button(key="h2_edit_submit").click().run()
    assert any("not valid" in e.value for e in at.error)
    assert len(written(decisions_path)) == 2
    at.text_area(key=f"h2_edit_value:{third}").input("null")
    at.selectbox(key=f"h2_edit_value_type:{third}").set_value("text")
    at.text_area(key=f"h2_edit_answer:{third}").input("A clearer reference answer.")
    at.button(key="h2_edit_submit").click().run()
    assert not at.exception, at.exception
    last = written(decisions_path)[-1]
    assert (last["qid"], last["decision"]) == (third, "edit")
    edits = last["edits"]
    assert isinstance(edits, dict)
    assert edits["answer"] == "A clearer reference answer."

    # Skip and Back.
    fourth = current_qid(at)
    at.button(key="h2_skip").click().run()
    assert current_qid(at) != fourth
    at.button(key="h2_back").click().run()
    assert current_qid(at) == fourth
    assert bars(at)[0].startswith(f"T1 lookup · full review: 3 / {n_t1} · a 1 · e 1 · x 1")

    # Restart: a new session resumes from the file.
    at = start()
    assert bars(at)[0].startswith(f"T1 lookup · full review: 3 / {n_t1}")
    assert current_qid(at) not in {first, second, third}
    at.toggle(key="h2_revisit").set_value(True).run()
    assert current_qid(at) == first
    assert any("Current decision: accept" in i.value for i in at.info)
    with pytest.raises(review.ReviewIncompleteError):  # T1/T4 are not all decided yet
        review.apply_decisions(drafts, review.load_decisions())


def test_every_part_renders_and_t4_shows_both_versions(decisions_path: Path) -> None:
    at = start()
    for part in review.PARTS:
        at.radio(key="h2_part").set_value(part).run()
        assert not at.exception, (part, at.exception)
        assert current_qid(at)
    at.radio(key="h2_part").set_value("t4").run()
    text = markdown(at)
    assert "version** · in force" in text
    assert "**Question date**" in text


def test_filter_audit_is_blind_until_decided(decisions_path: Path) -> None:
    at = start()
    at.radio(key="h2_part").set_value("audit").run()
    qid = current_qid(at)
    assert "rejected it as" not in markdown(at)
    assert not any("Critic" in e.label for e in at.expander)
    at.button(key="h2_accept").click().run()
    assert not at.exception, at.exception
    revealed = [i.value for i in at.info if qid in i.value]
    assert revealed
    assert "you chose **accept**" in revealed[0]
    assert "rejected it as" in revealed[0]
    numbers = review.summary(
        review.build_queue(review.Drafts.load(), review.load_decisions()), review.load_decisions()
    )
    assert numbers["audit"]["accept"] == 1
    assert numbers["audit"]["rescue_candidates"] == [qid]


def test_a_changed_draft_asks_for_a_new_decision(decisions_path: Path) -> None:
    queue = review.build_queue(review.Drafts.load())
    entry = next(e for e in queue if e.part == "t1")
    stale = review.GoldenDecision(
        qid=entry.qid, part="t1", decision="accept", ts=0.0, item_sha256="0" * 64
    )
    decisions_path.write_text(stale.model_dump_json() + "\n")
    at = start()
    assert current_qid(at) == entry.qid  # back in the queue
    assert any("The draft changed since your decision" in w.value for w in at.warning)
    assert "1 changed" in bars(at)[0]
