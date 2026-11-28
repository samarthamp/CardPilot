"""The LLM judge (evaluation/judge.py) with a FakeRunner-backed LLMClient, and its H3 hooks."""

from __future__ import annotations

import json
import re
import subprocess
from collections import Counter
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from cardpilot.agent.state import Answer
from cardpilot.cli import app
from cardpilot.config import LLMSettings, ModelRole
from cardpilot.evaluation import judge as J
from cardpilot.evaluation.runner import ExperimentConfig
from cardpilot.evaluation.schema import Gold, GoldenItem, ResultRecord, append_jsonl, save_golden
from cardpilot.evaluation.stats import cohens_kappa, scotts_pi
from cardpilot.evaluation.summarize import summarize
from cardpilot.llm.client import LLMClient
from helpers import FakeRunner, cli_payload, make_client

OPUS = "claude-opus-5-5"
EV = "chunk:doc-a:structural:0001"
JSON_LIST = re.compile(r"\n\n(\[\n.*\n\])", re.DOTALL)


# ---------------------------------------------------------------------------------------------
# A fake judge model
# ---------------------------------------------------------------------------------------------


def batch_items(stdin: str) -> list[dict[str, Any]]:
    match = JSON_LIST.search(stdin)
    assert match, stdin
    items: list[dict[str, Any]] = json.loads(match.group(1))
    return items


class JudgeRunner(FakeRunner):
    """Answers each judge call from the items in the prompt.

    ``label_for(item)`` picks the label (default ``c``); ``mangle(call_index, judgments)`` can
    corrupt a reply to exercise validation.
    """

    def __init__(
        self,
        label_for: Callable[[dict[str, Any]], str] | None = None,
        mangle: Callable[[int, list[dict[str, Any]], str], list[dict[str, Any]]] | None = None,
    ) -> None:
        super().__init__()
        self.label_for = label_for or (lambda _: "c")
        self.mangle = mangle

    def __call__(self, command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append({"command": command, **kwargs})
        stdin: str = kwargs["input"]
        items = batch_items(stdin)
        out = [{"key": i["key"], "rationale": "because", "label": self.label_for(i)} for i in items]
        if self.mangle is not None:
            out = self.mangle(len(self.calls) - 1, out, stdin)
        structured = {"judgments": out}
        payload = cli_payload(
            model=OPUS, result=json.dumps(structured), structured_output=structured, num_turns=2
        )
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(payload), stderr="")

    def prompts(self) -> list[tuple[str, str]]:
        """(system prompt, stdin) per call."""
        out = []
        for call in self.calls:
            command: list[str] = call["command"]
            out.append((command[command.index("--system-prompt") + 1], call["input"]))
        return out


@pytest.fixture
def settings(llm_settings: LLMSettings) -> LLMSettings:
    roles = {**llm_settings.roles, "judge": ModelRole(model=OPUS, effort="high")}
    return llm_settings.model_copy(update={"roles": roles})


def client_for(settings: LLMSettings, runner: FakeRunner) -> LLMClient:
    return make_client(settings, runner)


def jitem(arm: str, qid: str, *, answer: str = "ans", qtype: str = "T1", **kw: Any) -> J.JudgeItem:
    base: dict[str, Any] = {
        "arm": arm,
        "qid": qid,
        "type": qtype,
        "aspect": "answer",
        "question": f"question {qid}?",
        "reference": f"reference {qid}",
        "reference_value": None,
        "reference_unanswerable": False,
        "answer": answer,
        "value": None,
        "abstained": False,
    }
    base.update(kw)
    return J.JudgeItem(**base)


# ---------------------------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------------------------


def grid(n_q: int = 10, arms: tuple[str, ...] = ("A1", "A2", "A3")) -> list[J.JudgeItem]:
    return [jitem(a, f"q{q:02d}") for a in arms for q in range(n_q)]


def test_batches_cover_every_item_once_without_repeating_a_question() -> None:
    items = grid()
    batches = J.plan_batches(items, batch_size=8, seed=1)
    seen = [it.key for b in batches for _, it in b.entries]
    assert sorted(seen) == sorted(i.key for i in items)
    for b in batches:
        assert len(b.entries) <= 8
        qids = [it.qid for _, it in b.entries]
        assert len(qids) == len(set(qids))
        assert len(set(b.keys)) == len(b.keys)
    assert sum(len(b.entries) == 8 for b in batches) >= 3


def test_shuffle_is_seeded_and_replicates_differ() -> None:
    items = grid()

    def order(seed: int, rep: int) -> list[tuple[str, str]]:
        return [
            it.key
            for b in J.plan_batches(items, batch_size=8, seed=seed, replicate=rep)
            for _, it in b.entries
        ]

    assert order(5, 0) == order(5, 0)
    assert order(5, 0) == list(reversed(list(reversed(order(5, 0)))))
    assert order(5, 0) != order(5, 1)
    assert order(5, 0) != order(6, 0)
    # The input order does not matter, only the seed.
    shuffled = list(reversed(items))
    again = [it.key for b in J.plan_batches(shuffled, batch_size=8, seed=5) for _, it in b.entries]
    assert again == order(5, 0)


def test_keys_are_opaque_and_change_per_replicate() -> None:
    item = jitem("A1", "q01")
    k0, k1 = J.opaque_key(J.replicate_seed(3, 0), item), J.opaque_key(J.replicate_seed(3, 1), item)
    assert k0 != k1
    assert "A1" not in k0
    assert "q01" not in k0
    with pytest.raises(ValueError, match="duplicate"):
        J.plan_batches([item, item], batch_size=8, seed=0)


# ---------------------------------------------------------------------------------------------
# Output validation
# ---------------------------------------------------------------------------------------------


def test_parse_accepts_one_judgment_per_key() -> None:
    out = J.parse_batch_output(
        {
            "judgments": [
                {"key": "ka", "rationale": " ok ", "label": "c"},
                {"key": "kb", "rationale": "x", "label": "Partially correct"},
            ]
        },
        ["ka", "kb"],
    )
    assert out == {"ka": ("c", "ok"), "kb": ("p", "x")}


@pytest.mark.parametrize(
    ("judgments", "problem"),
    [
        ([{"key": "ka", "rationale": "", "label": "c"}], "missing keys"),
        (
            [
                {"key": "ka", "rationale": "", "label": "c"},
                {"key": "kb", "rationale": "", "label": "c"},
                {"key": "kb", "rationale": "", "label": "i"},
            ],
            "more than once",
        ),
        (
            [
                {"key": "ka", "rationale": "", "label": "c"},
                {"key": "kb", "rationale": "", "label": "c"},
                {"key": "kz", "rationale": "", "label": "c"},
            ],
            "not in the batch",
        ),
        (
            [
                {"key": "ka", "rationale": "", "label": "c"},
                {"key": "kb", "rationale": "", "label": "maybe"},
            ],
            "not c, p or i",
        ),
    ],
)
def test_parse_rejects_malformed_batches(judgments: list[dict[str, Any]], problem: str) -> None:
    with pytest.raises(J.MalformedBatchError, match=problem):
        J.parse_batch_output({"judgments": judgments}, ["ka", "kb"])
    with pytest.raises(J.MalformedBatchError, match="not an object"):
        J.parse_batch_output(None, ["ka"])


# ---------------------------------------------------------------------------------------------
# The judge: blindness, retry, fallback
# ---------------------------------------------------------------------------------------------


def test_prompt_is_blind_and_the_rubric_is_the_static_system_prompt(
    settings: LLMSettings,
) -> None:
    runner = JudgeRunner()
    judge = J.Judge(client_for(settings, runner), batch_size=4, workers=1)
    items = [
        jitem(
            "ARM-SECRET",
            f"QID-SECRET-{n}",
            question=f"q{n}?",
            reference="ref",
            evidence_ids=(EV,),
            deterministic=None,
        )
        for n in range(6)
    ]
    run = judge.judge(items, seed=1, exp="EXP-SECRET")
    assert len(run.judgments) == 6
    assert run.calls == 2
    systems = {s for s, _ in runner.prompts()}
    assert systems == {judge.system.text}  # one static rubric: Claude's prompt cache reuses it
    assert "±0.5%" in judge.system.text
    assert "Do not reward fluent" in judge.system.text
    for _, stdin in runner.prompts():
        assert "SECRET" not in stdin
        assert EV not in stdin
        for item in batch_items(stdin):
            assert set(item) == {
                "key",
                "grade",
                "question",
                "reference_answer",
                "reference_value",
                "reference_says_unanswerable",
                "system_answer",
                "system_value",
                "system_abstained",
            }
    j = run.judgments[0]
    assert j.prompt_id == "judge_system.v1+judge_batch.v1"
    assert (j.model, j.resolved_model, j.effort, j.cli_version) == (OPUS, OPUS, "high", "9.9.9")


def test_explanation_items_and_number_tolerance_are_shown(settings: LLMSettings) -> None:
    runner = JudgeRunner()
    judge = J.Judge(client_for(settings, runner), workers=1)
    judge.judge(
        [
            jitem(
                "A1",
                "q1",
                qtype="T5",
                aspect="explanation",
                reference_value=118.0,
                value=118,
                tolerance_pct=0.5,
            )
        ],
        seed=0,
    )
    (item,) = batch_items(runner.prompts()[0][1])
    assert item["grade"] == "explanation only"
    assert item["number_tolerance_pct"] == 0.5
    assert item["reference_value"] == 118.0
    assert item["system_value"] == 118


def test_malformed_reply_is_retried_once_with_a_note(settings: LLMSettings) -> None:
    def drop_first_on_first_call(
        call: int, out: list[dict[str, Any]], _: str
    ) -> list[dict[str, Any]]:
        return out[1:] if call == 0 else out

    runner = JudgeRunner(mangle=drop_first_on_first_call)
    judge = J.Judge(client_for(settings, runner), batch_size=8, workers=1)
    run = judge.judge(grid(4, ("A1",)), seed=0)
    assert run.calls == 2
    assert not run.failed
    assert len(run.judgments) == 4
    assert {j.attempt for j in run.judgments} == {1}
    assert "previous reply to this batch was invalid" in runner.prompts()[1][1]
    assert "missing keys" in runner.prompts()[1][1]


def test_persistently_malformed_batches_are_split_down_to_single_items(
    settings: LLMSettings,
) -> None:
    def fail_big(call: int, out: list[dict[str, Any]], _: str) -> list[dict[str, Any]]:
        return out[:-1] if len(out) > 2 else out  # any batch above 2 items loses a key

    runner = JudgeRunner(mangle=fail_big)
    judge = J.Judge(client_for(settings, runner), batch_size=8, workers=1)
    run = judge.judge(grid(8, ("A1",)), seed=0)
    assert not run.failed
    assert sorted(j.qid for j in run.judgments) == [f"q{q:02d}" for q in range(8)]
    # 8 (x2 tries) → 4+4 (x2 each) → four batches of 2, each accepted first time.
    assert run.calls == 2 + 4 + 4
    assert {j.batch_size for j in run.judgments} == {2}
    assert all(j.batch_id.startswith("r0-b000") and len(j.batch_id) == 9 for j in run.judgments)


def test_an_item_that_never_gets_a_valid_reply_is_reported_failed(settings: LLMSettings) -> None:
    def never(call: int, out: list[dict[str, Any]], stdin: str) -> list[dict[str, Any]]:
        return [o for o in out if o["key"] != bad_key]

    item = jitem("A1", "q1")
    bad_key = J.opaque_key(J.replicate_seed(0, 0), item)
    runner = JudgeRunner(mangle=never)
    run = J.Judge(client_for(settings, runner), workers=1).judge([item, jitem("A1", "q2")], seed=0)
    assert [i.key for i in run.failed] == [("A1", "q1")]
    assert [j.qid for j in run.judgments] == ["q2"]


# ---------------------------------------------------------------------------------------------
# Label mapping
# ---------------------------------------------------------------------------------------------


def judgment(arm: str, qid: str, label: str, rep: int = 0, **kw: Any) -> J.Judgment:
    base: dict[str, Any] = {
        "exp": "e",
        "arm": arm,
        "qid": qid,
        "type": "T1",
        "aspect": "answer",
        "replicate": rep,
        "label": label,
        "rationale": "r",
        "deterministic": None,
        "input_sha256": "x",
        "key": "k",
        "batch_id": "r0-b000",
        "position": 0,
        "batch_size": 1,
        "seed": rep,
        "attempt": 0,
        "prompt_id": "p",
        "prompt_sha256": "s",
        "model": OPUS,
        "resolved_model": OPUS,
        "effort": "high",
        "cli_version": "9",
        "cache_hit": False,
        "judged_at": "2026-11-22T00:00:00+00:00",
    }
    base.update(kw)
    return J.Judgment(**base)


def test_label_mapping_first_and_majority() -> None:
    js = [
        judgment("A1", "q1", "p", 0),
        judgment("A1", "q1", "c", 1),
        judgment("A1", "q1", "c", 2),
        judgment("A1", "q2", "c", 0),
        judgment("A1", "q2", "i", 1),
        judgment("A1", "q2", "p", 2),  # three-way tie → replicate 0's label
        judgment("A1", "q3", "i", 0),
        judgment("A1", "q4", "c", 0, aspect="explanation"),  # never in the judged mapping
        judgment("A1", "q5", "c", 0, deterministic=False),  # --all calibration item: excluded
    ]
    assert J.judged_mapping(js) == {("A1", "q1"): False, ("A1", "q2"): True, ("A1", "q3"): False}
    majority = J.judged_mapping(js, policy="majority")
    assert majority == {("A1", "q1"): True, ("A1", "q2"): True, ("A1", "q3"): False}
    with pytest.raises(ValueError, match="policy"):
        J.final_labels(js, policy="mode")  # type: ignore[arg-type]


def test_majority_tie_without_replicate_zero_label() -> None:
    js = [judgment("A1", "q1", "p", 0), judgment("A1", "q1", "c", 1), judgment("A1", "q1", "c", 2)]
    js += [judgment("A1", "q1", "i", 3), judgment("A1", "q1", "i", 4)]  # c 2, i 2, p 1
    assert J.final_labels(js, policy="majority")[("A1", "q1")].label == "c"


# ---------------------------------------------------------------------------------------------
# Experiment-level: selection, storage, resume, replicates, report
# ---------------------------------------------------------------------------------------------


def gi(qid: str, qtype: str, gold: dict[str, Any], *, template: str | None = None) -> GoldenItem:
    g = {"evidence_ids": [EV], "stores": ["vector"], **gold}
    if g.get("abstain"):
        g["evidence_ids"], g["stores"] = [], []
    return GoldenItem(
        qid=qid,
        type=qtype,  # type: ignore[arg-type]
        question=f"Question {qid}?",
        gold=Gold(**g),
        template_id=template,
        source_ids=["doc-a"],
    )


GOLDEN = [
    gi("t1-a", "T1", {"answer": "Within 7 working days.", "value_type": "text"}),
    gi("t1-b", "T1", {"answer": "Only on the unpaid amount.", "value_type": "text"}),
    gi("t4-a", "T4", {"answer": "From 2026-04-01 it is 3 days.", "value_type": "text"}),
    gi(
        "t5-a",
        "T5",
        {"answer": "₹1,180, because GST applies.", "value": 1180.0, "value_type": "number"},
        template="t5x",
    ),
    gi(
        "t5-b",
        "T5",
        {"answer": "₹500 under the slab rule.", "value": 500.0, "value_type": "number"},
        template="t5x",
    ),
    gi("t3-a", "T3", {"answer": "42", "value": 42.0, "value_type": "number"}, template="t3x"),
    gi(
        "t6-a",
        "T6",
        {"answer": "No such card.", "value_type": "none", "abstain": True},
        template="t6x",
    ),
]


def answers(arm: str) -> dict[str, Answer]:
    return {
        "t1-a": Answer(answer=f"{arm}: seven working days"),
        "t1-b": Answer(answer=f"{arm}: on the whole bill"),
        "t4-a": Answer(answer=f"{arm}: 3 days since April 2026"),
        "t5-a": Answer(answer=f"{arm}: ₹1,180 incl. GST", value=1180.0),  # core right
        "t5-b": Answer(answer=f"{arm}: ₹450", value=450.0),  # core wrong
        "t3-a": Answer(answer=f"{arm}: 42", value=42),
        "t6-a": Answer.abstain(f"{arm}: I could not find that card."),
    }


@pytest.fixture
def config(tmp_path: Path) -> ExperimentConfig:
    golden = tmp_path / "golden.jsonl"
    save_golden(golden, GOLDEN)
    cfg = ExperimentConfig.model_validate(
        {
            "name": "jx",
            "golden": str(golden),
            "arms": ["A1", "A2"],
            "output_dir": str(tmp_path / "raw"),
            "summary_dir": str(tmp_path / "summary"),
        }
    )
    for arm in cfg.arm_ids:
        for qid, ans in answers(arm).items():
            append_jsonl(cfg.arm_file(arm), ResultRecord(exp="jx", arm=arm, qid=qid, answer=ans))
    return cfg


def test_default_selection_and_all(config: ExperimentConfig) -> None:
    default = {(i.arm, i.qid): i.aspect for i in J.collect_items(config)}
    assert default == {
        (a, q): asp
        for a in ("A1", "A2")
        for q, asp in [
            ("t1-a", "answer"),
            ("t1-b", "answer"),
            ("t4-a", "answer"),
            ("t5-a", "explanation"),
        ]
    }
    every = J.collect_items(config, all_items=True)
    assert len(every) == 14
    det = {(i.arm, i.qid): i.deterministic for i in every}
    assert det[("A1", "t5-b")] is False
    assert det[("A1", "t3-a")] is True
    assert det[("A1", "t1-a")] is None


def label_by_answer(item: dict[str, Any]) -> str:
    text = item["system_answer"]
    if "whole bill" in text:
        return "i"
    if text.startswith("A2") and "April" in text:
        return "p"
    return "c"


def test_run_judge_writes_resumes_and_feeds_summarize(
    settings: LLMSettings, config: ExperimentConfig
) -> None:
    runner = JudgeRunner(label_for=label_by_answer)
    client = client_for(settings, runner)
    report = J.run_judge(config, client, batch_size=3, workers=2)
    assert report.replicates[0].n_to_judge == 8
    assert report.replicates[0].judged == 8
    stored = J.JudgmentStore(J.judgments_path(config)).load()
    assert len(stored) == 8
    assert {(j.arm, j.qid, j.replicate) for j in stored} == {
        (a, q, 0) for a in ("A1", "A2") for q in ("t1-a", "t1-b", "t4-a", "t5-a")
    }

    calls = len(runner.calls)
    again = J.run_judge(config, client, batch_size=3)
    assert again.replicates[0].n_done == 8
    assert again.replicates[0].n_to_judge == 0
    assert len(runner.calls) == calls  # nothing re-judged

    # A re-run answer makes that one judgment stale: only it is judged again.
    append_jsonl(
        config.arm_file("A1"),
        ResultRecord(exp="jx", arm="A1", qid="t1-b", answer=Answer(answer="A1: unpaid part")),
    )
    third = J.run_judge(config, client, batch_size=3)
    assert third.replicates[0].n_to_judge == 1
    assert third.replicates[0].judged == 1

    judged = J.load_judged(config)
    assert judged[("A1", "t1-b")] is True
    assert judged[("A2", "t1-b")] is False
    assert judged[("A2", "t4-a")] is False
    assert ("A1", "t5-a") not in judged
    a1 = summarize(config, judged=judged)["arms"]["A1"]
    assert a1["n_pending"] == 0

    rep = J.build_report(config)
    assert rep["n_stale_judgments"] == 0
    a2 = rep["arms"]["A2"]["judge_scored"]
    assert a2["overall"] == {
        "n": 3,
        "c": 1,
        "p": 1,
        "i": 1,
        "accuracy": round(1 / 3, 6),
        "partial_credit": 0.5,
    }
    t5 = rep["arms"]["A1"]["t5_explanation"]
    assert (t5["n_decided"], t5["n_core_correct"], t5["explanations"]["c"]) == (2, 1, 1)
    assert t5["core_accuracy"] == 0.5
    assert t5["strict_accuracy"] == 0.5


def test_torn_last_line_is_ignored_and_rejudged(
    settings: LLMSettings, config: ExperimentConfig
) -> None:
    runner = JudgeRunner()
    client = client_for(settings, runner)
    J.run_judge(config, client, arms=["A1"])
    path = J.judgments_path(config)
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(lines[:-1]) + lines[-1][:40])  # a killed append
    report = J.run_judge(config, client, arms=["A1"])
    assert report.replicates[0].n_to_judge == 1
    assert len(J.JudgmentStore(path).latest()) == 4


def test_replicates_run_on_a_stratified_subset(
    settings: LLMSettings, config: ExperimentConfig
) -> None:
    flip = {"n": 0}

    def unstable(item: dict[str, Any]) -> str:
        flip["n"] += 1
        return "p" if "April" in item["system_answer"] and flip["n"] % 2 else "c"

    runner = JudgeRunner(label_for=unstable)
    report = J.run_judge(
        config, client_for(settings, runner), replicates=3, subset=4, all_items=False
    )
    assert [r.n_items for r in report.replicates] == [8, 4, 4]
    stored = J.JudgmentStore(J.judgments_path(config)).load()
    reps = Counter(j.replicate for j in stored)
    assert reps == {0: 8, 1: 4, 2: 4}
    sub1 = {(j.arm, j.qid) for j in stored if j.replicate == 1}
    sub2 = {(j.arm, j.qid) for j in stored if j.replicate == 2}
    assert sub1 == sub2  # the same subset for every replicate pass
    assert len({j.seed for j in stored}) == 3
    rep = J.build_report(config)
    pairs = [tuple(t["replicates"]) for t in rep["test_retest"]]
    assert pairs == [(0, 1), (0, 2), (1, 2)]
    assert all(t["labels"]["n"] == 4 for t in rep["test_retest"])


def test_dry_run_makes_no_calls(settings: LLMSettings, config: ExperimentConfig) -> None:
    runner = JudgeRunner()
    report = J.run_judge(
        config, client_for(settings, runner), all_items=True, dry_run=True, batch_size=4
    )
    assert runner.calls == []
    assert report.replicates[0].n_to_judge == 14
    assert report.replicates[0].n_batches == 4  # 7 questions per arm: no question twice per batch


def test_all_items_report_agreement_with_the_deterministic_scorer(
    settings: LLMSettings, config: ExperimentConfig
) -> None:
    def harsh_on_t3(item: dict[str, Any]) -> str:
        return "i" if item["reference_value"] == 42.0 else "c"

    J.run_judge(config, client_for(settings, JudgeRunner(label_for=harsh_on_t3)), all_items=True)
    vs = J.build_report(config)["arms"]["A1"]["vs_deterministic"]
    # Deterministic: t3 right, t5-b wrong, t6 right; judge: t3 i, t5-b c, t6 c → 1 of 3 agree.
    assert vs == {"n": 3, "agree": 1, "percent_agreement": round(1 / 3, 6)}


# ---------------------------------------------------------------------------------------------
# Sampling and H3
# ---------------------------------------------------------------------------------------------


def test_stratified_sample_spreads_evenly_and_is_deterministic() -> None:
    entries = [(t, a, q) for t in ("T1", "T4", "T5") for a in ("A1", "A2") for q in range(20)]
    pick = J.stratified_sample(entries, 30, stratum=lambda e: (e[0], e[1]), seed=7)
    assert len(pick) == 30
    assert len(set(pick)) == 30
    assert set(Counter((t, a) for t, a, _ in pick).values()) == {5}
    assert pick == J.stratified_sample(entries, 30, stratum=lambda e: (e[0], e[1]), seed=7)
    assert pick != J.stratified_sample(entries, 30, stratum=lambda e: (e[0], e[1]), seed=8)
    # Uneven: every stratum gets 4 or 5.
    uneven = J.stratified_sample(entries, 27, stratum=lambda e: (e[0], e[1]), seed=7)
    assert set(Counter((t, a) for t, a, _ in uneven).values()) <= {4, 5}
    # A small stratum is exhausted and the rest fill up.
    small = [*entries[:3], *[("T9", "A9", q) for q in range(50)]]
    assert len(J.stratified_sample(small, 10, stratum=lambda e: e[0], seed=1)) == 10


def test_stratified_sample_prefers_distinct_questions() -> None:
    entries = [(a, q) for a in ("A1", "A2", "A3") for q in range(3)]
    pick = J.stratified_sample(entries, 3, stratum=lambda e: e[0], seed=3, distinct=lambda e: e[1])
    assert len({q for _, q in pick}) == 3


def test_h3_sample_is_blind_stratified_and_round_two_is_fresh(config: ExperimentConfig) -> None:
    first = J.draw_h3_sample(config, n=6, seed=1)
    assert len(first) == 6
    assert Counter((q.type, q.aspect) for q in first) == {
        ("T1", "answer"): 2,
        ("T4", "answer"): 2,
        ("T5", "explanation"): 2,
    }
    for q in first:
        dumped = q.model_dump_json()
        assert "A1" not in dumped.replace(q.system_answer, "")  # arm only inside fixture text
        assert '"arm"' not in dumped
        assert '"qid"' not in dumped
        assert "citations" not in dumped
        assert q.evidence_ids == [EV]
    assert [q.position for q in first] == list(range(6))
    assert all(q.instructions for q in first if q.aspect == "explanation")
    second = J.draw_h3_sample(config, n=8, seed=1, round_=2, exclude={q.item_key for q in first})
    assert {q.item_key for q in second}.isdisjoint({q.item_key for q in first})
    assert len(second) == 2
    assert all(q.round == 2 for q in second)


def human(key: str, label: str, who: str = "ann", minute: int = 0, **kw: Any) -> J.HumanLabel:
    return J.HumanLabel(
        item_key=key,
        label=label,  # type: ignore[arg-type]
        annotator=who,
        labeled_at=datetime(2026, 11, 22, 10, minute, tzinfo=UTC),
        **kw,
    )


def write_labels(path: Path, labels: list[J.HumanLabel]) -> None:
    path.write_text("".join(x.model_dump_json() + "\n" for x in labels))


def test_agreement_wiring(settings: LLMSettings, config: ExperimentConfig, tmp_path: Path) -> None:
    runner = JudgeRunner(label_for=label_by_answer)
    J.run_judge(config, client_for(settings, runner))
    queue = J.draw_h3_sample(config, n=8, seed=2)
    qpath = J.write_queue(tmp_path / "queue.jsonl", queue)
    judgments, _ = J.current_judgments(config)
    by_key = {J.item_key("jx", j.arm, j.qid): j for j in judgments}
    # Human agrees except on two items, and is unsure on one.
    humans: list[J.HumanLabel] = []
    flips = {"c": "p", "p": "i", "i": "c"}
    for n, q in enumerate(queue):
        jl = by_key[q.item_key].label
        label = "u" if n == 0 else (flips[jl] if n in (1, 2) else jl)
        humans.append(human(q.item_key, label))
    humans.append(human(queue[3].item_key, "i", minute=1))  # a later relabel wins
    lpath = tmp_path / "labels.jsonl"
    write_labels(lpath, humans)

    res = J.compute_agreement(config, labels_path=lpath, queue_path=qpath)
    pairs = [
        (h.label, by_key[h.item_key].label)
        for h in J.latest_human_labels(J.load_human_labels(lpath)).values()
        if h.label != "u"
    ]
    assert res["n_paired"] == 8
    assert res["n_unsure"] == 1
    assert res["labels"]["n"] == 7
    h, m = [p[0] for p in pairs], [p[1] for p in pairs]
    assert res["labels"]["kappa"]["estimate"] == pytest.approx(cohens_kappa(h, m), abs=1e-6)
    assert res["labels"]["pi"]["estimate"] == pytest.approx(scotts_pi(h, m), abs=1e-6)
    assert len(res["disagreements"]) == sum(x != y for x, y in pairs)
    assert sum(sum(row.values()) for row in res["confusion_human_rows_judge_cols"].values()) == 7
    assert res["verdict"] == J.agreement_verdict(cohens_kappa(h, m))

    # A changed answer after sampling makes the label stale; a second annotator needs choosing.
    stale_queue = [
        q.model_copy(update={"answer_sha256": "0" * 64}) if n == 4 else q
        for n, q in enumerate(queue)
    ]
    J.write_queue(qpath, stale_queue)
    write_labels(lpath, [*humans, human(queue[5].item_key, "c", who="other")])
    with pytest.raises(ValueError, match="annotator"):
        J.compute_agreement(config, labels_path=lpath, queue_path=qpath)
    res2 = J.compute_agreement(config, labels_path=lpath, queue_path=qpath, annotator="ann")
    assert res2["n_stale"] == 1
    assert res2["n_paired"] == 7


@pytest.mark.parametrize(
    ("kappa", "verdict"),
    [
        (0.85, "accept"),
        (0.7, "accept"),
        (0.65, "accept_with_caveat"),
        (0.6, "accept_with_caveat"),
        (0.59, "revise_rubric"),
        (float("nan"), "undefined"),
    ],
)
def test_agreement_thresholds(kappa: float, verdict: str) -> None:
    assert J.agreement_verdict(kappa) == verdict


def test_cli_h3_sample_and_agreement(
    settings: LLMSettings, config: ExperimentConfig, tmp_path: Path
) -> None:
    J.run_judge(config, client_for(settings, JudgeRunner()))
    cfg_path = tmp_path / "jx.yaml"
    cfg_path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
    qpath, lpath = tmp_path / "q.jsonl", tmp_path / "l.jsonl"
    cli = CliRunner()
    res = cli.invoke(app, ["eval", "h3-sample", str(cfg_path), "--n", "4", "--out", str(qpath)])
    assert res.exit_code == 0, res.output
    assert len(J.load_queue(qpath)) == 4
    res = cli.invoke(app, ["eval", "h3-sample", str(cfg_path), "--n", "4", "--out", str(qpath)])
    assert res.exit_code == 2  # exists: needs --fresh or --overwrite
    res = cli.invoke(
        app, ["eval", "h3-sample", str(cfg_path), "--n", "2", "--out", str(qpath), "--fresh"]
    )
    assert res.exit_code == 0, res.output
    queue = J.load_queue(qpath)
    assert len(queue) == 6
    assert {q.round for q in queue} == {1, 2}
    write_labels(lpath, [human(q.item_key, "c") for q in queue])
    res = cli.invoke(
        app,
        ["eval", "agreement", str(cfg_path), "--labels", str(lpath), "--queue", str(qpath)],
    )
    assert res.exit_code == 0, res.output
    out: Mapping[str, Any] = json.loads((config.results_dir / J.AGREEMENT_FILE).read_text())
    assert out["n_paired"] == 6
    assert out["labels"]["percent_agreement"]["estimate"] == 1.0
