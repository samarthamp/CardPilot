"""The experiment summarizer on a hand-checkable fixture (golden_smoke.jsonl, 8 items).

Arm A1: correct on 02, 04, 06, 07; wrong on 03, 05; 08 failed (error → wrong); 01 is free text
(pending). Accuracy 4/7. Arm A3 (routes): correct on 02, 03, 04, 05, 08; wrong on 06, 07;
01 pending. Accuracy 5/7. Paired A1 vs A3 on the 7 decided items: b (A1 only) = {06, 07} = 2,
c (A3 only) = {03, 05, 08} = 3, exact p = min(1, 2 · P(X ≤ 2 | n = 5)) = 2 · 16/32 = 1.
Arm A9 has records for two items only (six missing).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from cardpilot.agent.state import Answer, Store
from cardpilot.cli import app
from cardpilot.evaluation.runner import ExperimentConfig
from cardpilot.evaluation.schema import Latency, ResultRecord, append_jsonl
from cardpilot.evaluation.summarize import summarize, to_markdown, write_summary
from fixtures.fake_arms import GOLDEN_SMOKE, GOLDEN_SMOKE_SHA256, golden_items

GOLD = {i.qid: i for i in golden_items()}


def right(qid: str) -> Answer:
    gold = GOLD[qid].gold
    if gold.abstain:
        return Answer.abstain("cannot say")
    return Answer(answer=gold.answer, value=gold.value)


WRONG: dict[str, Answer] = {
    "smoke-03": Answer(answer="x", value=["hdfc-millennia"]),
    "smoke-05": Answer(answer="x", value=450),
    "smoke-06": Answer(answer="x", value=False),
    "smoke-07": Answer(answer="It is ₹500", value="₹500"),  # answered an unanswerable item
}

ROUTES: dict[str, list[Store]] = {
    "smoke-01": ["vector"],
    "smoke-02": ["graph"],
    "smoke-03": ["graph"],
    "smoke-04": ["sql"],
    "smoke-05": ["sql"],
    "smoke-06": ["sql"],  # gold is sql + vector: the one routing miss
    "smoke-07": [],
    "smoke-08": [],
}


def rec(arm: str, qid: str, answer: Answer | None, **extra: Any) -> ResultRecord:
    return ResultRecord(
        exp="s",
        arm=arm,
        qid=qid,
        answer=answer,
        notional_usd=0.0 if answer is None else 0.01,
        llm_calls=0 if answer is None else 2,
        latency_ms=Latency(total=100.0 * int(qid[-1])),
        error="RuntimeError: boom" if answer is None else None,
        **extra,
    )


@pytest.fixture
def config(tmp_path: Path) -> ExperimentConfig:
    cfg = ExperimentConfig.model_validate(
        {
            "name": "s",
            "golden": str(GOLDEN_SMOKE),
            "golden_sha256": GOLDEN_SMOKE_SHA256,
            "arms": ["A1", "A3", "A9"],
            "comparisons": [["A1", "A3"]],
            "output_dir": str(tmp_path / "raw"),
            "summary_dir": str(tmp_path / "summary"),
        }
    )
    a1 = {q: right(q) for q in GOLD} | {q: WRONG[q] for q in ("smoke-03", "smoke-05")}
    a1["smoke-08"] = None  # type: ignore[assignment]
    for qid, answer in a1.items():
        append_jsonl(cfg.arm_file("A1"), rec("A1", qid, answer))
    a3 = {q: right(q) for q in GOLD} | {q: WRONG[q] for q in ("smoke-06", "smoke-07")}
    for qid, answer in a3.items():
        append_jsonl(cfg.arm_file("A3"), rec("A3", qid, answer, route=ROUTES[qid]))
    for qid in ("smoke-02", "smoke-04"):
        append_jsonl(cfg.arm_file("A9"), rec("A9", qid, right(qid)))
    return cfg


def test_accuracy_wilson_and_counts(config: ExperimentConfig) -> None:
    s = summarize(config)["arms"]
    a1, a3 = s["A1"], s["A3"]
    assert (a1["n_scored"], a1["n_correct"], a1["n_pending"], a1["n_errors"]) == (7, 4, 1, 1)
    assert a1["accuracy"]["estimate"] == pytest.approx(4 / 7, abs=1e-6)
    assert a1["accuracy"]["low"] == pytest.approx(0.2505, abs=1e-4)  # hand-computed Wilson
    assert a1["accuracy"]["high"] == pytest.approx(0.8418, abs=1e-4)
    assert (a3["n_scored"], a3["n_correct"], a3["n_pending"]) == (7, 5, 1)
    assert a3["accuracy"]["low"] == pytest.approx(0.3589, abs=1e-4)
    assert a3["accuracy"]["high"] == pytest.approx(0.9178, abs=1e-4)
    assert a1["pending_qids"] == ["smoke-01"]
    assert a1["error_qids"] == ["smoke-08"]

    by_type = a1["by_type"]
    assert by_type["T1"]["n_pending"] == 1
    assert by_type["T1"]["accuracy"] is None
    assert (by_type["T2"]["n_correct"], by_type["T2"]["n_scored"]) == (1, 2)
    assert (by_type["T3"]["n_correct"], by_type["T3"]["n_scored"]) == (1, 2)
    assert (by_type["T6"]["n_correct"], by_type["T6"]["n_errors"]) == (1, 1)

    a9 = s["A9"]
    assert (a9["n_records"], a9["n_missing"], a9["n_correct"]) == (2, 6, 2)


def test_cluster_robust_cis(config: ExperimentConfig) -> None:
    cr = summarize(config)["arms"]["A1"]["accuracy_cluster_robust"]
    # 7 decided items: templates t2-lounge (2), t3-spend (2), t5-late-fee, t6-fake-card,
    # t6-future → 5 clusters; by source only smoke-06 has one, the rest are singletons → 7.
    assert cr["template"]["n_clusters"] == 5
    assert cr["source"]["n_clusters"] == 7
    assert cr["template"]["estimate"] == pytest.approx(4 / 7, abs=1e-6)


def test_mcnemar_holm_and_paired_diffs(config: ExperimentConfig) -> None:
    (cmp,) = summarize(config)["comparisons"]
    assert (cmp["a"], cmp["b"], cmp["n_paired"]) == ("A1", "A3", 7)
    assert (cmp["mcnemar"]["b"], cmp["mcnemar"]["c"]) == (2, 3)
    assert cmp["mcnemar"]["p_value"] == pytest.approx(1.0)
    assert cmp["mcnemar"]["p_holm"] == pytest.approx(1.0)
    assert cmp["accuracy_diff"]["estimate"] == pytest.approx(4 / 7 - 5 / 7, abs=1e-6)
    # A1's failed item cost nothing, A3's answer cost 0.01: mean diff over 8 items = −0.01/8
    assert cmp["notional_usd_diff"]["estimate"] == pytest.approx(-0.01 / 8, abs=1e-6)


def test_abstention_routing_and_system(config: ExperimentConfig) -> None:
    s = summarize(config)["arms"]
    ab = s["A1"]["abstention"]
    assert (ab["n_abstained"], ab["n_unanswerable"]) == (1, 2)
    assert (ab["precision"], ab["recall"]) == (1.0, 0.5)
    assert ab["f1"] == pytest.approx(2 / 3, abs=1e-6)

    assert s["A1"]["routing"] is None  # A1 records no route
    rt = s["A3"]["routing"]
    assert rt["n"] == 8
    assert rt["exact_set_accuracy"] == pytest.approx(7 / 8)
    assert rt["per_store"]["vector"]["recall"] == pytest.approx(0.5)
    assert rt["per_store"]["vector"]["precision"] == pytest.approx(1.0)

    sm = s["A1"]["system"]
    assert sm["total_notional_usd"] == pytest.approx(0.07)  # 7 answered × $0.01
    assert sm["cost_per_correct_usd"] == pytest.approx(0.07 / 4, abs=1e-6)
    assert sm["n_pending"] == 1
    assert sm["latency_total_p50"] == pytest.approx(500.0)  # nearest rank of 100…800
    assert s["A3"]["system"]["cost_per_correct_usd"] == pytest.approx(0.08 / 5, abs=1e-6)


def test_judged_verdicts_fill_pending(config: ExperimentConfig) -> None:
    a1 = summarize(config, judged={("A1", "smoke-01"): True})["arms"]["A1"]
    assert (a1["n_scored"], a1["n_correct"], a1["n_pending"]) == (8, 5, 0)
    assert a1["accuracy"]["low"] == pytest.approx(0.3057, abs=1e-4)


def test_written_files_and_cli(config: ExperimentConfig, tmp_path: Path) -> None:
    summary = summarize(config)
    json_path, md_path = write_summary(summary, config.results_dir)
    assert json.loads(json_path.read_text())["arms"]["A1"]["n_correct"] == 4
    md = md_path.read_text()
    assert md == to_markdown(summary)
    assert "| A1 | 7 | 4 | 57.1 [25.0, 84.2]" in md
    assert "| A1 vs A3 | 7 | 2 | 3 | 1.0000 | 1.0000 |" in md

    config_file = tmp_path / "s.yaml"
    config_file.write_text(yaml.safe_dump(config.model_dump(mode="json")))
    md_path.unlink()
    result = CliRunner().invoke(app, ["eval", "summarize", str(config_file)])
    assert result.exit_code == 0, result.output
    assert md_path.exists()
    assert "A1: 57.1%" in result.output
