"""Deterministic scorers and metrics: hand-computed values and sklearn cross-checks."""

from __future__ import annotations

import math
import random
from datetime import date
from typing import Any

import numpy as np
import pytest
from sklearn.metrics import ndcg_score

from cardpilot.agent.state import Answer
from cardpilot.evaluation.metrics import (
    AliasMap,
    abstention_scores,
    citation_precision,
    coerce_bool,
    coerce_number,
    coerce_set,
    evidence_hit,
    ndcg_at_k,
    normalize_text,
    parse_date,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    retrieval_scores,
    routing_scores,
    score_answer,
    score_bool,
    score_categorical,
    score_date,
    score_item,
    score_number,
    score_set,
    system_metrics,
)
from cardpilot.evaluation.schema import Gold, GoldenItem, ResultRecord
from cardpilot.llm.ledger import percentile as ledger_percentile

# ---------------------------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------------------------

RANKED = ["a", "x", "b", "y", "a", "c"]  # "a" repeats: counted once, at rank 1
GOLD = {"a", "b", "c", "d"}


def test_recall_precision_mrr_hit_by_hand() -> None:
    assert recall_at_k(RANKED, GOLD, 1) == 0.25
    assert recall_at_k(RANKED, GOLD, 3) == 0.5
    assert recall_at_k(RANKED, GOLD, 10) == 0.75  # "d" never retrieved
    assert precision_at_k(RANKED, GOLD, 3) == pytest.approx(2 / 3)
    assert precision_at_k(RANKED, GOLD, 10) == 0.3  # 3 relevant of k=10 (denominator k)
    assert reciprocal_rank(RANKED, GOLD) == 1.0
    assert reciprocal_rank(["x", "y", "b"], GOLD) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x", "y", "b"], GOLD, k=2) == 0.0
    assert evidence_hit(["x", "c"], GOLD)
    assert not evidence_hit(["x", "c"], GOLD, k=1)
    with pytest.raises(ValueError, match="undefined"):
        recall_at_k(RANKED, set(), 5)
    with pytest.raises(ValueError, match="k must"):
        recall_at_k(RANKED, GOLD, 0)


def test_ndcg_binary_by_hand() -> None:
    # Relevant at ranks 1 and 3 of 3; 4 gold ids → IDCG@3 = 1 + 1/log2(3) + 1/2.
    dcg = 1 + 1 / 2
    idcg = 1 + 1 / math.log2(3) + 1 / 2
    assert ndcg_at_k(["a", "x", "b"], GOLD, 3) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(["a", "b", "c", "d"], GOLD, 4) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "y"], GOLD, 2) == 0.0


def test_ndcg_graded_by_hand() -> None:
    grades = {"a": 3.0, "b": 2.0, "c": 1.0, "z": 0.0}  # grade 0 is not relevant
    dcg = 1.0 / 1 + 3.0 / math.log2(3)  # c at rank 1, a at rank 2
    idcg = 3.0 + 2.0 / math.log2(3)
    assert ndcg_at_k(["c", "a"], grades, 2) == pytest.approx(dcg / idcg)
    assert recall_at_k(["z", "a"], grades, 2) == pytest.approx(1 / 3)


def _sklearn_ndcg(ranked: list[str], grades: dict[str, float], k: int) -> float:
    universe = list(dict.fromkeys([*ranked, *grades]))
    y_true = [[grades.get(d, 0.0) for d in universe]]
    # Retrieved docs get descending scores; unretrieved ones sit below all of them.
    y_score = [[float(len(ranked) - ranked.index(d)) if d in ranked else -1.0 for d in universe]]
    return float(ndcg_score(y_true, y_score, k=k))


def test_ndcg_matches_sklearn_on_random_rankings() -> None:
    rng = random.Random(7)
    docs = [f"d{i}" for i in range(30)]
    for _ in range(200):
        ranked = rng.sample(docs, 12)
        relevant = rng.sample(docs, rng.randint(1, 6))
        grades = {d: float(rng.randint(1, 3)) for d in relevant}
        for k in (1, 3, 5, 10):
            assert ndcg_at_k(ranked, grades, k) == pytest.approx(_sklearn_ndcg(ranked, grades, k))
            binary = dict.fromkeys(relevant, 1.0)
            assert ndcg_at_k(ranked, set(relevant), k) == pytest.approx(
                _sklearn_ndcg(ranked, binary, k)
            )


def test_resolver_credits_each_gold_id_once() -> None:
    # A fixed chunk "f1" overlaps both gold structural chunks s1 and s2; "kg:x" is built from s1.
    mapping = {"f1": ["s1", "s2"], "kg:x": ["s1"]}

    def resolver(item: str) -> list[str]:
        return mapping.get(item, [])

    gold = {"s1", "s2"}
    assert recall_at_k(["f1"], gold, 1, resolver=resolver) == 1.0
    assert precision_at_k(["kg:x", "f1"], gold, 2, resolver=resolver) == 1.0
    assert ndcg_at_k(["f1", "kg:x"], gold, 2, resolver=resolver) == pytest.approx(
        1 / (1 + 1 / math.log2(3))
    )
    assert reciprocal_rank(["q", "kg:x"], gold, resolver=resolver) == 0.5
    assert citation_precision(["kg:x", "zzz", "kg:x"], gold, resolver=resolver) == 0.5
    assert citation_precision([], gold) is None


def test_retrieval_scores_keys() -> None:
    scores = retrieval_scores(RANKED, GOLD, ks=(1, 5))
    assert set(scores) == {
        "recall@1",
        "precision@1",
        "ndcg@1",
        "hit@1",
        "recall@5",
        "precision@5",
        "ndcg@5",
        "hit@5",
        "mrr",
    }
    assert scores["recall@5"] == 0.75
    assert scores["hit@1"] == 1.0


# ---------------------------------------------------------------------------------------------
# Coercion and normalisation
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (1234, 1234.0),
        (12.5, 12.5),
        ("₹1,23,456.50", 123456.5),
        ("Rs. 1,234", 1234.0),
        ("2.5%", 2.5),
        ("-500", -500.0),
        ("−500", -500.0),
        ("1.2 lakh", 120000.0),
        ("₹3 crore", 30000000.0),
        (".5", 0.5),
        ("between 1 and 2", None),  # ambiguous
        ("none", None),
        (True, None),
        (float("nan"), None),
        (["1"], None),
    ],
)
def test_coerce_number(raw: object, expected: float | None) -> None:
    assert coerce_number(raw) == expected


def test_normalize_and_aliases() -> None:
    assert normalize_text("  HDFC   Millennia! ") == "hdfc millennia"
    assert normalize_text("Swiggy & Zomato") == "swiggy and zomato"
    assert normalize_text("food_delivery") == "food delivery"
    aliases = AliasMap({"hdfc-millennia": ["HDFC Millennia", "Millennia", "HDFC Millenia"]})
    assert aliases.canonical("HDFC Millenia") == "hdfc millennia"
    assert aliases.canonical("millennia.") == "hdfc millennia"
    assert aliases.canonical("Unknown Card") == "unknown card"
    with pytest.raises(ValueError, match="two names"):
        AliasMap({"a": ["Ace"], "b": ["ace"]})


def test_coerce_set_bool_date() -> None:
    assert coerce_set("A, B; and C\n") == ["A", " B", "C"]
    assert coerce_set(["x", "y"]) == ["x", "y"]
    assert coerce_set(3) is None
    assert coerce_bool("Yes.") is True
    assert coerce_bool("false") is False
    assert coerce_bool("maybe") is None
    assert coerce_bool(1) is None
    for text in ("2027-04-01", "1 April 2027", "April 1, 2027", "1st Apr 2027", "01/04/2027"):
        assert parse_date(text) == date(2027, 4, 1), text
    assert parse_date("2027-04-01T10:00:00") == date(2027, 4, 1)
    assert parse_date("next April") is None


# ---------------------------------------------------------------------------------------------
# Answer scorers
# ---------------------------------------------------------------------------------------------


def test_score_number_tolerance_and_floor() -> None:
    assert score_number(10050, 10000).correct  # +0.5% is inside
    assert not score_number(10051, 10000).correct
    assert score_number("₹9,950", 10000).correct
    assert score_number(0.004, 0).correct  # absolute floor near zero
    assert not score_number(0.02, 0).correct
    assert score_number(105, 100, rel_tol=0.05).correct
    result = score_number("about 5 or 6", 5)
    assert result.correct is False
    assert result.detail["reason"] == "unparseable_number"


def test_score_set() -> None:
    aliases = AliasMap({"hdfc-millennia": ["HDFC Millennia"], "sbi-cashback": ["SBI Cashback"]})
    exact = score_set(
        ["SBI Cashback", "hdfc millennia"], ["hdfc-millennia", "sbi-cashback"], aliases=aliases
    )
    assert exact.correct
    assert exact.partial == 1.0
    partial = score_set(
        ["HDFC Millennia", "Axis Ace"], ["hdfc-millennia", "sbi-cashback"], aliases=aliases
    )
    assert partial.correct is False
    assert partial.partial == pytest.approx(0.5)  # P = R = 1/2
    assert partial.detail["missing"] == ["sbi cashback"]
    assert partial.detail["extra"] == ["axis ace"]
    assert score_set([], []).correct
    assert score_set([], ["a"]).partial == 0.0
    assert score_set("a, b", ["B", "A"]).correct


def test_score_bool_categorical_date() -> None:
    assert score_bool(True, True).correct
    assert score_bool("no", False).correct
    assert not score_bool("unclear", False).correct
    aliases = AliasMap({"hdfc-millennia": ["Millennia"]})
    assert score_categorical("Millennia", "hdfc-millennia", aliases=aliases).correct
    assert not score_categorical("SBI Cashback", "hdfc-millennia", aliases=aliases).correct
    assert not score_categorical(3, "x").correct
    assert score_date("1 April 2027", "2027-04-01").correct
    assert not score_date("2027-04-02", "2027-04-01").correct


def gold(**data: Any) -> Gold:
    base: dict[str, Any] = {"answer": "ref", "evidence_ids": [], "stores": ["sql"]}
    return Gold.model_validate(base | data)


def test_score_answer_dispatch_and_abstention() -> None:
    number = gold(value=100.0, value_type="number")
    assert score_answer(Answer(answer="₹100", value=100.4), number).correct
    assert (
        score_answer(
            Answer(answer="", value=100.4), gold(value=100, value_type="number", tolerance=0.001)
        ).correct
        is False
    )
    assert score_answer(None, number).detail["reason"] == "no_answer"
    abstained = Answer.abstain("not sure")
    assert score_answer(abstained, number).detail["reason"] == "abstained_on_answerable"
    missing = Answer(answer="about a hundred", value=None)
    assert score_answer(missing, number).correct is False
    assert score_answer(missing, number, missing_value="judge").correct is None

    unanswerable = gold(value_type="none", abstain=True, stores=[])
    assert score_answer(abstained, unanswerable).correct
    assert score_answer(Answer(answer="2%", value=2.0), unanswerable).correct is False

    free_text = gold(value_type="text", value=None)
    pending = score_answer(Answer(answer="Within 7 working days.", value=None), free_text)
    assert pending.correct is None
    assert pending.needs_judge

    assert score_answer(Answer(answer="", value=["a"]), gold(value=["A"], value_type="set")).correct
    assert score_answer(Answer(answer="", value="yes"), gold(value=True, value_type="bool")).correct
    assert score_answer(
        Answer(answer="", value="2027-04-01"), gold(value="2027-04-01", value_type="date")
    ).correct
    categorical = gold(value="late_fee", value_type="text")
    assert score_answer(Answer(answer="", value="Late fee"), categorical).correct
    assert score_answer(Answer(answer="", value="annual fee"), categorical).correct is False


def test_abstention_scores() -> None:
    scores = abstention_scores([True, True, False, False], [True, False, True, False])
    assert scores.precision == 0.5
    assert scores.recall == 0.5
    assert scores.f1 == 0.5
    none = abstention_scores([False, False], [False, False])
    assert none.precision is None
    assert none.recall is None


# ---------------------------------------------------------------------------------------------
# Routing, system, item glue
# ---------------------------------------------------------------------------------------------


def test_routing_scores() -> None:
    predicted = [{"sql"}, {"vector", "graph"}, {"graph"}, set()]
    gold_stores = [["sql"], ["vector"], ["graph", "sql"], []]
    scores = routing_scores(predicted, gold_stores)
    assert scores.exact_set_accuracy == 0.5
    assert scores.per_store["sql"].precision == 1.0
    assert scores.per_store["sql"].recall == 0.5
    assert scores.per_store["graph"].precision == 0.5
    assert scores.per_store["graph"].recall == 1.0
    assert scores.per_store["vector"].f1 == 1.0
    empty = routing_scores([{"sql"}], [["sql"]])
    assert empty.per_store["vector"].precision is None


def test_percentile_matches_ledger() -> None:
    rng = random.Random(3)
    for n in (0, 1, 2, 5, 20, 101):
        values = [rng.uniform(0, 1000) for _ in range(n)]
        for q in (0.0, 0.5, 0.9, 0.95, 1.0):
            assert percentile(values, q) == ledger_percentile(values, q)
    assert percentile([5.0, 1.0, 3.0], 0.5) == 3.0


def rec(qid: str, usd: float, total_ms: float, **overrides: Any) -> ResultRecord:
    data: dict[str, Any] = {
        "exp": "e1",
        "arm": "A5",
        "qid": qid,
        "answer": Answer(answer="x", value=1.0, citations=["sql:transactions:t1"]),
        "route": ["sql"],
        "evidence_ids": ["sql:transactions:t9", "sql:transactions:t1"],
        "llm_calls": 3,
        "tokens": {"in": 100, "out": 10, "cache_read": 1000, "cache_write": 50},
        "notional_usd": usd,
        "latency_ms": {"retrieval": total_ms / 10, "llm": total_ms * 0.9, "total": total_ms},
    }
    return ResultRecord.model_validate(data | overrides)


def test_system_metrics() -> None:
    records = [
        rec("q1", 0.01, 1000),
        rec("q2", 0.02, 3000),
        rec("q3", 0.03, 2000, answer=None, error="timeout"),
        rec("q4", 0.04, 4000),
    ]
    metrics = system_metrics(records, {"q1": True, "q2": False, "q4": True})
    assert metrics.n == 4
    assert metrics.n_errors == 1
    assert metrics.n_correct == 2
    assert metrics.n_pending == 1  # q3 has no verdict
    assert metrics.total_notional_usd == pytest.approx(0.10)
    assert metrics.cost_per_correct_usd == pytest.approx(0.05)
    assert metrics.mean_llm_calls == 3
    assert metrics.mean_cache_read == 1000
    assert metrics.latency_total_p50 == ledger_percentile([1000, 3000, 2000, 4000], 0.5)
    assert metrics.latency_total_p95 == 4000
    assert system_metrics(records[:1], {"q1": False}).cost_per_correct_usd is None


def test_score_item() -> None:
    item = GoldenItem.model_validate(
        {
            "qid": "q1",
            "type": "T3",
            "question": "How much?",
            "gold": {
                "answer": "₹1",
                "value": 1.0,
                "value_type": "number",
                "evidence_ids": ["sql:transactions:t1"],
                "stores": ["sql"],
            },
            "template_id": "t",
        }
    )
    scored = score_item(item, rec("q1", 0.01, 1000), ks=(1, 2))
    assert scored.score.correct
    assert scored.retrieval is not None
    assert scored.retrieval["recall@1"] == 0.0
    assert scored.retrieval["recall@2"] == 1.0
    assert scored.retrieval["mrr"] == 0.5
    assert scored.citation_precision == 1.0
    assert scored.route_exact is True
    assert score_item(item, rec("q1", 0.01, 1000, route=None)).route_exact is None
    with pytest.raises(ValueError, match="qid mismatch"):
        score_item(item, rec("q2", 0.01, 1000))
    assert np.isfinite(scored.score.partial)
