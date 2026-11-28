"""Golden-item and result-record contracts, JSONL I/O and the freeze hash."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from cardpilot.agent.state import Answer
from cardpilot.evaluation.schema import (
    GoldenItem,
    ResultRecord,
    Tokens,
    append_jsonl,
    check_golden_set,
    golden_file_sha256,
    golden_sha256,
    load_golden,
    load_results,
    save_golden,
    save_jsonl,
)


def golden(qid: str = "t3-0001", **overrides: Any) -> GoldenItem:
    data: dict[str, Any] = {
        "qid": qid,
        "type": "T3",
        "question": "How much did I spend on food delivery in Q2 2026?",
        "gold": {
            "answer": "₹12,345.50",
            "value": 12345.5,
            "value_type": "number",
            "tolerance": None,
            "evidence_ids": ["sql:transactions:t0000001", "sql:transactions:t0000002"],
            "stores": ["sql"],
            "abstain": False,
        },
        "template_id": "t3-category-quarter",
        "source_ids": [],
        "meta": {"user_id": "u0001"},
    }
    data.update(overrides)
    return GoldenItem.model_validate(data)


def t6(qid: str = "t6-0001") -> GoldenItem:
    return GoldenItem.model_validate(
        {
            "qid": qid,
            "type": "T6",
            "question": "What's the reward rate on the HDFC Zephyr card?",
            "gold": {"answer": "No such card.", "value_type": "none", "abstain": True},
            "template_id": "t6-fake-card",
        }
    )


def test_golden_item_round_trip_matches_contract_fields() -> None:
    item = golden()
    dumped = item.model_dump(mode="json")
    assert set(dumped) == {"qid", "type", "question", "gold", "template_id", "source_ids", "meta"}
    assert set(dumped["gold"]) == {
        "answer",
        "value",
        "value_type",
        "tolerance",
        "evidence_ids",
        "stores",
        "abstain",
    }
    assert GoldenItem.model_validate_json(item.model_dump_json()) == item
    assert item.gold.rel_tolerance == 0.005
    assert golden(gold={**dumped["gold"], "tolerance": 0.01}).gold.rel_tolerance == 0.01


@pytest.mark.parametrize(
    "gold_patch",
    [
        {"value": "12345"},  # a number item needs a numeric value
        {"value": True},  # bool is not a number
        {"value_type": "set"},  # value is not a list
        {"value_type": "date", "value": "1 April 2027", "tolerance": None},
        {"value_type": "date", "value": "2027-02-30", "tolerance": None},
        {"value_type": "bool", "tolerance": None},
        {"value_type": "text", "value": "x", "tolerance": 0.01},  # tolerance on text
        {"abstain": True},  # abstain needs value_type none
        {"evidence_ids": ["transactions:t1"]},  # malformed evidence id
        {"evidence_ids": ["sql:transactions:t1", "sql:transactions:t1"]},
        {"stores": ["sql", "sql"]},
        {"stores": ["warehouse"]},
        {"tolerance": -0.1},
        {"unknown_field": 1},
    ],
)
def test_gold_validation_rejects(gold_patch: dict[str, Any]) -> None:
    base = golden().gold.model_dump(mode="json")
    with pytest.raises(ValidationError):
        golden(gold={**base, **gold_patch})


def test_value_types_accepted() -> None:
    base = golden().gold.model_dump(mode="json") | {"tolerance": None}
    for patch in (
        {"value_type": "set", "value": ["HDFC Millennia"]},
        {"value_type": "bool", "value": False},
        {"value_type": "date", "value": "2027-04-01"},
        {"value_type": "text", "value": "hdfc-millennia"},
        {"value_type": "text", "value": None},
        {"value_type": "number", "value": 0},
    ):
        golden(gold={**base, **patch})


def test_item_level_rules() -> None:
    with pytest.raises(ValidationError):
        golden(type="T6")  # T6 must abstain
    with pytest.raises(ValidationError):
        GoldenItem.model_validate(t6().model_dump(mode="json") | {"type": "T1"})
    with pytest.raises(ValidationError):
        golden(qid="has space")
    with pytest.raises(ValidationError):
        golden(extra=1)


def test_cluster_keys() -> None:
    assert golden().cluster_key() == "template:t3-category-quarter"
    t1 = golden(template_id=None, source_ids=["rbi-b", "rbi-a"])
    assert t1.cluster_key() == "source:rbi-a+rbi-b"
    assert golden(source_ids=["x"]).cluster_key("source") == "source:x"
    assert golden(template_id=None).cluster_key() == "qid:t3-0001"


def test_check_golden_set() -> None:
    base = golden().gold.model_dump(mode="json")
    items = [
        golden(),
        golden(),  # duplicate qid
        golden("t3-0002", gold={**base, "stores": []}),
        golden("t3-0003", gold={**base, "evidence_ids": []}),
        t6(),  # abstain items need neither stores nor evidence
    ]
    assert check_golden_set(items) == [
        "t3-0001: duplicate qid",
        "t3-0002: no gold stores",
        "t3-0003: no gold evidence ids",
    ]
    assert check_golden_set([golden(), t6()]) == []


def test_freeze_hash_is_order_and_format_independent(tmp_path: Path) -> None:
    items = [golden("t3-0002"), t6(), golden("t3-0001")]
    digest = golden_sha256(items)
    assert digest == golden_sha256(list(reversed(items)))
    path = tmp_path / "golden" / "v1.jsonl"
    assert save_golden(path, items) == digest
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest  # the file is canonical
    assert [i.qid for i in load_golden(path)] == ["t3-0001", "t3-0002", "t6-0001"]
    # Re-formatting the file (pretty JSON keys in another order) keeps the freeze hash.
    messy = tmp_path / "messy.jsonl"
    lines = [json.dumps(json.loads(line), indent=None) for line in path.read_text().splitlines()]
    messy.write_text("\n\n".join(reversed(lines)) + "\n")
    assert golden_file_sha256(messy) == digest
    # Any content change changes it.
    changed = [golden("t3-0002", question="Changed?"), t6(), golden("t3-0001")]
    assert golden_sha256(changed) != digest


def record(qid: str = "t3-0001", **overrides: Any) -> ResultRecord:
    data: dict[str, Any] = {
        "exp": "e1",
        "arm": "A3",
        "qid": qid,
        "answer": Answer(answer="₹12,345.50", value=12345.5, citations=["sql:transactions:t1"]),
        "route": ["sql"],
        "evidence_ids": ["sql:transactions:t1"],
        "llm_calls": 2,
        "tokens": {"in": 1200, "out": 80, "cache_read": 5000, "cache_write": 0},
        "notional_usd": 0.012,
        "latency_ms": {"retrieval": 40.0, "llm": 9000.0, "total": 9100.0},
        "error": None,
    }
    data.update(overrides)
    return ResultRecord.model_validate(data)


def test_result_record_contract_and_alias(tmp_path: Path) -> None:
    rec = record()
    dumped = json.loads(rec.model_dump_json())
    assert set(dumped) == {
        "exp",
        "arm",
        "qid",
        "answer",
        "route",
        "evidence_ids",
        "llm_calls",
        "tokens",
        "notional_usd",
        "latency_ms",
        "error",
    }
    assert set(dumped["tokens"]) == {"in", "out", "cache_read", "cache_write"}
    assert set(dumped["answer"]) == {"answer", "value", "citations", "abstained"}
    assert set(dumped["latency_ms"]) == {"retrieval", "llm", "total"}
    assert rec.tokens.in_ == 1200
    assert rec.tokens.total_input == 6200
    assert Tokens(in_=3).model_dump() == {"in": 3, "out": 0, "cache_read": 0, "cache_write": 0}
    assert rec.key == ("e1", "A3", "t3-0001")

    path = tmp_path / "results.jsonl"
    save_jsonl(path, [rec])
    append_jsonl(path, record("t3-0002", answer=None, error="timeout"))
    loaded = load_results(path)
    assert loaded[0] == rec
    assert loaded[1].answer is None
    assert loaded[1].error == "timeout"


def test_result_record_validation() -> None:
    with pytest.raises(ValidationError):
        record(answer=None)  # no answer needs an error
    with pytest.raises(ValidationError):
        record(llm_calls=-1)
    with pytest.raises(ValidationError):
        record(route=["web"])
    with pytest.raises(ValidationError):
        record(cost=1.0)


def test_load_jsonl_names_the_bad_line(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(golden().model_dump_json() + "\n" + '{"qid": "x"}\n')
    with pytest.raises(ValueError, match=r"bad\.jsonl:2"):
        load_golden(path)
