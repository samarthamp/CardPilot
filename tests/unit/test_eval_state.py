"""Agent contracts: evidence ids and the structured final answer."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from cardpilot.agent.state import (
    Answer,
    EvidenceId,
    InvalidEvidenceIdError,
    answer_json_schema,
    chunk_evidence_id,
    format_evidence_id,
    is_evidence_id,
    kg_evidence_id,
    parse_evidence_id,
    split_evidence_ids,
    sql_evidence_id,
    store_of,
    stores_of,
)

CHUNK = "chunk:rbi-cc-dc-directions-2025:structural:0042"
CLAUSE = "kg:Clause:rbi-cc-dc-directions-2025#23(5)"
TXN = "sql:transactions:t0001234"


@pytest.mark.parametrize(
    ("text", "store", "namespace", "key"),
    [
        (CHUNK, "vector", None, "rbi-cc-dc-directions-2025:structural:0042"),
        ("chunk:hdfc-mitc:fixed:0007", "vector", None, "hdfc-mitc:fixed:0007"),
        (CLAUSE, "graph", "Clause", "rbi-cc-dc-directions-2025#23(5)"),
        ("kg:Card:hdfc-millennia", "graph", "Card", "hdfc-millennia"),
        (TXN, "sql", "transactions", "t0001234"),
        ("sql:query:0123456789ab", "sql", "query", "0123456789ab"),
        ("sql:statement_lines:l:with:colons", "sql", "statement_lines", "l:with:colons"),
    ],
)
def test_parse_and_round_trip(text: str, store: str, namespace: str | None, key: str) -> None:
    parsed = parse_evidence_id(text)
    assert (parsed.store, parsed.namespace, parsed.key) == (store, namespace, key)
    assert str(parsed) == text
    assert parsed == EvidenceId.parse(parsed.format())
    assert store_of(text) == store


@pytest.mark.parametrize(
    "text",
    [
        "",
        "chunk",
        "doc:abc",  # unknown prefix
        "chunk:rbi-2025:semantic:0001",  # unknown chunker
        "chunk:rbi-2025:structural:12",  # ordinal too short
        "chunk:RBI:structural:0001",  # source ids are lower-case
        "kg:clause:x",  # labels start upper-case
        "kg:Clause",  # no key
        "kg:Clause:",  # empty key
        "kg:Clause: padded",  # surrounding whitespace
        "sql:Transactions:t1",  # tables are lower-case
        "sql:transactions",
        "sql:transactions:t1\nDROP",  # control characters
    ],
)
def test_malformed_ids_rejected(text: str) -> None:
    assert not is_evidence_id(text)
    with pytest.raises(InvalidEvidenceIdError):
        parse_evidence_id(text)


def test_builders_and_helpers() -> None:
    assert chunk_evidence_id("rbi-cc-dc-directions-2025:structural:0042") == CHUNK
    assert kg_evidence_id("Clause", "rbi-cc-dc-directions-2025#23(5)") == CLAUSE
    assert sql_evidence_id("transactions", "t0001234") == TXN
    assert format_evidence_id("graph", "hdfc-millennia", "Card") == "kg:Card:hdfc-millennia"
    with pytest.raises(InvalidEvidenceIdError):
        format_evidence_id("vector", "x", "Card")  # chunks have no namespace
    with pytest.raises(InvalidEvidenceIdError):
        format_evidence_id("sql", "t1")  # SQL ids need a table
    assert parse_evidence_id(CHUNK).source_id == "rbi-cc-dc-directions-2025"
    assert parse_evidence_id(CLAUSE).source_id is None
    valid, invalid = split_evidence_ids([TXN, "bogus", CHUNK])
    assert [str(v) for v in valid] == [TXN, CHUNK]
    assert invalid == ["bogus"]
    assert stores_of([TXN, CLAUSE, "bogus"]) == {"sql", "graph"}


def test_answer_value_types_survive_json() -> None:
    for value in (True, 3, 3.5, ["HDFC Millennia", "SBI Cashback"], "2027-04-01", None):
        answer = Answer(answer="a", value=value, citations=[TXN])
        again = Answer.model_validate_json(answer.model_dump_json())
        assert again.value == value
        assert type(again.value) is type(value)
    with pytest.raises(ValidationError):
        Answer.model_validate(
            {"answer": "a", "value": None, "citations": [], "abstained": False, "x": 1}
        )


def test_answer_abstain_and_citations() -> None:
    answer = Answer.abstain("No such card.", citations=["bogus", CLAUSE])
    assert answer.abstained
    assert answer.value is None
    valid, invalid = answer.parsed_citations()
    assert [str(v) for v in valid] == [CLAUSE]
    assert invalid == ["bogus"]


def test_answer_json_schema_matches_model() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    schema = answer_json_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    assert set(schema["properties"]) == set(Answer.model_fields)
    assert set(schema["required"]) == set(Answer.model_fields)
    assert schema["additionalProperties"] is False
    assert "$defs" not in json.dumps(schema)
    validator = jsonschema.Draft202012Validator(schema)
    samples = [
        Answer(answer="₹1,234.50", value=1234.5, citations=[TXN]),
        Answer(answer="Two cards", value=["a", "b"], citations=[CLAUSE]),
        Answer(answer="Yes", value=True),
        Answer(answer="On 1 April 2027", value="2027-04-01", citations=[CHUNK]),
        Answer.abstain("Out of scope."),
    ]
    for sample in samples:
        payload = json.loads(sample.model_dump_json())
        validator.validate(payload)  # what the model emits validates ...
        assert Answer.model_validate(payload) == sample  # ... and parses back to the same answer
    for bad in (
        {"answer": "a", "value": None, "citations": []},  # missing abstained
        {"answer": "a", "value": {"x": 1}, "citations": [], "abstained": False},
        {"answer": "a", "value": [1, 2], "citations": [], "abstained": False},
        {"answer": "a", "value": None, "citations": [], "abstained": False, "extra": 1},
    ):
        assert not validator.is_valid(bad)
    assert json.dumps(schema, sort_keys=True) == json.dumps(answer_json_schema(), sort_keys=True)
