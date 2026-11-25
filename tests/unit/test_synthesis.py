"""The shared answer-synthesis step (agent/synthesis.py), with a FakeRunner-backed LLMClient."""

from __future__ import annotations

import json
from datetime import date
from typing import Any

import pytest

from cardpilot.agent.prompts import load_prompt
from cardpilot.agent.state import answer_json_schema
from cardpilot.agent.synthesis import (
    INVALID_OUTPUT_ANSWER,
    NO_EVIDENCE_ANSWER,
    Synthesizer,
    coerce_value,
    postprocess,
)
from cardpilot.config import LLMSettings, ModelRole
from cardpilot.guardrails.wrap import DATA_PREAMBLE, DataBlock
from cardpilot.llm.cache import cache_key
from cardpilot.llm.client import LLMClient
from helpers import FakeRunner, cli_payload, make_client

OPUS = "claude-opus-5-5"
AS_OF = date(2026, 11, 21)
BLOCKS = [
    DataBlock("chunk:rbi-cc-dc-directions-2025:structural:0042", "Late fee only after 3 days."),
    DataBlock("chunk:hdfc-mitc:structural:0007", "Late fee slab: Rs 500 above Rs 5,000."),
]


@pytest.fixture
def settings(llm_settings: LLMSettings) -> LLMSettings:
    roles = {
        **llm_settings.roles,
        "synthesis": ModelRole(model=OPUS, effort="medium"),
        "query_gen": ModelRole(model=OPUS, effort="medium"),
    }
    return llm_settings.model_copy(update={"roles": roles})


def structured(answer: dict[str, Any], **usage: Any) -> tuple[int, dict[str, Any]]:
    """A canned structured-output CLI reply from Opus."""
    payload = cli_payload(
        model=OPUS, result=json.dumps(answer), structured_output=answer, num_turns=2
    )
    payload.update(usage)
    return 0, payload


def ok_answer(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "answer": "A late fee applies only once you are more than 3 days past due.",
        "value": None,
        "citations": ["chunk:rbi-cc-dc-directions-2025:structural:0042"],
        "abstained": False,
    }
    return {**base, **overrides}


def synthesizer(client: LLMClient) -> Synthesizer:
    return Synthesizer(client, as_of=AS_OF)


def sent(runner: FakeRunner, index: int = 0) -> tuple[str, str]:
    """(system prompt argv, stdin prompt) of a recorded CLI call."""
    call = runner.calls[index]
    command: list[str] = call["command"]
    return command[command.index("--system-prompt") + 1], call["input"]


def test_no_evidence_abstains_without_an_llm_call(settings: LLMSettings) -> None:
    runner = FakeRunner()
    result = synthesizer(make_client(settings, runner)).synthesize("When is a late fee due?", [])
    assert runner.calls == []
    assert result.answer.abstained
    assert result.answer.answer == NO_EVIDENCE_ANSWER
    assert result.answer.value is None
    assert result.llm_calls == 0
    assert result.notional_usd == 0
    assert result.trace[0]["skipped"] == "no evidence"


def test_static_instructions_are_the_system_prompt_and_the_user_prompt_is_per_question(
    settings: LLMSettings,
) -> None:
    runner = FakeRunner([structured(ok_answer())])
    question = "When can my bank charge a late fee?"
    synthesizer(make_client(settings, runner)).synthesize(question, BLOCKS)

    system, prompt = sent(runner)
    assert system == load_prompt("synthesis_system", 2).render()
    assert question not in system
    assert "2026-11-21" not in system
    assert prompt.startswith("Today's date: 2026-11-21\n\n" + DATA_PREAMBLE)
    assert prompt.endswith(f"Question: {question}")
    assert '<data source="chunk:rbi-cc-dc-directions-2025:structural:0042">' in prompt
    command = runner.calls[0]["command"]
    assert command[command.index("--model") + 1] == OPUS
    assert command[command.index("--effort") + 1] == "medium"
    schema = json.loads(command[command.index("--json-schema") + 1])
    assert schema == answer_json_schema()


def test_the_request_is_a_pure_function_of_question_evidence_and_date(
    settings: LLMSettings,
) -> None:
    client = make_client(settings, FakeRunner())
    one, two = synthesizer(client), synthesizer(client)
    question = "When can my bank charge a late fee?"
    a = one.build_request(question, BLOCKS)
    b = two.build_request(question, list(BLOCKS))
    assert a == b
    assert cache_key(a, "9.9.9") == cache_key(b, "9.9.9")
    other = one.build_request("What is the forex markup?", BLOCKS)
    assert cache_key(other, "9.9.9") != cache_key(a, "9.9.9")
    assert other.system == a.system  # the shared, cacheable prefix
    later = Synthesizer(client, as_of=date(2026, 12, 1)).build_request(question, BLOCKS)
    assert later.system == a.system
    assert later.prompt != a.prompt


def test_citations_are_resolved_against_the_evidence_and_traced(settings: LLMSettings) -> None:
    reply = ok_answer(
        citations=["rbi-cc-dc-directions-2025:structural:0042", "chunk:invented:structural:0001"]
    )
    runner = FakeRunner([structured(reply)])
    result = synthesizer(make_client(settings, runner)).synthesize("Late fee?", BLOCKS)
    assert result.answer.citations == ["chunk:rbi-cc-dc-directions-2025:structural:0042"]
    assert result.citation_fix.mapped == {
        "rbi-cc-dc-directions-2025:structural:0042": (
            "chunk:rbi-cc-dc-directions-2025:structural:0042"
        )
    }
    citations_event = next(e for e in result.trace if e["step"] == "citations")
    assert citations_event["dropped"] == [
        {"citation": "chunk:invented:structural:0001", "reason": "unknown"}
    ]
    assert result.raw == reply  # the model's own output is kept for debugging


def test_allowed_ids_extend_the_citable_set(settings: LLMSettings) -> None:
    blocks = [DataBlock("sql:query:0123456789ab", "SQL ... | merchant_id: m0007")]
    reply = ok_answer(citations=["sql:query:0123456789ab", "m0007", "m9999"])
    runner = FakeRunner([structured(reply)])
    result = synthesizer(make_client(settings, runner)).synthesize(
        "Top merchant?", blocks, allowed_ids=["sql:merchants:m0007"]
    )
    assert result.answer.citations == ["sql:query:0123456789ab", "sql:merchants:m0007"]


def test_usage_and_cost_are_reported_and_cache_hits_still_count(settings: LLMSettings) -> None:
    runner = FakeRunner([structured(ok_answer())])
    synth = synthesizer(make_client(settings, runner))
    first = synth.synthesize("Late fee?", BLOCKS)
    second = synth.synthesize("Late fee?", BLOCKS)
    assert len(runner.calls) == 1  # the second answer came from the cache
    assert not first.cache_hit
    assert second.cache_hit
    for result in (first, second):
        assert result.llm_calls == 1
        assert result.tokens.model_dump(by_alias=True) == {
            "in": 12,
            "out": 3,
            "cache_read": 6000,
            "cache_write": 0,
        }
        assert result.notional_usd == pytest.approx(0.0012)
    assert first.answer == second.answer


def test_pii_in_the_question_never_reaches_the_model(settings: LLMSettings) -> None:
    runner = FakeRunner([structured(ok_answer())])
    question = "My PAN is ABCPE1234F and card 4111 1111 1111 1111: when is a late fee due?"
    synthesizer(make_client(settings, runner)).synthesize(question, BLOCKS)
    _, prompt = sent(runner)
    assert "ABCPE1234F" not in prompt
    assert "4111" not in prompt
    assert "[PAN]" in prompt
    assert "[CARD_NUMBER]" in prompt


def test_an_abstained_answer_has_no_value(settings: LLMSettings) -> None:
    reply = ok_answer(abstained=True, value=500, citations=[])
    runner = FakeRunner([structured(reply)])
    result = synthesizer(make_client(settings, runner)).synthesize("Zephyr card fee?", BLOCKS)
    assert result.answer.abstained
    assert result.answer.value is None
    assert "abstained answer had a value; set to null" in result.trace[0]["notes"]


def test_malformed_structured_output_abstains_instead_of_raising(settings: LLMSettings) -> None:
    runner = FakeRunner([structured({"answer": "500", "value": {"bad": 1}})])
    result = synthesizer(make_client(settings, runner)).synthesize("Late fee?", BLOCKS)
    assert result.answer.abstained
    assert result.answer.answer == INVALID_OUTPUT_ANSWER
    assert result.llm_calls == 1  # it still cost a call


def test_postprocess_keeps_typed_values() -> None:
    for value in (500, 3.5, True, ["a", "b"], "2026-08-14", None):
        answer, _, notes = postprocess(ok_answer(value=value), [BLOCKS[0].source])
        assert answer.value == value
        assert type(answer.value) is type(value)
        assert notes == []


def test_an_uncited_answer_is_noted() -> None:
    answer, fix, notes = postprocess(ok_answer(citations=["nope"]), ["chunk:a:structural:0001"])
    assert answer.citations == []
    assert not answer.abstained
    assert fix.dropped == [("nope", "unknown")]
    assert notes == ["answer has no valid citation"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("500", 500),
        ("3.5", 3.5),
        ("-12", -12),
        ("0", 0),
        ("false", False),
        ("True", True),
        ("2026-08-14", None),  # dates stay strings
        ("dining", None),
        ("₹500", None),  # units or separators: not a plain number
        ("1,250", None),
        ("007", None),
        ("", None),
    ],
)
def test_coerce_value(text: str, expected: object) -> None:
    coerced = coerce_value(text)
    assert coerced == expected
    assert type(coerced) is type(expected)


def test_numbers_and_booleans_returned_as_strings_are_coerced() -> None:
    # The 2026-11-22 live smoke: "36132.84", "13039", "false" despite the prompt rule.
    for raw, expected in (("36132.84", 36132.84), ("13039", 13039), ("false", False)):
        answer, _, notes = postprocess(ok_answer(value=raw), [BLOCKS[0].source])
        assert answer.value == expected
        assert type(answer.value) is type(expected)
        assert notes == [f"value {raw!r} coerced to {type(expected).__name__}"]
    answer, _, notes = postprocess(ok_answer(value="2026-08-14"), [BLOCKS[0].source])
    assert answer.value == "2026-08-14"
    assert notes == []
