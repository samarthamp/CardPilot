from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from cardpilot.config import LLMSettings
from cardpilot.llm.chat_model import ChatClaudeCLI, render_messages
from cardpilot.llm.claude_cli import DEFAULT_SYSTEM_PROMPT
from helpers import FakeRunner, cli_payload, make_client


class Answer(BaseModel):
    answer: str
    abstained: bool


def test_single_user_turn_is_sent_as_is() -> None:
    system, prompt = render_messages([SystemMessage("be brief"), HumanMessage("hi")])
    assert (system, prompt) == ("be brief", "hi")


def test_default_system_prompt_when_none_is_given() -> None:
    system, _ = render_messages([HumanMessage("hi")])
    assert system == DEFAULT_SYSTEM_PROMPT


def test_multi_turn_history_becomes_a_transcript() -> None:
    _, prompt = render_messages([HumanMessage("a"), AIMessage("b"), HumanMessage("c")])
    assert prompt.startswith("<conversation>")
    assert "<assistant>\nb\n</assistant>" in prompt
    assert prompt.endswith("Reply as the assistant to the final turn.")


def test_invoke_returns_text_and_usage(llm_settings: LLMSettings) -> None:
    runner = FakeRunner([(0, cli_payload(result="hello"))])
    model = ChatClaudeCLI.for_role(make_client(llm_settings, runner), "router")

    message = model.invoke("question?")

    assert message.content == "hello"
    assert message.usage_metadata is not None
    assert message.usage_metadata["output_tokens"] == 3
    assert message.usage_metadata["input_tokens"] == 12 + 6000
    assert message.response_metadata["cache_hit"] is False


def test_structured_output_validates_into_the_pydantic_model(llm_settings: LLMSettings) -> None:
    payload = cli_payload(result="", structured_output={"answer": "42", "abstained": False})
    runner = FakeRunner([(0, payload)])
    model = ChatClaudeCLI.for_role(make_client(llm_settings, runner), "router")

    parsed = model.with_structured_output(Answer).invoke("what is the answer?")

    assert parsed == Answer(answer="42", abstained=False)
    assert "--json-schema" in runner.calls[0]["command"]
