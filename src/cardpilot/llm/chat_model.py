"""LangChain chat model that sends every call through LLMClient (and so the Claude Code CLI)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.ai import InputTokenDetails, UsageMetadata
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, ConfigDict

from cardpilot.llm.claude_cli import DEFAULT_SYSTEM_PROMPT, CLIRequest
from cardpilot.llm.client import LLMClient

_TAGS: dict[type[BaseMessage], str] = {
    HumanMessage: "user",
    AIMessage: "assistant",
    ToolMessage: "tool",
}


def message_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(
        block if isinstance(block, str) else str(block.get("text", "")) for block in content
    )


def render_messages(messages: Sequence[BaseMessage]) -> tuple[str, str]:
    """Flatten LangChain messages into (system prompt, stdin prompt) for one stateless call.

    A single user turn is sent as-is. Longer histories become a tagged transcript, rendered
    deterministically so identical conversations hit the same cache entry.
    """
    system = "\n\n".join(message_text(m) for m in messages if isinstance(m, SystemMessage))
    turns = [m for m in messages if not isinstance(m, SystemMessage)]
    if not turns:
        raise ValueError("at least one non-system message is required")
    if len(turns) == 1 and isinstance(turns[0], HumanMessage):
        prompt = message_text(turns[0])
    else:
        lines = ["<conversation>"]
        for message in turns:
            tag = _TAGS.get(type(message), "user")
            lines += [f"<{tag}>", message_text(message), f"</{tag}>"]
        lines += ["</conversation>", "Reply as the assistant to the final turn."]
        prompt = "\n".join(lines)
    return system or DEFAULT_SYSTEM_PROMPT, prompt


class ChatClaudeCLI(BaseChatModel):
    """A chat model backed by the Claude Code CLI.

    Each call is stateless. Caching, the usage ledger and quota handling live in LLMClient.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: LLMClient
    model: str
    effort: str | None = None
    role: str | None = None

    @classmethod
    def for_role(cls, client: LLMClient, role: str) -> ChatClaudeCLI:
        """A chat model with the model and effort configured for ``role``."""
        spec = client.settings.role(role)
        return cls(client=client, model=spec.model, effort=spec.effort, role=role)

    @property
    def _llm_type(self) -> str:
        return "claude-code-cli"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": self.model, "effort": self.effort}

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if stop:
            raise ValueError("stop sequences are not supported by the Claude Code CLI")
        system, prompt = render_messages(messages)
        request = CLIRequest(
            prompt=prompt,
            model=self.model,
            system=system,
            effort=self.effort,
            json_schema=kwargs.get("json_schema"),
        )
        result = self.client.complete(request, role=self.role)
        response, usage = result.response, result.response.usage
        message = AIMessage(
            content=response.text,
            usage_metadata=UsageMetadata(
                input_tokens=usage.total_input,
                output_tokens=usage.output,
                total_tokens=usage.total,
                input_token_details=InputTokenDetails(
                    cache_read=usage.cache_read, cache_creation=usage.cache_creation
                ),
            ),
            response_metadata={
                "model_name": response.model,
                "cache_hit": result.cache_hit,
                "notional_cost_usd": response.notional_cost_usd,
                "cli_duration_ms": response.duration_ms,
            },
            additional_kwargs={"structured": response.structured},
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def with_structured_output(
        self,
        schema: dict[str, Any] | type,
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, Any]:
        """Constrain the reply with the CLI's ``--json-schema``.

        A Pydantic class returns a validated instance; a JSON-schema dict returns a plain dict.
        """
        model_cls: type[BaseModel] | None = None
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            model_cls = schema
            json_schema: dict[str, Any] = schema.model_json_schema()
        elif isinstance(schema, dict):
            json_schema = schema
        else:
            raise TypeError("schema must be a Pydantic model class or a JSON-schema dict")

        def invoke(model_input: LanguageModelInput) -> Any:
            messages = self._convert_input(model_input).to_messages()
            raw = self._generate(messages, json_schema=json_schema).generations[0].message
            data = raw.additional_kwargs.get("structured")
            parsed = model_cls.model_validate(data) if model_cls is not None else data
            if include_raw:
                return {"raw": raw, "parsed": parsed, "parsing_error": None}
            return parsed

        return RunnableLambda(invoke)
