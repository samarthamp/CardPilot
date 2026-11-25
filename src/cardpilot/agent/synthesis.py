"""The answer-synthesis step every arm (A1–A9) ends with.

Inputs: the PII-redacted question, the evidence as :class:`~cardpilot.guardrails.wrap.DataBlock`\\ s
(``source`` = evidence id) and the as-of date. Output: a structured :class:`Answer` (structured
output with :func:`~cardpilot.agent.state.answer_json_schema`), its citations resolved against the
retrieved ids (:mod:`cardpilot.agent.citations`), plus usage and timing.

Prompt layout: the static instructions are the **system** prompt
(``synthesis_system.vN``), identical for every question, so Claude's prompt cache reuses them;
the **user** prompt (``synthesis.vN``) holds only the date, the wrapped evidence and the
question. The request is a pure function of (question, blocks, as-of date, role settings,
prompt version): nothing arm-specific goes in, so the same evidence produces the same cache key
whichever arm retrieved it.

With no evidence at all the step abstains deterministically, without an LLM call. The model is
also told to abstain when the evidence is insufficient.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Final

from pydantic import ValidationError

from cardpilot.agent.citations import CitationFix, resolve_citations
from cardpilot.agent.prompts import Prompt, load_prompt
from cardpilot.agent.state import Answer, answer_json_schema
from cardpilot.evaluation.schema import Tokens
from cardpilot.guardrails.pii import redact
from cardpilot.guardrails.wrap import DataBlock, wrap_evidence
from cardpilot.llm.claude_cli import CLIRequest, TokenUsage
from cardpilot.llm.client import LLMClient

ROLE: Final = "synthesis"
DEFAULT_PROMPT_VERSION: Final = 2

NO_EVIDENCE_ANSWER: Final = (
    "I could not find any evidence to answer this question, so I can't answer it reliably."
)
INVALID_OUTPUT_ANSWER: Final = "I could not produce a well-formed answer from the evidence."

# A value the model returned as a string but that is plainly a number or a boolean. Live runs
# (2026-11-22) returned "500", "3.5", "false" despite the prompt rule, apparently because the
# schema's anyOf admits strings. Dates, names and anything with units or separators stay strings.
_NUMERIC_STRING: Final = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?")
_BOOL_STRINGS: Final = {"true": True, "false": False}


def tokens_from_usage(usage: TokenUsage) -> Tokens:
    """Contract token counts (``in``/``out``/``cache_read``/``cache_write``) from CLI usage."""
    return Tokens.model_validate(
        {
            "in": usage.input,
            "out": usage.output,
            "cache_read": usage.cache_read,
            "cache_write": usage.cache_creation,
        }
    )


def add_tokens(*parts: Tokens) -> Tokens:
    return Tokens.model_validate(
        {
            "in": sum(p.in_ for p in parts),
            "out": sum(p.out for p in parts),
            "cache_read": sum(p.cache_read for p in parts),
            "cache_write": sum(p.cache_write for p in parts),
        }
    )


@dataclass(frozen=True)
class SynthesisResult:
    """One synthesis step: the final answer and what it cost."""

    answer: Answer
    citation_fix: CitationFix
    llm_calls: int = 0
    tokens: Tokens = field(default_factory=Tokens)
    notional_usd: float = 0.0
    llm_ms: float = 0.0
    cache_hit: bool = False
    key: str | None = None
    raw: Any = None  # the model's structured output, before post-processing
    trace: list[dict[str, Any]] = field(default_factory=list)


class Synthesizer:
    """Builds the shared synthesis request and turns the model's reply into an :class:`Answer`."""

    def __init__(
        self,
        client: LLMClient,
        *,
        as_of: date,
        prompt_version: int = DEFAULT_PROMPT_VERSION,
        role: str = ROLE,
    ) -> None:
        self.client = client
        self.as_of = as_of
        self.role = role
        self.system_prompt: Prompt = load_prompt("synthesis_system", prompt_version)
        self.user_prompt: Prompt = load_prompt("synthesis", prompt_version)
        self._system_text = self.system_prompt.render()
        self._schema = answer_json_schema()

    @property
    def prompt_id(self) -> str:
        return f"{self.system_prompt.id}+{self.user_prompt.id}"

    def render_user_prompt(self, question: str, blocks: Sequence[DataBlock]) -> str:
        """The per-question user prompt. The question is redacted again (idempotent) as a guard."""
        return self.user_prompt.render(
            as_of=self.as_of.isoformat(),
            evidence=wrap_evidence(blocks),
            question=redact(question.strip()).text,
        )

    def build_request(self, question: str, blocks: Sequence[DataBlock]) -> CLIRequest:
        return self.client.request_for(
            self.role,
            self.render_user_prompt(question, blocks),
            system=self._system_text,
            json_schema=self._schema,
        )

    def synthesize(
        self,
        question: str,
        blocks: Sequence[DataBlock],
        *,
        allowed_ids: Iterable[str] = (),
    ) -> SynthesisResult:
        """Answer from ``blocks``; citations may name any block source or any of ``allowed_ids``.

        Raises only on infrastructure failures (CLI errors, ``QuotaPausedError``).
        """
        if not blocks:
            answer = Answer.abstain(NO_EVIDENCE_ANSWER)
            return SynthesisResult(
                answer=answer,
                citation_fix=CitationFix(citations=[]),
                trace=[{"step": "synthesis", "skipped": "no evidence", "abstained": True}],
            )

        request = self.build_request(question, blocks)
        started = time.perf_counter()
        result = self.client.complete(request, role=self.role)
        llm_ms = (time.perf_counter() - started) * 1000.0
        response = result.response
        # Counted on cache hits too, so per-question costs do not depend on cache state.
        tokens = tokens_from_usage(response.usage)
        retrieved = list(dict.fromkeys([*(b.source for b in blocks), *allowed_ids]))

        answer, fix, notes = postprocess(response.structured, retrieved)
        event: dict[str, Any] = {
            "step": "synthesis",
            "prompt": self.prompt_id,
            "model": response.model,
            "cache_hit": result.cache_hit,
            "key": result.key[:16],
            "blocks": len(blocks),
            "tokens": tokens.model_dump(by_alias=True),
            "notional_usd": response.notional_cost_usd,
            "ms": round(llm_ms, 1),
            "abstained": answer.abstained,
        }
        if notes:
            event["notes"] = notes
        return SynthesisResult(
            answer=answer,
            citation_fix=fix,
            llm_calls=1,
            tokens=tokens,
            notional_usd=response.notional_cost_usd,
            llm_ms=llm_ms,
            cache_hit=result.cache_hit,
            key=result.key,
            raw=response.structured,
            trace=[event, fix.trace_event()],
        )


def coerce_value(text: str) -> bool | int | float | None:
    """A JSON number or boolean written as a string ("500", "3.5", "false"); else None."""
    stripped = text.strip()
    if stripped.lower() in _BOOL_STRINGS:
        return _BOOL_STRINGS[stripped.lower()]
    if _NUMERIC_STRING.fullmatch(stripped):
        return float(stripped) if "." in stripped else int(stripped)
    return None


def postprocess(raw: Any, retrieved: Sequence[str]) -> tuple[Answer, CitationFix, list[str]]:
    """Validate the model's JSON, resolve its citations, and keep abstentions consistent.

    A reply that does not fit :class:`Answer` becomes an abstention (the arm never raises for an
    answerable-or-not question). An abstained answer always has ``value = None``.
    """
    notes: list[str] = []
    try:
        answer = Answer.model_validate(raw)
    except ValidationError as exc:
        notes.append(f"invalid structured output: {exc.error_count()} error(s)")
        return Answer.abstain(INVALID_OUTPUT_ANSWER), CitationFix(citations=[]), notes
    fix = resolve_citations(answer.citations, retrieved)
    update: dict[str, Any] = {"citations": fix.citations}
    if answer.abstained and answer.value is not None:
        notes.append("abstained answer had a value; set to null")
        update["value"] = None
    elif isinstance(answer.value, str) and (coerced := coerce_value(answer.value)) is not None:
        notes.append(f"value {answer.value!r} coerced to {type(coerced).__name__}")
        update["value"] = coerced
    if not answer.abstained and not fix.citations:
        notes.append("answer has no valid citation")
    return answer.model_copy(update=update), fix, notes


__all__ = [
    "DEFAULT_PROMPT_VERSION",
    "INVALID_OUTPUT_ANSWER",
    "NO_EVIDENCE_ANSWER",
    "ROLE",
    "SynthesisResult",
    "Synthesizer",
    "add_tokens",
    "coerce_value",
    "postprocess",
    "tokens_from_usage",
]
