"""The contract every experiment arm (A1–A9) implements, and the runner consumes.

An arm takes one question (for one user) and returns a :class:`PipelineResult`: the structured
answer plus everything the evaluation needs to cost and score it. The runner turns a result into
an :class:`~cardpilot.evaluation.schema.ResultRecord` by adding the experiment name, the arm and the
question id; arms never know which experiment they are part of.

Rules every arm follows (so arms stay comparable and share cached sub-calls):

* PII is redacted from the question before any LLM call (``cardpilot.guardrails.pii``).
* Retrieved text and tool output reach the model only inside ``cardpilot.guardrails.wrap`` blocks.
* Every LLM call goes through ``cardpilot.llm`` with the role configured for that step, and
  identical sub-steps use identical prompts (``cardpilot.agent.prompts``), so arms share cache
  entries.
* ``answer.citations`` contains only evidence ids the arm actually retrieved; anything else the
  model returns is dropped or mapped back to a retrieved id.
* An arm never raises for a question it cannot answer: it abstains. It raises only on
  infrastructure failures (and lets ``QuotaPausedError`` propagate so a run can pause cleanly).
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from cardpilot.agent.state import Answer, Store
from cardpilot.evaluation.schema import Latency, ResultRecord, Tokens


class PipelineResult(BaseModel):
    """One arm's answer to one question, with its cost, latency and trace."""

    answer: Answer
    route: list[Store] | None = None  # stores the arm chose to query; None for fixed arms
    evidence_ids: list[str] = Field(default_factory=list)  # retrieved ids, in rank order
    llm_calls: int = Field(default=0, ge=0)
    tokens: Tokens = Field(default_factory=Tokens)
    notional_usd: float = Field(default=0.0, ge=0)
    latency_ms: Latency = Field(default_factory=Latency)
    trace: list[dict[str, Any]] = Field(default_factory=list)  # per-step events (UI, debugging)

    def to_record(self, *, exp: str, arm: str, qid: str) -> ResultRecord:
        return ResultRecord(
            exp=exp,
            arm=arm,
            qid=qid,
            answer=self.answer,
            route=self.route,
            evidence_ids=list(self.evidence_ids),
            llm_calls=self.llm_calls,
            tokens=self.tokens,
            notional_usd=self.notional_usd,
            latency_ms=self.latency_ms,
            error=None,
        )


@runtime_checkable
class Pipeline(Protocol):
    """An experiment arm. ``arm`` is its id ("A1" … "A9")."""

    arm: str

    def run(self, question: str, *, user_id: str | None = None) -> PipelineResult:
        """Answer one question. ``user_id`` scopes SQL to one cardholder (None: no user data)."""
        ...
