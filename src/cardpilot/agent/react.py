"""The autonomous ReAct agent, arm A9.

::

    START -> guardrails -> decide --(tool action)--> act --+
                             ^                             |
                             +-----------------------------+
                             |
                             +--(finish)--> synthesize -> END

The Claude CLI exposes no native tool-use API to us, so the agent loop is written here as a
LangGraph graph ("Tool calling without a native tool API"):

* **guardrails**: the question reaches the graph already PII-redacted (:meth:`ReActPipeline.run`
  redacts before invoking); the node redacts again (idempotent) and records the counts.
* **decide**: one ``agent``-role call with structured output ``{thought, action, args}``
  (``--json-schema``). ``action`` is one of ``vector_search {query}``, ``graph_query
  {question}``, ``sql_query {question}`` (offered only when a cardholder is selected) and
  ``finish {}``. The static instructions, tool descriptions and corpus inventory are the
  **system** prompt (``react_system.vN``, cached by Claude across steps and questions); the
  **user** prompt (``react_decide.vN``) holds the date, the step counter, the actions offered at
  this step, the redacted question and the observations so far, each tool result wrapped as
  data (:func:`cardpilot.guardrails.wrap.wrap_data`) and truncated to a budget
  (:class:`ObservationBudget`). A reply naming an action that is not offered, or lacking its
  argument, gets ONE corrective retry (``react_retry.vN`` appended); a second bad reply
  finishes. The ``max_steps``-th decide step (default 6) is a forced ``finish`` without an LLM
  call, so the agent makes at most ``max_steps - 1`` tool calls.
* **act**: runs the chosen tool through the same :class:`~cardpilot.agent.evidence.StoreRetrievers`
  the other arms use (vector: the A1 configuration; graph: the graph retriever; SQL: text-to-SQL
  for the cardholder) and records the :class:`~cardpilot.agent.evidence.StoreOutcome`. A call
  identical to an earlier one (same tool, same input) is not run again; the observation says
  so.
* **synthesize**: the shared :class:`~cardpilot.agent.synthesis.Synthesizer`, unchanged, over ALL
  evidence gathered, merged with :func:`~cardpilot.agent.evidence.merge_evidence` (fixed order:
  vector, graph, sql; then call order). A9 therefore differs from the other arms only in how it
  gathers evidence (tool choice, inputs, number of steps), not in how the answer is written, and
  identical evidence gives the identical synthesis request. When the agent finished without
  calling any tool (its out-of-scope behaviour) it abstains without a synthesis call; when its
  tools returned no blocks at all, the synthesizer abstains without a call.

Result: ``route`` lists the stores the agent actually queried (canonical order);
``evidence_ids`` every retrieved id in the order of retrieval; calls, tokens and notional cost
are summed over decide steps (corrective retries included), retriever sub-calls and synthesis;
latency is split into retrieval (database and model time of the tools) and LLM time (decide
steps, retriever sub-calls, synthesis), all sequential. ``trace`` has one ``agent_decide`` event
per step (thought, action, args, timings, usage) and one tool event per call (the retriever's
event plus the step number, action, status, evidence ids and timings).

``StoreOutcome.attempt`` holds the tool call's index (0, 1, ...) here, so ``merge_evidence``
orders repeated calls to one store chronologically.

The compiled graph holds no per-question state, so one :class:`ReActPipeline` serves every
worker thread of the experiment runner (the retrievers serialise local-model use themselves).
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Annotated, Any, Final, Literal, TypedDict, cast, get_args

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from cardpilot.agent.evidence import StoreOutcome, StoreRetrievers, merge_evidence, store_usage
from cardpilot.agent.pipeline import PipelineResult
from cardpilot.agent.prompts import Prompt, load_prompt
from cardpilot.agent.state import STORES, Answer, Store
from cardpilot.agent.synthesis import NO_EVIDENCE_ANSWER, Synthesizer, add_tokens, tokens_from_usage
from cardpilot.agent.workflow import OUT_OF_SCOPE_ANSWER, SynthesisInfo, collect
from cardpilot.evaluation.schema import Latency, Tokens
from cardpilot.guardrails.pii import redact
from cardpilot.guardrails.wrap import DATA_PREAMBLE, wrap_data
from cardpilot.llm.client import LLMClient

ROLE: Final = "agent"
DEFAULT_PROMPT_VERSION: Final = 1
DEFAULT_MAX_STEPS: Final = 6
MAX_INPUT_CHARS: Final = 500  # a tool input longer than this is cut

Action = Literal["vector_search", "graph_query", "sql_query", "finish"]
ACTIONS: Final[tuple[Action, ...]] = get_args(Action)
TOOL_STORE: Final[dict[str, Store]] = {
    "vector_search": "vector",
    "graph_query": "graph",
    "sql_query": "sql",
}
ARG_KEY: Final[dict[str, str]] = {
    "vector_search": "query",
    "graph_query": "question",
    "sql_query": "question",
}
TOOL_LINES: Final[dict[str, str]] = {
    "vector_search": '- vector_search {"query": ...}: passages of RBI and bank documents',
    "graph_query": '- graph_query {"question": ...}: knowledge graph of cards and regulations',
    "sql_query": '- sql_query {"question": ...}: the selected cardholder\'s own account data',
    "finish": "- finish {}: stop; the answer is written from the evidence gathered",
}

NODES: Final = ("guardrails", "decide", "act", "synthesize")


# ---------------------------------------------------------------------------------------------
# Decide: schema, parsing
# ---------------------------------------------------------------------------------------------


def decide_json_schema(actions: Sequence[str]) -> dict[str, Any]:
    """``--json-schema`` for one decide step; ``action`` is limited to the actions offered."""
    return {
        "type": "object",
        "properties": {
            "thought": {"type": "string", "description": "One or two short sentences."},
            "action": {"type": "string", "enum": list(actions)},
            "args": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "vector_search only."},
                    "question": {
                        "type": "string",
                        "description": "graph_query and sql_query only.",
                    },
                },
                "additionalProperties": False,
                "description": "The action's argument; {} for finish.",
            },
        },
        "required": ["thought", "action", "args"],
        "additionalProperties": False,
    }


@dataclass(frozen=True)
class ParsedDecision:
    """A decide reply after validation: ``error`` is set when it cannot be used."""

    thought: str
    action: Action | None
    text: str
    error: str | None = None
    notes: tuple[str, ...] = ()


def parse_decision(raw: Any, allowed: Sequence[str]) -> ParsedDecision:
    """Validate the model's ``{thought, action, args}`` against the actions offered.

    The argument key is ``query`` for vector_search and ``question`` otherwise; the other key is
    accepted too (noted), since only the text matters. The text is redacted again (idempotent)
    and cut to :data:`MAX_INPUT_CHARS`.
    """
    if not isinstance(raw, dict):
        return ParsedDecision("", None, "", error="the reply is not a JSON object")
    thought = str(raw.get("thought") or "").strip()
    action = raw.get("action")
    if not isinstance(action, str) or action not in allowed:
        offered = ", ".join(allowed)
        return ParsedDecision(
            thought, None, "", error=f"action {action!r} is not offered; choose one of {offered}"
        )
    act = cast(Action, action)
    if act == "finish":
        return ParsedDecision(thought, act, "")
    args = raw.get("args")
    args = args if isinstance(args, dict) else {}
    key = ARG_KEY[act]
    other = "question" if key == "query" else "query"
    notes: list[str] = []
    text = args.get(key)
    if not (isinstance(text, str) and text.strip()):
        alt = args.get(other)
        if isinstance(alt, str) and alt.strip():
            notes.append(f'argument given as "{other}", not "{key}"')
            text = alt
        else:
            return ParsedDecision(
                thought, None, "", error=f'{act} needs a non-empty "{key}" argument'
            )
    clean = redact(" ".join(str(text).split())).text
    if len(clean) > MAX_INPUT_CHARS:
        notes.append(f"input cut to {MAX_INPUT_CHARS} characters")
        clean = clean[:MAX_INPUT_CHARS]
    return ParsedDecision(thought, act, clean, notes=tuple(notes))


# ---------------------------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------------------------


class Decision(BaseModel):
    """One decide step: what the agent chose and what the step cost."""

    step: int = Field(ge=1)
    thought: str = ""
    action: Action
    text: str = ""  # the tool input ("" for finish)
    forced: bool = False  # the step limit forced finish (no LLM call)
    retried: bool = False  # a corrective retry was needed
    error: str | None = None  # why an unusable reply ended in finish
    notes: list[str] = Field(default_factory=list)
    llm_calls: int = Field(default=0, ge=0)
    tokens: Tokens = Field(default_factory=Tokens)
    notional_usd: float = Field(default=0.0, ge=0)
    llm_ms: float = Field(default=0.0, ge=0)
    cache_hits: int = Field(default=0, ge=0)

    @property
    def args(self) -> dict[str, str]:
        return {} if self.action == "finish" else {ARG_KEY[self.action]: self.text}


class Observation(BaseModel):
    """One tool call's result as the agent sees it (``outcome`` is None for a duplicate)."""

    step: int = Field(ge=1)
    thought: str = ""
    action: Action
    text: str
    outcome: StoreOutcome | None = None
    duplicate_of: int | None = None


class AgentState(TypedDict, total=False):
    question: str  # PII-redacted
    user_id: str | None
    redactions: dict[str, int]
    step: int  # decide steps taken
    decisions: Annotated[list[Decision], collect]
    observations: Annotated[list[Observation], collect]
    synthesis: SynthesisInfo | None
    answer: Answer | None
    trace: Annotated[list[dict[str, Any]], collect]


def turn_input(question: str, user_id: str | None, redactions: dict[str, int]) -> AgentState:
    return {
        "question": question,
        "user_id": user_id,
        "redactions": redactions,
        "step": 0,
        "decisions": None,  # type: ignore[typeddict-item]  # the reducer resets on None
        "observations": None,  # type: ignore[typeddict-item]
        "synthesis": None,
        "answer": None,
        "trace": None,  # type: ignore[typeddict-item]
    }


def outcomes_of(observations: Sequence[Observation]) -> list[StoreOutcome]:
    return [o.outcome for o in observations if o.outcome is not None]


def retrieval_order_ids(outcomes: Sequence[StoreOutcome]) -> list[str]:
    """Every evidence id in the order the tool calls retrieved them, de-duplicated."""
    return list(dict.fromkeys(eid for o in outcomes for eid in o.evidence_ids))


# ---------------------------------------------------------------------------------------------
# Observations as the decide prompt shows them
# ---------------------------------------------------------------------------------------------


class ObservationBudget(BaseModel):
    """How much tool output the decide prompt shows (the evidence itself is never cut)."""

    block_chars: int = Field(default=1500, ge=100)  # per block
    step_chars: int = Field(default=6000, ge=200)  # per tool call
    total_chars: int = Field(default=20000, ge=500)  # all observations; oldest compacted first


def _cut(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit].rstrip() + " ... [cut]"


def _status_line(outcome: StoreOutcome) -> str:
    n = len(outcome.blocks)
    blocks = f"{n} block{'s' if n != 1 else ''}"
    if outcome.status == "ok":
        return f"Result: {blocks}."
    if outcome.status == "weak":
        return f"Result: {blocks}, but low relevance (the best passage matches poorly)."
    if outcome.status == "empty":
        return f"Result: the query ran but matched nothing ({blocks})."
    reason = _cut(outcome.error or "no reason given", 300)
    if outcome.status == "declined":
        return f"Result: the tool declined: {reason}"
    if outcome.status == "error":
        return f"Result: the tool failed: {reason}"
    return f"Result: not available ({reason})."


def _header(obs: Observation) -> str:
    key = ARG_KEY.get(obs.action, "input")
    line = f"Step {obs.step}: {obs.action} {key}={json.dumps(obs.text, ensure_ascii=False)}"
    if obs.thought:
        line += f"\n(your thought: {_cut(obs.thought, 300)})"
    return line


def render_observation(obs: Observation, budget: ObservationBudget, *, compact: bool) -> str:
    """One tool call: header, result line, then its blocks wrapped as data (or just their ids)."""
    lines = [_header(obs)]
    if obs.outcome is None:
        lines.append(f"Result: identical to step {obs.duplicate_of}; not run again.")
        return "\n".join(lines)
    outcome = obs.outcome
    lines.append(_status_line(outcome))
    if not outcome.blocks:
        return "\n".join(lines)
    if compact:
        ids = ", ".join(b.source for b in outcome.blocks)
        lines.append(f"Evidence ids (contents omitted for space; still kept as evidence): {ids}")
        return "\n".join(lines)
    used = 0
    shown = 0
    for block in outcome.blocks:
        rendered = wrap_data(_cut(block.content, budget.block_chars), block.source)
        if shown and used + len(rendered) > budget.step_chars:
            break
        lines.append(rendered)
        used += len(rendered)
        shown += 1
    rest = outcome.blocks[shown:]
    if rest:
        ids = ", ".join(b.source for b in rest)
        lines.append(f"{len(rest)} more block(s) not shown (still kept as evidence): {ids}")
    return "\n".join(lines)


def render_observations(observations: Sequence[Observation], budget: ObservationBudget) -> str:
    """All observations; over the total budget, the oldest are compacted to their evidence ids."""
    if not observations:
        return "(none yet)"
    compact = [False] * len(observations)

    def render() -> list[str]:
        return [
            render_observation(o, budget, compact=c)
            for o, c in zip(observations, compact, strict=True)
        ]

    parts = render()
    for i in range(len(observations) - 1):  # the newest stays in full
        if sum(len(p) for p in parts) <= budget.total_chars:
            break
        compact[i] = True
        parts[i] = render_observation(observations[i], budget, compact=True)
    if any(o.outcome is not None and o.outcome.blocks for o in observations):
        parts.insert(0, DATA_PREAMBLE)
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------------------------
# The agent
# ---------------------------------------------------------------------------------------------


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


class ReActPipeline:
    """A9: guardrails -> (decide -> act)* -> shared synthesis, at most ``max_steps`` decides."""

    def __init__(
        self,
        client: LLMClient,
        retrievers: StoreRetrievers,
        synthesizer: Synthesizer,
        *,
        as_of: date,
        cards: str,
        documents: str,
        max_steps: int = DEFAULT_MAX_STEPS,
        role: str = ROLE,
        prompt_version: int = DEFAULT_PROMPT_VERSION,
        budget: ObservationBudget | None = None,
        arm: str = "A9",
    ) -> None:
        if max_steps < 2:
            raise ValueError("max_steps must be at least 2 (one tool call, then finish)")
        client.settings.role(role)  # fail fast on an unknown role
        self.arm = arm
        self.client = client
        self.retrievers = retrievers
        self.synthesizer = synthesizer
        self.as_of = as_of
        self.max_steps = max_steps
        self.role = role
        self.budget = budget or ObservationBudget()
        self.system_prompt: Prompt = load_prompt("react_system", prompt_version)
        self.user_prompt: Prompt = load_prompt("react_decide", prompt_version)
        self.retry_prompt: Prompt = load_prompt("react_retry", prompt_version)
        self._system_text = self.system_prompt.render(cards=cards, documents=documents)
        self.builder = self._build()
        self.graph = self.builder.compile()

    @property
    def cli_version(self) -> str:
        return self.client.cli_version

    @property
    def prompt_id(self) -> str:
        return f"{self.system_prompt.id}+{self.user_prompt.id}"

    def warmup(self) -> None:
        """Load the retrieval models before the first timed question (no LLM call)."""
        self.retrievers.warmup()

    # -- graph ------------------------------------------------------------------------------

    def _build(self) -> StateGraph[AgentState]:
        builder: StateGraph[AgentState] = StateGraph(AgentState)
        builder.add_node("guardrails", self._guardrails)
        builder.add_node("decide", self._decide)
        builder.add_node("act", self._act)
        builder.add_node("synthesize", self._synthesize)
        builder.add_edge(START, "guardrails")
        builder.add_edge("guardrails", "decide")
        builder.add_conditional_edges("decide", self._after_decide, ["act", "synthesize"])
        builder.add_edge("act", "decide")
        builder.add_edge("synthesize", END)
        return builder

    def _guardrails(self, state: AgentState) -> dict[str, Any]:
        result = redact(state["question"])
        counts = dict(state.get("redactions") or {})
        for kind, n in result.counts.items():
            counts[str(kind)] = counts.get(str(kind), 0) + n
        return {
            "question": result.text,
            "redactions": counts,
            "trace": [{"step": "redact", "redactions": counts}],
        }

    def offered(self, user_id: str | None) -> list[str]:
        """The actions offered at a step: the available tools, then finish."""
        tools = [a for a, s in TOOL_STORE.items() if self.retrievers.available(s, user_id)]
        return [*tools, "finish"]

    def render_user_prompt(
        self, question: str, observations: Sequence[Observation], *, step: int, user_id: str | None
    ) -> str:
        return self.user_prompt.render(
            as_of=self.as_of.isoformat(),
            cardholder="yes" if user_id is not None else "no",
            step=str(step),
            max_steps=str(self.max_steps),
            tools="\n".join(TOOL_LINES[a] for a in self.offered(user_id)),
            question=question.strip(),
            observations=render_observations(observations, self.budget),
        )

    def _call(self, prompt: str, schema: dict[str, Any]) -> tuple[Any, Tokens, float, float, bool]:
        request = self.client.request_for(
            self.role, prompt, system=self._system_text, json_schema=schema
        )
        started = time.perf_counter()
        result = self.client.complete(request, role=self.role)
        response = result.response
        return (
            response.structured,
            tokens_from_usage(response.usage),
            response.notional_cost_usd,
            _ms(started),
            result.cache_hit,
        )

    def decide(
        self, question: str, observations: Sequence[Observation], *, step: int, user_id: str | None
    ) -> Decision:
        """One decide step (forced finish at the step limit; one corrective retry)."""
        if step >= self.max_steps:
            return Decision(step=step, action="finish", forced=True, thought="step limit reached")
        allowed = self.offered(user_id)
        schema = decide_json_schema(allowed)
        prompt = self.render_user_prompt(question, observations, step=step, user_id=user_id)
        raw, tokens, usd, ms, hit = self._call(prompt, schema)
        parsed = parse_decision(raw, allowed)
        calls, hits = 1, int(hit)
        retried = False
        if parsed.error is not None:
            retried = True
            previous = json.dumps(raw, ensure_ascii=False, sort_keys=True, default=str)
            suffix = self.retry_prompt.render(error=parsed.error, previous=_cut(previous, 2000))
            raw2, tokens2, usd2, ms2, hit2 = self._call(f"{prompt}\n\n{suffix}", schema)
            calls, hits = 2, hits + int(hit2)
            tokens, usd, ms = add_tokens(tokens, tokens2), usd + usd2, ms + ms2
            first_error = parsed.error
            parsed = parse_decision(raw2, allowed)
            if parsed.error is not None:
                return Decision(
                    step=step,
                    thought=parsed.thought,
                    action="finish",
                    retried=True,
                    error=f"{first_error}; after retry: {parsed.error}",
                    llm_calls=calls,
                    tokens=tokens,
                    notional_usd=usd,
                    llm_ms=ms,
                    cache_hits=hits,
                )
        return Decision(
            step=step,
            thought=parsed.thought,
            action=parsed.action or "finish",
            text=parsed.text,
            retried=retried,
            notes=list(parsed.notes),
            llm_calls=calls,
            tokens=tokens,
            notional_usd=usd,
            llm_ms=ms,
            cache_hits=hits,
        )

    def _decide(self, state: AgentState) -> dict[str, Any]:
        step = state.get("step", 0) + 1
        decision = self.decide(
            state["question"],
            state.get("observations") or [],
            step=step,
            user_id=state.get("user_id"),
        )
        event: dict[str, Any] = {
            "step": "agent_decide",
            "n": step,
            "thought": decision.thought,
            "action": decision.action,
            "args": decision.args,
            "forced": decision.forced,
            "retried": decision.retried,
            "llm_calls": decision.llm_calls,
            "cache_hits": decision.cache_hits,
            "tokens": decision.tokens.model_dump(by_alias=True),
            "notional_usd": decision.notional_usd,
            "ms": round(decision.llm_ms, 1),
        }
        if decision.error:
            event["error"] = decision.error
        if decision.notes:
            event["notes"] = decision.notes
        return {"step": step, "decisions": [decision], "trace": [event]}

    def _after_decide(self, state: AgentState) -> str:
        decisions = state.get("decisions") or []
        if not decisions or decisions[-1].action == "finish":
            return "synthesize"
        return "act"

    def _act(self, state: AgentState) -> dict[str, Any]:
        decision = (state.get("decisions") or [])[-1]
        observations = state.get("observations") or []
        for earlier in observations:
            if earlier.action == decision.action and earlier.text == decision.text:
                obs = Observation(
                    step=decision.step,
                    thought=decision.thought,
                    action=decision.action,
                    text=decision.text,
                    duplicate_of=earlier.step,
                )
                event = {
                    "step": "agent_duplicate",
                    "n": decision.step,
                    "action": decision.action,
                    "duplicate_of": earlier.step,
                }
                return {"observations": [obs], "trace": [event]}
        store = TOOL_STORE[decision.action]
        calls_so_far = len(outcomes_of(observations))
        outcome = self.retrievers.run(
            store, decision.text, user_id=state.get("user_id"), attempt=calls_so_far
        )
        obs = Observation(
            step=decision.step,
            thought=decision.thought,
            action=decision.action,
            text=decision.text,
            outcome=outcome,
        )
        event = {
            **outcome.event,
            "n": decision.step,
            "action": decision.action,
            "status": outcome.status,
            "retrieved": list(outcome.evidence_ids),
            "llm_ms_total": round(outcome.llm_ms, 1),
            "retrieval_ms_total": round(outcome.retrieval_ms, 1),
        }
        return {"observations": [obs], "trace": [event]}

    def _synthesize(self, state: AgentState) -> dict[str, Any]:
        observations = state.get("observations") or []
        outcomes = outcomes_of(observations)
        if not observations:
            decisions = state.get("decisions") or []
            invalid = bool(decisions) and decisions[-1].error is not None
            answer = Answer.abstain(NO_EVIDENCE_ANSWER if invalid else OUT_OF_SCOPE_ANSWER)
            reason = "no usable decision" if invalid else "agent finished without a tool call"
            return {
                "synthesis": SynthesisInfo(answer=answer),
                "answer": answer,
                "trace": [{"step": "abstain", "reason": reason}],
            }
        blocks, ids = merge_evidence(outcomes)
        result = self.synthesizer.synthesize(state["question"], blocks, allowed_ids=ids)
        info = SynthesisInfo(
            answer=result.answer,
            llm_calls=result.llm_calls,
            tokens=result.tokens,
            notional_usd=result.notional_usd,
            llm_ms=result.llm_ms,
        )
        return {"synthesis": info, "answer": result.answer, "trace": result.trace}

    # -- running ----------------------------------------------------------------------------

    @staticmethod
    def _prepare(question: str) -> tuple[str, dict[str, int]]:
        result = redact(question.strip())
        return result.text, {str(kind): n for kind, n in result.counts.items()}

    @property
    def _config(self) -> RunnableConfig:
        # guardrails + max_steps decides + (max_steps - 1) acts + synthesize, with headroom.
        return RunnableConfig(recursion_limit=2 * self.max_steps + 8)

    def to_result(self, state: AgentState, started: float) -> PipelineResult:
        """Fold a finished state into the arm's result (costs over decides, tools, synthesis)."""
        decisions = list(state.get("decisions") or [])
        outcomes = outcomes_of(state.get("observations") or [])
        synthesis = state.get("synthesis")
        answer = state.get("answer") or Answer.abstain(NO_EVIDENCE_ANSWER)
        usage = store_usage(outcomes)
        for d in decisions:
            usage = usage.add(d.llm_calls, d.tokens, d.notional_usd)
        llm_ms = sum(d.llm_ms for d in decisions) + sum(o.llm_ms for o in outcomes)
        if synthesis is not None:
            usage = usage.add(synthesis.llm_calls, synthesis.tokens, synthesis.notional_usd)
            llm_ms += synthesis.llm_ms
        queried = {o.store for o in outcomes if o.queried}
        return PipelineResult(
            answer=answer,
            route=[s for s in STORES if s in queried],
            evidence_ids=retrieval_order_ids(outcomes),
            llm_calls=usage.llm_calls,
            tokens=usage.tokens,
            notional_usd=usage.notional_usd,
            latency_ms=Latency(
                retrieval=sum(o.retrieval_ms for o in outcomes), llm=llm_ms, total=_ms(started)
            ),
            trace=list(state.get("trace") or []),
        )

    def run(self, question: str, *, user_id: str | None = None) -> PipelineResult:
        started = time.perf_counter()
        text, counts = self._prepare(question)
        state = cast(AgentState, self.graph.invoke(turn_input(text, user_id, counts), self._config))
        return self.to_result(state, started)

    def stream(
        self, question: str, *, user_id: str | None = None
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield ``(node, update)`` as each node finishes (for the demo's trace panel)."""
        text, counts = self._prepare(question)
        for chunk in self.graph.stream(
            turn_input(text, user_id, counts), self._config, stream_mode="updates"
        ):
            for node, update in chunk.items():
                yield str(node), dict(update or {})


__all__ = [
    "ACTIONS",
    "ARG_KEY",
    "DEFAULT_MAX_STEPS",
    "DEFAULT_PROMPT_VERSION",
    "NODES",
    "ROLE",
    "TOOL_STORE",
    "Action",
    "AgentState",
    "Decision",
    "Observation",
    "ObservationBudget",
    "ParsedDecision",
    "ReActPipeline",
    "decide_json_schema",
    "outcomes_of",
    "parse_decision",
    "render_observation",
    "render_observations",
    "retrieval_order_ids",
    "turn_input",
]
