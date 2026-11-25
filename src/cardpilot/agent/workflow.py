"""The routed workflow: arms A5-A8 are this graph with different routers.

::

    START -> guardrails -> route --(out of scope)--------------------------> abstain -> END
                             |
                             +--Send per chosen store--> retrieve (parallel) -> grade
                                                            ^                    |
                                                            +--retry (<= 1)------+
                                                                                 |
                                                                     synthesize -> END

* **guardrails**: the question reaches the graph already PII-redacted (``RoutedPipeline.run``
  redacts before invoking, so raw PII never enters the graph state or a checkpoint); the node
  redacts again (idempotent) as a guard and records the redaction counts.
* **route**: the router's :class:`~cardpilot.router.base.RouteDecision`. Out of scope: abstain
  without retrieval. Otherwise one ``Send("retrieve", task)`` per chosen store, with the
  router's sub-question for that store (or the full question).
* **retrieve**: one store, one (sub-)question (:class:`~cardpilot.agent.evidence.StoreRetrievers`);
  the parallel branches' outcomes are collected by the state reducer.
* **grade**: decides at most ONE retry round, only after the routed round (attempt 0):

  1. every store whose outcome is not ``ok`` (empty, weak, declined, error, or SQL without a
     cardholder) and that was asked a sub-question is re-asked the full question ("relax");
  2. if no store returned usable evidence, the first store in the router's ranking that has not
     been tried and is available is queried with the full question ("re-route").

  Nothing to do: straight to synthesis. After the retry round the workflow always synthesizes.
* **synthesize**: the shared :class:`~cardpilot.agent.synthesis.Synthesizer`, unchanged, over the
  evidence of every round in a fixed order (vector, graph, sql; then attempt), so identical
  evidence gives the same synthesis request as any other arm. If the only store asked was SQL
  and no cardholder is selected, it abstains with the A3 "no cardholder" message instead.

The compiled graph holds no per-question state, so one :class:`RoutedPipeline` serves every
worker thread of the experiment runner (the retrievers serialise local-model use themselves).
Evaluation runs single-turn without a checkpointer. The interactive/demo path
(:meth:`RoutedPipeline.chat`, :meth:`RoutedPipeline.stream` with a ``thread_id``) compiles the
same graph with a SQLite checkpointer keyed by ``thread_id``; each turn appends
``{question, answer}`` to the thread's ``history``. The history is persisted for the demo UI;
it is not fed back into any prompt (the shared synthesis prompt stays identical across arms).
"""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any, Final, TypedDict, cast

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from cardpilot.agent.evidence import (
    StoreOutcome,
    StoreRetrievers,
    critical_path_ms,
    merge_evidence,
    store_usage,
)
from cardpilot.agent.pipeline import PipelineResult
from cardpilot.agent.state import STORES, Answer, Store
from cardpilot.agent.synthesis import Synthesizer
from cardpilot.evaluation.schema import Latency, Tokens
from cardpilot.guardrails.pii import redact
from cardpilot.router.base import RouteDecision, Router

OUT_OF_SCOPE_ANSWER: Final = (
    "This question is outside what I can answer from Indian credit-card rules, card terms and "
    "your own account data, so I won't guess."
)
NO_USER_ANSWER: Final = (
    "This question needs your own account data, but no cardholder is selected, so I can't "
    "answer it."
)

NODES: Final = ("guardrails", "route", "retrieve", "grade", "synthesize", "abstain")


# ---------------------------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------------------------


def collect(left: list[Any] | None, right: list[Any] | None) -> list[Any]:
    """Append reducer that ``None`` resets (a new turn on a checkpointed thread starts empty)."""
    if right is None:
        return []
    return [*(left or []), *right]


def append(left: list[Any] | None, right: list[Any] | None) -> list[Any]:
    """Plain append reducer (the chat history is kept across turns)."""
    return [*(left or []), *(right or [])]


class RetrieveTask(TypedDict):
    """The payload of one ``Send`` to the retrieve node."""

    store: Store
    query: str
    user_id: str | None
    attempt: int
    reason: str  # "routed", "relax" or "re-route"


class SynthesisInfo(BaseModel):
    """What the synthesis step produced and cost (kept in the state for the result)."""

    answer: Answer
    llm_calls: int = 0
    tokens: Tokens = Field(default_factory=Tokens)
    notional_usd: float = 0.0
    llm_ms: float = 0.0


class WorkflowState(TypedDict, total=False):
    """The LangGraph state of one turn."""

    question: str  # PII-redacted
    user_id: str | None
    redactions: dict[str, int]
    decision: RouteDecision | None
    outcomes: Annotated[list[StoreOutcome], collect]
    attempt: int  # 0 until the grade step plans a retry, then 1
    retry: list[RetrieveTask]
    synthesis: SynthesisInfo | None
    answer: Answer | None
    trace: Annotated[list[dict[str, Any]], collect]
    history: Annotated[list[dict[str, Any]], append]


def turn_input(question: str, user_id: str | None, redactions: dict[str, int]) -> WorkflowState:
    """The input of one turn; resets every per-turn field (needed on a checkpointed thread)."""
    return {
        "question": question,
        "user_id": user_id,
        "redactions": redactions,
        "decision": None,
        "outcomes": None,  # type: ignore[typeddict-item]  # the reducer resets on None
        "attempt": 0,
        "retry": [],
        "synthesis": None,
        "answer": None,
        "trace": None,  # type: ignore[typeddict-item]
    }


# ---------------------------------------------------------------------------------------------
# The workflow
# ---------------------------------------------------------------------------------------------


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


class RoutedPipeline:
    """A5-A8: guardrails -> router -> parallel retrieval -> grade & retry (<= 1) -> synthesis."""

    def __init__(
        self,
        arm: str,
        router: Router,
        retrievers: StoreRetrievers,
        synthesizer: Synthesizer,
        *,
        retry: bool = True,
    ) -> None:
        self.arm = arm
        self.router = router
        self.retrievers = retrievers
        self.synthesizer = synthesizer
        self.retry_enabled = retry
        self.builder = self._build()
        self.graph = self.builder.compile()
        self._chat_lock = threading.Lock()
        self._chat_graphs: dict[str, Any] = {}

    @property
    def cli_version(self) -> str:
        return self.synthesizer.client.cli_version

    def warmup(self) -> None:
        """Load the retrieval models before the first timed question (no LLM call)."""
        self.retrievers.warmup()

    # -- graph ------------------------------------------------------------------------------

    def _build(self) -> StateGraph[WorkflowState]:
        builder: StateGraph[WorkflowState] = StateGraph(WorkflowState)
        builder.add_node("guardrails", self._guardrails)
        builder.add_node("route", self._route)
        builder.add_node("retrieve", self._retrieve)  # type: ignore[arg-type]  # Send payload
        builder.add_node("grade", self._grade)
        builder.add_node("synthesize", self._synthesize)
        builder.add_node("abstain", self._abstain)
        builder.add_edge(START, "guardrails")
        builder.add_edge("guardrails", "route")
        builder.add_conditional_edges("route", self._fan_out, ["retrieve", "abstain"])
        builder.add_edge("retrieve", "grade")
        builder.add_conditional_edges("grade", self._after_grade, ["retrieve", "synthesize"])
        builder.add_edge("synthesize", END)
        builder.add_edge("abstain", END)
        return builder

    def _guardrails(self, state: WorkflowState) -> dict[str, Any]:
        result = redact(state["question"])
        counts = dict(state.get("redactions") or {})
        for kind, n in result.counts.items():
            counts[str(kind)] = counts.get(str(kind), 0) + n
        return {
            "question": result.text,
            "redactions": counts,
            "trace": [{"step": "redact", "redactions": counts}],
        }

    def _route(self, state: WorkflowState) -> dict[str, Any]:
        decision = self.router.route(state["question"], user_id=state.get("user_id"))
        event: dict[str, Any] = {
            "step": "route",
            "router": self.router.name,
            "stores": list(decision.stores),
            "out_of_scope": decision.out_of_scope,
            "sub_questions": dict(decision.sub_questions),
            "ranking": list(decision.ranking),
            "rationale": decision.rationale,
        }
        if decision.scores is not None:
            event["scores"] = dict(decision.scores)
        if decision.llm_calls:
            event.update(
                llm_calls=decision.llm_calls,
                cache_hit=decision.cache_hit,
                tokens=decision.tokens.model_dump(by_alias=True),
                notional_usd=decision.notional_usd,
                ms=round(decision.llm_ms, 1),
            )
        return {"decision": decision, "trace": [event]}

    def _fan_out(self, state: WorkflowState) -> list[Send] | str:
        decision = state["decision"]
        if decision is None or decision.out_of_scope:
            return "abstain"
        question = state["question"]
        return [
            Send(
                "retrieve",
                RetrieveTask(
                    store=store,
                    query=decision.question_for(store, question),
                    user_id=state.get("user_id"),
                    attempt=0,
                    reason="routed",
                ),
            )
            for store in decision.stores
        ]

    def _retrieve(self, task: RetrieveTask) -> dict[str, Any]:
        outcome = self.retrievers.run(
            task["store"], task["query"], user_id=task["user_id"], attempt=task["attempt"]
        )
        event = {**outcome.event, "attempt": task["attempt"], "reason": task["reason"]}
        return {"outcomes": [outcome], "trace": [event]}

    def plan_retry(self, state: WorkflowState) -> list[RetrieveTask]:
        """The retry round for the routed round's outcomes (empty: no retry)."""
        decision = state.get("decision")
        if not self.retry_enabled or decision is None or state.get("attempt", 0) >= 1:
            return []
        question = state["question"]
        user_id = state.get("user_id")
        outcomes = [o for o in state.get("outcomes") or [] if o.attempt == 0]
        tasks: list[RetrieveTask] = []
        for outcome in outcomes:
            if (
                not outcome.usable
                and outcome.query != question
                and self.retrievers.available(outcome.store, user_id)
            ):
                tasks.append(
                    RetrieveTask(
                        store=outcome.store,
                        query=question,
                        user_id=user_id,
                        attempt=1,
                        reason="relax",
                    )
                )
        if not any(o.usable for o in outcomes):
            tried = {o.store for o in outcomes}
            for store in decision.ranking:
                if store not in tried and self.retrievers.available(store, user_id):
                    tasks.append(
                        RetrieveTask(
                            store=store,
                            query=question,
                            user_id=user_id,
                            attempt=1,
                            reason="re-route",
                        )
                    )
                    break
        return tasks

    def _grade(self, state: WorkflowState) -> dict[str, Any]:
        attempt = state.get("attempt", 0)
        current = [o for o in state.get("outcomes") or [] if o.attempt == attempt]
        tasks = self.plan_retry(state)
        event: dict[str, Any] = {
            "step": "grade",
            "attempt": attempt,
            "statuses": {o.store: o.status for o in current},
            "retry": [{"store": t["store"], "reason": t["reason"]} for t in tasks],
        }
        update: dict[str, Any] = {"retry": tasks, "trace": [event]}
        if tasks:
            update["attempt"] = 1
        return update

    def _after_grade(self, state: WorkflowState) -> list[Send] | str:
        tasks = state.get("retry") or []
        if not tasks:
            return "synthesize"
        return [Send("retrieve", task) for task in tasks]

    def _synthesize(self, state: WorkflowState) -> dict[str, Any]:
        outcomes = list(state.get("outcomes") or [])
        blocks, ids = merge_evidence(outcomes)
        if (
            not blocks
            and outcomes
            and all(o.store == "sql" and o.status == "unavailable" for o in outcomes)
        ):
            answer = Answer.abstain(NO_USER_ANSWER)
            event = {"step": "abstain", "reason": "sql needs a cardholder"}
            return {
                "synthesis": SynthesisInfo(answer=answer),
                "answer": answer,
                "trace": [event],
                "history": [{"question": state["question"], "answer": answer.answer}],
            }
        result = self.synthesizer.synthesize(state["question"], blocks, allowed_ids=ids)
        info = SynthesisInfo(
            answer=result.answer,
            llm_calls=result.llm_calls,
            tokens=result.tokens,
            notional_usd=result.notional_usd,
            llm_ms=result.llm_ms,
        )
        return {
            "synthesis": info,
            "answer": result.answer,
            "trace": result.trace,
            "history": [{"question": state["question"], "answer": result.answer.answer}],
        }

    def _abstain(self, state: WorkflowState) -> dict[str, Any]:
        answer = Answer.abstain(OUT_OF_SCOPE_ANSWER)
        return {
            "synthesis": SynthesisInfo(answer=answer),
            "answer": answer,
            "trace": [{"step": "abstain", "reason": "out of scope"}],
            "history": [{"question": state["question"], "answer": answer.answer}],
        }

    # -- running ----------------------------------------------------------------------------

    @staticmethod
    def _prepare(question: str) -> tuple[str, dict[str, int]]:
        result = redact(question.strip())
        return result.text, {str(kind): n for kind, n in result.counts.items()}

    def to_result(self, state: WorkflowState, started: float) -> PipelineResult:
        """Fold a finished state into the arm's result (costs over router, stores, synthesis)."""
        decision = state.get("decision")
        outcomes = list(state.get("outcomes") or [])
        synthesis = state.get("synthesis")
        answer = state.get("answer") or Answer.abstain(OUT_OF_SCOPE_ANSWER)
        usage = store_usage(outcomes)
        if decision is not None:
            usage = usage.add(decision.llm_calls, decision.tokens, decision.notional_usd)
        if synthesis is not None:
            usage = usage.add(synthesis.llm_calls, synthesis.tokens, synthesis.notional_usd)
        retrieval_ms, store_llm_ms = critical_path_ms(outcomes)
        llm_ms = store_llm_ms + (decision.llm_ms if decision else 0.0)
        llm_ms += synthesis.llm_ms if synthesis else 0.0
        queried = {o.store for o in outcomes if o.queried}
        _, evidence_ids = merge_evidence(outcomes)
        return PipelineResult(
            answer=answer,
            route=[s for s in STORES if s in queried],
            evidence_ids=evidence_ids,
            llm_calls=usage.llm_calls,
            tokens=usage.tokens,
            notional_usd=usage.notional_usd,
            latency_ms=Latency(retrieval=retrieval_ms, llm=llm_ms, total=_ms(started)),
            trace=list(state.get("trace") or []),
        )

    def run(self, question: str, *, user_id: str | None = None) -> PipelineResult:
        started = time.perf_counter()
        text, counts = self._prepare(question)
        state = cast(WorkflowState, self.graph.invoke(turn_input(text, user_id, counts)))
        return self.to_result(state, started)

    # -- interactive / demo -----------------------------------------------------------------

    def chat_graph(self, checkpoint_path: Path) -> Any:
        """The same graph with a SQLite checkpointer (one per database file, built once)."""
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
        from langgraph.checkpoint.sqlite import SqliteSaver

        from cardpilot.guardrails.wrap import DataBlock

        # Only this state's own types are deserialised from a checkpoint (no arbitrary classes).
        allowed: list[type] = [RouteDecision, StoreOutcome, DataBlock, Tokens, SynthesisInfo]
        allowed.append(Answer)
        key = str(checkpoint_path.resolve())
        with self._chat_lock:
            if key not in self._chat_graphs:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                connection = sqlite3.connect(key, check_same_thread=False)
                serde = JsonPlusSerializer(allowed_msgpack_modules=allowed)
                saver = SqliteSaver(connection, serde=serde)
                self._chat_graphs[key] = self.builder.compile(checkpointer=saver)
            return self._chat_graphs[key]

    def chat(
        self,
        question: str,
        *,
        thread_id: str,
        checkpoint_path: Path,
        user_id: str | None = None,
    ) -> PipelineResult:
        """One turn of a persisted conversation (demo path; evaluation uses :meth:`run`)."""
        started = time.perf_counter()
        text, counts = self._prepare(question)
        graph = self.chat_graph(checkpoint_path)
        config = {"configurable": {"thread_id": thread_id}}
        state: WorkflowState = graph.invoke(turn_input(text, user_id, counts), config)
        return self.to_result(state, started)

    def history(self, *, thread_id: str, checkpoint_path: Path) -> list[dict[str, Any]]:
        graph = self.chat_graph(checkpoint_path)
        snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
        return list(snapshot.values.get("history") or [])

    def stream(
        self,
        question: str,
        *,
        user_id: str | None = None,
        thread_id: str | None = None,
        checkpoint_path: Path | None = None,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield ``(node, update)`` as each node finishes (for SSE / the Streamlit trace panel).

        With ``thread_id`` and ``checkpoint_path`` the turn is checkpointed like :meth:`chat`.
        """
        text, counts = self._prepare(question)
        graph: Any = self.graph
        config: dict[str, Any] | None = None
        if thread_id is not None:
            if checkpoint_path is None:
                raise ValueError("thread_id needs a checkpoint_path")
            graph = self.chat_graph(checkpoint_path)
            config = {"configurable": {"thread_id": thread_id}}
        for chunk in graph.stream(turn_input(text, user_id, counts), config, stream_mode="updates"):
            for node, update in chunk.items():
                yield str(node), dict(update or {})


__all__ = [
    "NODES",
    "NO_USER_ANSWER",
    "OUT_OF_SCOPE_ANSWER",
    "RetrieveTask",
    "RoutedPipeline",
    "SynthesisInfo",
    "WorkflowState",
    "append",
    "collect",
    "turn_input",
]
