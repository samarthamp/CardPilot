"""The demo's UI-independent layer: run one question for one cardholder, as a stream of events.

:class:`CopilotService` builds each arm on first use (never all nine at startup: the retrieval
models alone take ~3 GB) and caches it. :meth:`CopilotService.ask` runs the synchronous pipeline
in a worker thread and yields typed :class:`Event` s:

* ``status``: stage updates as they happen (routing, each store queried, synthesis), from hooks
  the service installs around the pipeline's router, retrievers and synthesizer. The hooks only
  observe: they call the original methods with the original arguments, so answers, prompts and
  cache keys are exactly those of :meth:`~cardpilot.agent.pipeline.Pipeline.run`.
* ``answer``: the :class:`~cardpilot.agent.state.Answer` (text, value, citations, abstained).
* ``evidence``: one per cited id, resolved for display (:mod:`cardpilot.api.evidence`).
* ``trace``: route, sub-questions, SQL / Cypher, LLM calls, tokens, notional $, latency, steps.
* ``error``: a validation, quota or internal error (quota errors carry the reset time).

The API's LLM client never sleeps inside a request: usage-window and rate-limit waits are turned
off (:func:`api_llm_settings`), so a quota problem surfaces at once as an ``error`` event.

Runs of one arm are serialised (one lock per arm): the hooks report to whichever request holds
the lock, and the machine has memory for one question at a time anyway.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import re
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel

from cardpilot.agent.pipeline import Pipeline, PipelineResult
from cardpilot.api.evidence import EvidenceItem, EvidenceResolver
from cardpilot.config import LLMSettings, Settings, get_settings, resolve_path
from cardpilot.guardrails.wrap import DataBlock
from cardpilot.llm.client import LLMClient, QuotaPausedError

log = logging.getLogger(__name__)

EventType = Literal["status", "answer", "evidence", "trace", "error"]

DEFAULT_ARM: Final = "A5"
ARM_DESCRIPTIONS: Final[dict[str, str]] = {
    "A1": "Vector search only: document passages (hybrid + rerank).",
    "A2": "Knowledge graph only: Cypher templates and Text2Cypher.",
    "A3": "SQL only: your own account data (text-to-SQL).",
    "A4": "All three stores at once, no routing.",
    "A5": "LLM router picks the stores, grades and retries (product default).",
    "A6": "Learned router (disabled until it is trained).",
    "A7": "Keyword-rules router over the entity linker.",
    "A8": "Oracle router: golden-set questions only.",
    "A9": "ReAct agent that calls the stores as tools.",
}
ARM_IDS: Final = tuple(ARM_DESCRIPTIONS)
_RESETS_AT = re.compile(r"resets at ([^.]+?)\.")


class Event(BaseModel):
    type: EventType
    data: dict[str, Any]


def api_llm_settings(settings: LLMSettings) -> LLMSettings:
    """``settings`` with every in-request wait turned off: a usage-window error raises
    :class:`QuotaPausedError` at once instead of sleeping until the reset, and so does the first
    transient rate limit (``max_total_s = 0``)."""
    backoff = settings.backoff.model_copy(update={"wait_for_reset": False, "max_total_s": 0.0})
    return settings.model_copy(update={"backoff": backoff})


def quota_error(exc: QuotaPausedError) -> dict[str, Any]:
    match = _RESETS_AT.search(str(exc))
    return {
        "kind": "quota",
        "message": "The Claude usage limit is reached; try again after it resets.",
        "resets_at": match.group(1).strip() if match else None,
        "detail": str(exc),
    }


# ---------------------------------------------------------------------------------------------
# Hooks: observe a pipeline's stages without changing what it does
# ---------------------------------------------------------------------------------------------

Emit = Callable[[str, str, dict[str, Any]], None]  # (stage, message, extra)

STORE_LABELS: Final = {
    "vector": "Searching the card and regulation documents",
    "graph": "Querying the knowledge graph",
    "sql": "Querying your account data",
}


class StageHooks:
    """Wraps a built pipeline's components to report stages and record synthesis evidence.

    Installed once per pipeline. ``emit`` is set only while a run holds the arm's lock; with
    no emitter the wrappers just delegate.
    """

    def __init__(self) -> None:
        self.emit: Emit | None = None
        self.blocks: list[DataBlock] = []

    def start(self, emit: Emit | None) -> None:
        self.emit = emit
        self.blocks = []

    def stop(self) -> None:
        self.emit = None

    def _say(self, stage: str, message: str, **extra: Any) -> None:
        if self.emit is not None:
            try:
                self.emit(stage, message, extra)
            except Exception:  # reporting must never break a run
                log.debug("status emit failed", exc_info=True)

    def install(self, pipeline: Any) -> None:
        if getattr(pipeline, "_cardpilot_api_hooks", None) is not None:
            return
        synth = getattr(pipeline, "synthesizer", None)
        if synth is not None and hasattr(synth, "synthesize"):
            self._wrap_synthesize(synth)
        router = getattr(pipeline, "router", None)
        if router is not None and hasattr(router, "route"):
            self._wrap_route(router)
        retrievers = getattr(pipeline, "retrievers", None)
        if retrievers is not None:
            for store in ("vector", "graph", "sql"):
                if callable(getattr(retrievers, store, None)):
                    self._wrap_store(retrievers, store)
        retriever = getattr(pipeline, "retriever", None)  # A1
        if retriever is not None and hasattr(retriever, "search"):
            self._wrap_search(retriever)
        sql_for_user = getattr(pipeline, "sql_for_user", None)  # A3
        if callable(sql_for_user) and retrievers is None:
            pipeline.sql_for_user = self._wrap_sql_factory(sql_for_user)
        pipeline._cardpilot_api_hooks = self

    def _wrap_synthesize(self, synth: Any) -> None:
        original = synth.synthesize

        @functools.wraps(original)
        def synthesize(question: str, blocks: Sequence[DataBlock], *args: Any, **kw: Any) -> Any:
            self.blocks = list(blocks)
            self._say("synthesis", f"Writing the answer from {len(blocks)} evidence blocks")
            return original(question, blocks, *args, **kw)

        synth.synthesize = synthesize

    def _wrap_route(self, router: Any) -> None:
        original = router.route

        @functools.wraps(original)
        def route(question: str, *args: Any, **kw: Any) -> Any:
            self._say("route", "Choosing which stores to query")
            decision = original(question, *args, **kw)
            stores = list(getattr(decision, "stores", []) or [])
            if getattr(decision, "out_of_scope", False):
                self._say("route", "The question looks out of scope", stores=stores)
            else:
                self._say(
                    "route",
                    f"Route: {', '.join(stores) or 'no store'}",
                    stores=stores,
                    sub_questions=dict(getattr(decision, "sub_questions", {}) or {}),
                )
            return decision

        router.route = route

    def _wrap_store(self, retrievers: Any, store: str) -> None:
        original = getattr(retrievers, store)

        @functools.wraps(original)
        def run(query: str, *args: Any, **kw: Any) -> Any:
            self._say(store, STORE_LABELS[store] + "…", query=query)
            outcome = original(query, *args, **kw)
            status = getattr(outcome, "status", "?")
            n = len(getattr(outcome, "evidence_ids", []) or [])
            self._say(store, f"{store}: {status}, {n} evidence item(s)", status=status, items=n)
            return outcome

        setattr(retrievers, store, run)

    def _wrap_search(self, retriever: Any) -> None:
        original = retriever.search

        @functools.wraps(original)
        def search(query: str, *args: Any, **kw: Any) -> Any:
            self._say("vector", STORE_LABELS["vector"] + "…", query=query)
            result = original(query, *args, **kw)
            n = len(getattr(result, "hits", []) or [])
            self._say("vector", f"vector: {n} passage(s)", items=n)
            return result

        retriever.search = search

    def _wrap_sql_factory(self, factory: Callable[[str], Any]) -> Callable[[str], Any]:
        hooks = self

        class _Asker:
            def __init__(self, inner: Any) -> None:
                self.inner = inner

            def ask(self, question: str) -> Any:
                hooks._say("sql", STORE_LABELS["sql"] + "…", query=question)
                result = self.inner.ask(question)
                status = "error" if getattr(result, "error", None) else "ok"
                rows = getattr(result, "row_count", 0)
                hooks._say("sql", f"sql: {status}, {rows} row(s)", status=status, items=rows)
                return result

            def __getattr__(self, name: str) -> Any:
                return getattr(self.inner, name)

        def wrapped(user_id: str) -> Any:
            return _Asker(factory(user_id))

        return wrapped


# ---------------------------------------------------------------------------------------------
# Trace summary
# ---------------------------------------------------------------------------------------------


def trace_payload(arm: str, result: PipelineResult) -> dict[str, Any]:
    """What the trace panel shows: route, sub-questions, queries, cost, latency and every step."""
    from cardpilot.agent.cli import _trace_line

    trace = result.trace
    route_event = next((e for e in trace if e.get("step") == "route"), {})
    sql = [
        {"query": e.get("query"), "sql": e["sql"], "status": e.get("status")}
        for e in trace
        if e.get("step") == "sql" and e.get("sql")
    ]
    cypher: list[dict[str, Any]] = []
    for e in trace:
        if e.get("step") != "graph" or e.get("status") == "unavailable":
            continue
        cypher.append(
            {
                "query": e.get("query"),
                "path": e.get("path"),
                "template_id": e.get("template_id"),
                "params": e.get("params"),
                "cypher": e.get("cypher"),
                "status": e.get("status"),
            }
        )
    steps: list[str] = []
    for event in trace:
        try:
            steps.append(_trace_line(event))
        except Exception:
            steps.append(str(event.get("step", "?")))
    return {
        "arm": arm,
        "route": result.route,
        "router": route_event.get("router"),
        "sub_questions": route_event.get("sub_questions") or {},
        "rationale": route_event.get("rationale"),
        "evidence_ids": result.evidence_ids,
        "sql": sql,
        "cypher": cypher,
        "llm_calls": result.llm_calls,
        "tokens": result.tokens.model_dump(by_alias=True),
        "notional_usd": round(result.notional_usd, 6),
        "latency_ms": result.latency_ms.model_dump(),
        "steps": steps,
        "events": trace,
    }


# ---------------------------------------------------------------------------------------------
# The service
# ---------------------------------------------------------------------------------------------

PipelineFactory = Callable[[str], Pipeline]


class CopilotService:
    """Lazily built arms, the evidence resolver and the user list, shared by every request."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        factory: PipelineFactory | None = None,
        resolver: EvidenceResolver | None = None,
        users: Callable[[], list[dict[str, Any]]] | None = None,
        disabled: Callable[[str], str | None] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._factory = factory
        self._resolver = resolver
        self._users_loader = users
        self._disabled = disabled
        self._client: LLMClient | None = None
        self._lock = threading.Lock()
        self._pipelines: dict[str, Pipeline] = {}
        self._hooks: dict[str, StageHooks] = {}
        self._build_locks: dict[str, threading.Lock] = {a: threading.Lock() for a in ARM_IDS}
        self._run_locks: dict[str, threading.Lock] = {a: threading.Lock() for a in ARM_IDS}
        self._users: list[dict[str, Any]] | None = None

    # -- arms -------------------------------------------------------------------------------

    def disabled_reason(self, arm: str) -> str | None:
        if self._disabled is not None:
            return self._disabled(arm)
        if arm == "A6":
            path = resolve_path(Path(self.settings.arms.routed.learned_model))
            if not path.exists():
                return (
                    "A6 (learned router) is disabled: its model is not trained yet "
                    "(router-train split). Pick another arm, e.g. A5."
                )
        return None

    def arms(self) -> list[dict[str, Any]]:
        out = []
        for arm, description in ARM_DESCRIPTIONS.items():
            reason = self.disabled_reason(arm)
            out.append(
                {
                    "id": arm,
                    "description": description,
                    "default": arm == DEFAULT_ARM,
                    "enabled": reason is None,
                    "disabled_reason": reason,
                    "loaded": arm in self._pipelines,
                }
            )
        return out

    def client(self) -> LLMClient:
        with self._lock:
            if self._client is None:
                self._client = LLMClient(
                    api_llm_settings(self.settings.llm),
                    run_id=f"api-{time.strftime('%Y%m%d-%H%M%S')}",
                )
            return self._client

    def _build(self, arm: str) -> Pipeline:
        if self._factory is not None:
            return self._factory(arm)
        from cardpilot.agent.pipelines import build_pipeline, make_a9

        if arm == "A9":
            pipeline: Pipeline = make_a9(client=self.client(), settings=self.settings)
            return pipeline
        return build_pipeline(arm, self.client(), self.settings)

    def is_loaded(self, arm: str) -> bool:
        return arm in self._pipelines

    def pipeline(self, arm: str) -> tuple[Pipeline, StageHooks]:
        """The arm's pipeline, built (and its hooks installed) on first use."""
        with self._build_locks[arm]:
            if arm not in self._pipelines:
                pipeline = self._build(arm)
                hooks = StageHooks()
                hooks.install(pipeline)
                self._hooks[arm] = hooks
                self._pipelines[arm] = pipeline
            return self._pipelines[arm], self._hooks[arm]

    # -- users and evidence ------------------------------------------------------------------

    def users(self) -> list[dict[str, Any]]:
        with self._lock:
            if self._users is None:
                loader = self._users_loader or (lambda: load_users(self.settings))
                self._users = loader()
            return self._users

    def known_user(self, user_id: str) -> bool:
        try:
            users = self.users()
        except Exception:  # no warehouse: let the pipeline deal with it
            return True
        return any(u["user_id"] == user_id for u in users)

    def resolver(self) -> EvidenceResolver:
        with self._lock:
            if self._resolver is None:
                self._resolver = default_resolver(self.settings)
            return self._resolver

    # -- one question ------------------------------------------------------------------------

    def run_sync(
        self, question: str, *, user_id: str | None, arm: str, emit: Emit | None = None
    ) -> tuple[PipelineResult, list[EvidenceItem]]:
        """Build (if needed) and run one arm, then resolve its citations. Blocking."""
        if not self.is_loaded(arm) and emit is not None:
            emit("load", f"Loading arm {arm} (first use; this takes a while)", {})
        pipeline, hooks = self.pipeline(arm)
        with self._run_locks[arm]:
            hooks.start(emit)
            try:
                result = pipeline.run(question, user_id=user_id)
                blocks = list(hooks.blocks)
            finally:
                hooks.stop()
        if emit is not None and result.answer.citations:
            emit("evidence", "Resolving the cited evidence", {})
        evidence = self.resolver().resolve(
            result.answer.citations, user_id=user_id, blocks=blocks, trace=result.trace
        )
        return result, evidence

    async def ask(
        self,
        question: str,
        *,
        user_id: str | None,
        arm: str = DEFAULT_ARM,
        thread_id: str | None = None,
    ) -> AsyncIterator[Event]:
        """Answer one question as a stream of events (see the module docstring)."""
        thread = thread_id or uuid.uuid4().hex[:12]
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Event] = asyncio.Queue()
        started = time.perf_counter()

        def emit(stage: str, message: str, extra: Mapping[str, Any]) -> None:
            event = Event(type="status", data={"stage": stage, "message": message, **extra})
            loop.call_soon_threadsafe(queue.put_nowait, event)

        yield Event(
            type="status",
            data={
                "stage": "start",
                "message": f"Asking {arm}",
                "arm": arm,
                "user_id": user_id,
                "thread_id": thread,
            },
        )
        task: asyncio.Future[tuple[PipelineResult, list[EvidenceItem]]] = asyncio.ensure_future(
            asyncio.to_thread(self.run_sync, question, user_id=user_id, arm=arm, emit=emit)
        )
        while True:
            getter = asyncio.ensure_future(queue.get())
            waiting: set[asyncio.Future[Any]] = {getter, task}
            done, _ = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
            if getter in done:
                yield getter.result()
                continue
            getter.cancel()
            break
        while not queue.empty():
            yield queue.get_nowait()

        try:
            result, evidence = task.result()
        except QuotaPausedError as exc:
            yield Event(type="error", data={**quota_error(exc), "thread_id": thread})
            return
        except Exception as exc:
            log.exception("question failed")
            yield Event(
                type="error",
                data={
                    "kind": "internal",
                    "message": f"{type(exc).__name__}: {exc}",
                    "thread_id": thread,
                },
            )
            return

        yield Event(
            type="answer",
            data={**result.answer.model_dump(mode="json"), "arm": arm, "thread_id": thread},
        )
        for n, item in enumerate(evidence, start=1):
            yield Event(type="evidence", data={"n": n, **item.model_dump(mode="json")})
        yield Event(type="trace", data=trace_payload(arm, result))
        yield Event(
            type="status",
            data={
                "stage": "done",
                "message": "Done",
                "thread_id": thread,
                "elapsed_ms": round((time.perf_counter() - started) * 1000.0),
            },
        )


# ---------------------------------------------------------------------------------------------
# Production wiring
# ---------------------------------------------------------------------------------------------


def load_users(settings: Settings) -> list[dict[str, Any]]:
    """Every synthetic cardholder with a persona label for the picker (no names)."""
    from cardpilot.retrieval.sql import get_warehouse

    warehouse = get_warehouse(resolve_path(settings.sql.warehouse_path))
    output = warehouse.execute(
        """
        SELECT u.user_id, u.persona, u.city,
               string_agg(c.name, ', ' ORDER BY c.name) AS cards
        FROM users u
        LEFT JOIN user_cards uc ON uc.user_id = u.user_id
        LEFT JOIN cards c ON c.card_id = uc.card_id
        GROUP BY u.user_id, u.persona, u.city
        ORDER BY u.user_id
        """,
        timeout_s=10.0,
        max_rows=100_000,
    )
    users = []
    for row in output.rows:
        persona = str(row["persona"]).replace("_", " ")
        cards = row.get("cards") or "no cards"
        users.append(
            {
                "user_id": row["user_id"],
                "persona": row["persona"],
                "city": row["city"],
                "cards": cards,
                "label": f"{row['user_id']} · {persona}, {row['city']} · {cards}",
            }
        )
    return users


def default_resolver(settings: Settings) -> EvidenceResolver:
    """The resolver over the real chunk files, manifest, Neo4j and warehouse."""
    from cardpilot.api.evidence import ChunkIndex, ScopedRowReader, SourceInfo, neo4j_lookup
    from cardpilot.ingest.manifest import load_manifest
    from cardpilot.paths import CHUNKS_DIR
    from cardpilot.retrieval.sql import get_warehouse
    from cardpilot.stores.neo4j import get_driver

    chunks = ChunkIndex(sorted(CHUNKS_DIR.glob("*.jsonl")))

    def sources() -> dict[str, SourceInfo]:
        return {
            s.id: SourceInfo(title=s.title, url=s.url, format=s.format) for s in load_manifest()
        }

    def rows() -> ScopedRowReader:
        return ScopedRowReader(get_warehouse(resolve_path(settings.sql.warehouse_path)))

    return EvidenceResolver(
        chunks=chunks.get,
        sources=sources,
        kg_lookup=neo4j_lookup(lambda: get_driver(settings.kg), settings.kg),
        rows=rows,
    )


__all__ = [
    "ARM_DESCRIPTIONS",
    "ARM_IDS",
    "DEFAULT_ARM",
    "CopilotService",
    "Event",
    "StageHooks",
    "api_llm_settings",
    "default_resolver",
    "load_users",
    "quota_error",
    "trace_payload",
]
