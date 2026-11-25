"""Experiment arms A1-A8 and the runner's factories (``make_a1`` ...).

Every arm follows the :class:`~cardpilot.agent.pipeline.Pipeline` contract: redact PII from the
question first, retrieve, render the evidence as :class:`~cardpilot.guardrails.wrap.DataBlock`\\ s
(:mod:`cardpilot.agent.evidence`, deterministic, so identical evidence renders byte-identically in
every arm) and end in the one shared :class:`~cardpilot.agent.synthesis.Synthesizer`, so arms differ
only in their evidence and share synthesis cache entries.

* **A1** (:class:`VectorOnlyPipeline`): one vector search with a configurable
  :class:`~cardpilot.retrieval.vector.VectorConfig` (default structural / bge-base / hybrid +
  rerank, k = 5), one block per passage.
* **A2** (:class:`GraphOnlyPipeline`): the graph retriever (templates, Text2Cypher or both,
  ``arms.a2.mode`` else ``graph.mode``), then a query block (``kg:Query:<hash>``) and one block
  per graph node the rows name. When the graph step declines or fails, the arm abstains without
  a synthesis call.
* **A3** (:class:`SQLOnlyPipeline`): text-to-SQL for the asking user
  (:class:`~cardpilot.retrieval.sql.SQLRetriever`), then one block with the query and its result.
  When the result has primary-key columns, each record gets its own block (``sql:<table>:<id>``)
  so the answer can cite it; aggregates stay in the query block (``sql:query:<hash>``). With no
  user, or when the SQL step declines or fails, the arm abstains without a synthesis call.
* **A4** (:class:`AllStoresPipeline`): vector, graph and (with a cardholder) SQL in parallel
  for the full question, evidence concatenated in a fixed order (vector, graph, sql) with at
  most ``arms.a4.evidence_cap`` passages / rows per store, one synthesis call. No routing, no
  retry.
* **A5-A8** (:class:`~cardpilot.agent.workflow.RoutedPipeline`): the routed LangGraph workflow with
  the LLM (A5), learned (A6), keyword-rules (A7) or oracle (A8) router.

Costs add up over every sub-call (routing, SQL / Cypher generation and their retries,
synthesis). Latency is split into retrieval, LLM and total wall time; for stores queried in
parallel, retrieval and LLM time are the slowest store's (see
:func:`cardpilot.agent.evidence.critical_path_ms`).

Factories build process-wide shared pieces once (the Neo4j driver, the graph vocabulary, the
entity linker; the encoders are cached by ``cardpilot.retrieval.embed``), so several arms in one
runner process do not load them twice.
"""

from __future__ import annotations

import atexit
import copy
import threading
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from cardpilot.agent.evidence import (
    MODEL_LOCK,
    ROW_KEY_ORDER,
    EvidenceCaps,
    GraphAsker,
    SQLAsker,
    SQLFactory,
    StoreRetrievers,
    VectorSearcher,
    chunk_block,
    critical_path_ms,
    graph_blocks,
    merge_evidence,
    query_evidence_id,
    sql_blocks,
    store_usage,
    vector_blocks,
)
from cardpilot.agent.pipeline import Pipeline, PipelineResult
from cardpilot.agent.state import STORES, Answer, Store
from cardpilot.agent.synthesis import ROLE as SYNTHESIS_ROLE
from cardpilot.agent.synthesis import Synthesizer, add_tokens
from cardpilot.agent.workflow import RoutedPipeline
from cardpilot.config import ArmVectorSettings, Settings, get_settings, resolve_path
from cardpilot.evaluation.schema import Latency, Tokens
from cardpilot.guardrails.pii import redact
from cardpilot.llm.client import LLMClient
from cardpilot.retrieval.sql import ROLE as SQL_ROLE
from cardpilot.retrieval.sql import USER_ID, SQLRetriever
from cardpilot.retrieval.vector import VectorConfig

if TYPE_CHECKING:
    from cardpilot.agent.react import ReActPipeline
    from cardpilot.retrieval.graph import GraphRetriever
    from cardpilot.router.base import Router

ARMS: Final = ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8")

NO_USER_ANSWER: Final = (
    "This question needs your own account data, but no cardholder is selected, so I can't "
    "answer it."
)
SQL_DECLINED_ANSWER: Final = "Your account records don't contain the answer to this question."
SQL_FAILED_ANSWER: Final = (
    "I couldn't retrieve your account data for this question, so I can't answer it reliably."
)
SQL_EMPTY_ANSWER: Final = "I found no records in your account data that answer this question."
GRAPH_DECLINED_ANSWER: Final = "The card and regulation knowledge graph doesn't hold the answer."
GRAPH_FAILED_ANSWER: Final = (
    "I couldn't query the card and regulation knowledge graph for this question, so I can't "
    "answer it reliably."
)
GRAPH_EMPTY_ANSWER: Final = "I found nothing in the card and regulation knowledge graph for this."

# ---------------------------------------------------------------------------------------------
# Arms
# ---------------------------------------------------------------------------------------------


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def redact_question(question: str) -> tuple[str, dict[str, Any]]:
    """The question with PII replaced by placeholders, and a trace event (counts only)."""
    result = redact(question.strip())
    counts = {str(kind): n for kind, n in result.counts.items()}
    return result.text, {"step": "redact", "redactions": counts}


def vector_config(settings: ArmVectorSettings) -> VectorConfig:
    return VectorConfig(**settings.model_dump())


def _query_role(client: LLMClient, model: str | None, query_model: str | None) -> str | None:
    """The LLM role for SQL and Cypher generation: ``query_model``, else ``model`` (the E5 tier
    arms swap every LLM role at once), else None (the retrievers' default ``query_gen``)."""
    role = query_model or model
    if role is not None:
        client.settings.role(role)  # fail fast on an unknown role
    return role


def _synthesizer(
    client: LLMClient, settings: Settings, *, role: str | None, prompt_version: int | None
) -> Synthesizer:
    """The shared synthesis step; ``role`` swaps the model tier (e.g. ``mid`` for E5)."""
    if role is not None:
        client.settings.role(role)  # fail fast on an unknown role
    return Synthesizer(
        client,
        as_of=settings.sql.as_of,
        prompt_version=prompt_version or settings.arms.synthesis.prompt_version,
        role=role or SYNTHESIS_ROLE,
    )


class PerUserSQL:
    """Text-to-SQL retrievers per user, safe to call from several threads.

    Building a :class:`~cardpilot.retrieval.sql.SQLRetriever` reads the warehouse to render the
    schema card (on the shared connection, which must not be used concurrently), so it happens
    once, under a lock. Every user then gets a shallow copy with its own ``user_id``: the
    retriever's only per-user state; the system prompt, schema spec, scopes and warehouse
    (which runs each query on its own cursor) are shared read-only. ``role`` is the LLM role for
    query generation (None: ``query_gen``).
    """

    def __init__(self, client: LLMClient, settings: Settings, *, role: str | None = None) -> None:
        self.client = client
        self.settings = settings
        self.role = role or SQL_ROLE
        self._lock = threading.Lock()
        self._template: SQLRetriever | None = None

    def __call__(self, user_id: str) -> SQLRetriever:
        if not USER_ID.fullmatch(user_id):
            raise ValueError(f"invalid user id {user_id!r}")
        with self._lock:
            if self._template is None:
                self._template = SQLRetriever(
                    self.client, user_id, settings=self.settings.sql, role=self.role
                )
            template = self._template
        if template.user_id == user_id:
            return template
        clone = copy.copy(template)
        clone.user_id = user_id
        return clone


class VectorOnlyPipeline:
    """A1: vector-only RAG."""

    arm = "A1"

    def __init__(self, retriever: VectorSearcher, synthesizer: Synthesizer) -> None:
        self.retriever = retriever
        self.synthesizer = synthesizer
        # The encoders (Hugging Face tokenizers, lazily loaded weights) are not safe to call from
        # several threads at once, so searches are serialised; synthesis calls still overlap.
        # The lock is the process-wide model lock, shared with every other arm in the process.
        # The recorded retrieval latency covers the search itself, not the wait for the lock.
        self._search_lock = MODEL_LOCK

    @property
    def cli_version(self) -> str:
        return self.synthesizer.client.cli_version

    def warmup(self) -> None:
        """Load the encoders and the reranker with one throwaway search (no LLM call).

        Models load lazily on first use (30–50 s), which would otherwise land in the first timed
        question's retrieval latency and skew p95 in every experiment.
        """
        with self._search_lock:
            self.retriever.search("warm-up")

    @classmethod
    def from_settings(
        cls,
        client: LLMClient,
        settings: Settings | None = None,
        *,
        config: VectorConfig | None = None,
        synthesis_role: str | None = None,
        prompt_version: int | None = None,
    ) -> VectorOnlyPipeline:
        from cardpilot.retrieval.vector import VectorRetriever

        settings = settings or get_settings()
        config = config or vector_config(settings.arms.a1.vector)
        return cls(
            VectorRetriever.from_settings(config),
            _synthesizer(client, settings, role=synthesis_role, prompt_version=prompt_version),
        )

    def run(self, question: str, *, user_id: str | None = None) -> PipelineResult:
        started = time.perf_counter()
        text, redact_event = redact_question(question)
        trace: list[dict[str, Any]] = [redact_event]

        with self._search_lock:
            result = self.retriever.search(text)
        trace.append(
            {
                "step": "vector_search",
                "config": result.config.label,
                "k": result.config.k,
                "hits": [
                    {"id": h.evidence_id, "rank": h.rank, "score": round(h.score, 4)}
                    for h in result.hits
                ],
                "encode_ms": round(result.encode_ms, 1),
                "search_ms": round(result.search_ms, 1),
                "rerank_ms": round(result.rerank_ms, 1),
            }
        )
        synthesis = self.synthesizer.synthesize(text, vector_blocks(result))
        trace.extend(synthesis.trace)
        return PipelineResult(
            answer=synthesis.answer,
            route=None,
            evidence_ids=result.evidence_ids,
            llm_calls=synthesis.llm_calls,
            tokens=synthesis.tokens,
            notional_usd=synthesis.notional_usd,
            latency_ms=Latency(
                retrieval=result.retrieval_ms, llm=synthesis.llm_ms, total=_ms(started)
            ),
            trace=trace,
        )


class SQLOnlyPipeline:
    """A3: text-to-SQL over the asking user's account data, then synthesis."""

    arm = "A3"

    def __init__(
        self,
        sql_for_user: SQLFactory,
        synthesizer: Synthesizer,
        *,
        max_rows: int = 50,
        abstain_on_empty: bool = False,
    ) -> None:
        self.sql_for_user = sql_for_user
        self.synthesizer = synthesizer
        self.max_rows = max_rows
        self.abstain_on_empty = abstain_on_empty

    @property
    def cli_version(self) -> str:
        return self.synthesizer.client.cli_version

    @classmethod
    def from_settings(
        cls,
        client: LLMClient,
        settings: Settings | None = None,
        *,
        max_rows: int | None = None,
        abstain_on_empty: bool | None = None,
        synthesis_role: str | None = None,
        prompt_version: int | None = None,
        query_role: str | None = None,
    ) -> SQLOnlyPipeline:
        settings = settings or get_settings()
        a3 = settings.arms.a3
        return cls(
            PerUserSQL(client, settings, role=query_role),
            _synthesizer(client, settings, role=synthesis_role, prompt_version=prompt_version),
            max_rows=a3.max_rows if max_rows is None else max_rows,
            abstain_on_empty=a3.abstain_on_empty if abstain_on_empty is None else abstain_on_empty,
        )

    def run(self, question: str, *, user_id: str | None = None) -> PipelineResult:
        started = time.perf_counter()
        text, redact_event = redact_question(question)
        trace: list[dict[str, Any]] = [redact_event]

        if user_id is None or not USER_ID.fullmatch(user_id):
            reason = "no user" if user_id is None else "invalid user id"
            trace.append({"step": "abstain", "reason": reason})
            return PipelineResult(
                answer=Answer.abstain(NO_USER_ANSWER),
                latency_ms=Latency(total=_ms(started)),
                trace=trace,
            )

        sql = self.sql_for_user(user_id).ask(text)
        sql_tokens = Tokens.model_validate(sql.tokens)
        trace.append(
            {
                "step": "sql",
                "sql": sql.sql,
                "explanation": sql.explanation,
                "attempts": [a.model_dump() for a in sql.attempts],
                "retried": sql.retried,
                "row_count": sql.row_count,
                "truncated": sql.truncated,
                "evidence_ids": len(sql.evidence_ids),
                "error": sql.error,
                "llm_calls": sql.llm_calls,
                "cache_hits": sql.cache_hits,
                "tokens": sql_tokens.model_dump(by_alias=True),
                "notional_usd": sql.notional_usd,
                "llm_ms": round(sql.llm_ms, 1),
                "exec_ms": round(sql.exec_ms, 1),
            }
        )

        def finish(
            answer: Answer,
            evidence_ids: list[str],
            *,
            llm_calls: int = 0,
            tokens: Tokens | None = None,
            notional: float = 0.0,
            llm_ms: float = 0.0,
        ) -> PipelineResult:
            return PipelineResult(
                answer=answer,
                route=None,
                evidence_ids=evidence_ids,
                llm_calls=sql.llm_calls + llm_calls,
                tokens=add_tokens(sql_tokens, tokens or Tokens()),
                notional_usd=sql.notional_usd + notional,
                latency_ms=Latency(
                    retrieval=sql.exec_ms, llm=sql.llm_ms + llm_ms, total=_ms(started)
                ),
                trace=trace,
            )

        if sql.error is not None:
            declined = bool(sql.attempts) and sql.attempts[-1].stage == "declined"
            trace.append(
                {"step": "abstain", "reason": "sql declined" if declined else "sql failed"}
            )
            return finish(
                Answer.abstain(SQL_DECLINED_ANSWER if declined else SQL_FAILED_ANSWER), []
            )
        if sql.row_count == 0 and self.abstain_on_empty:
            trace.append({"step": "abstain", "reason": "sql returned no rows"})
            return finish(Answer.abstain(SQL_EMPTY_ANSWER), [])

        blocks, evidence_ids = sql_blocks(sql, max_rows=self.max_rows)
        synthesis = self.synthesizer.synthesize(text, blocks, allowed_ids=evidence_ids)
        trace.extend(synthesis.trace)
        return finish(
            synthesis.answer,
            evidence_ids,
            llm_calls=synthesis.llm_calls,
            tokens=synthesis.tokens,
            notional=synthesis.notional_usd,
            llm_ms=synthesis.llm_ms,
        )


class GraphOnlyPipeline:
    """A2: graph retrieval (templates / Text2Cypher / both), then synthesis."""

    arm = "A2"

    def __init__(
        self,
        graph: GraphAsker,
        synthesizer: Synthesizer,
        *,
        mode: str | None = None,
        max_rows: int = 30,
        abstain_on_empty: bool = False,
    ) -> None:
        self.retrievers = StoreRetrievers(
            vector=None,
            graph=graph,
            sql_for_user=None,
            caps=EvidenceCaps(graph=max_rows),
            graph_mode=mode,
        )
        self.synthesizer = synthesizer
        self.mode = mode
        self.max_rows = max_rows
        self.abstain_on_empty = abstain_on_empty

    @property
    def cli_version(self) -> str:
        return self.synthesizer.client.cli_version

    def run(self, question: str, *, user_id: str | None = None) -> PipelineResult:
        started = time.perf_counter()
        text, redact_event = redact_question(question)
        outcome = self.retrievers.graph(text)
        trace: list[dict[str, Any]] = [redact_event, outcome.event]

        def finish(
            answer: Answer,
            evidence_ids: list[str],
            *,
            llm_calls: int = 0,
            tokens: Tokens | None = None,
            notional: float = 0.0,
            llm_ms: float = 0.0,
        ) -> PipelineResult:
            return PipelineResult(
                answer=answer,
                route=None,
                evidence_ids=evidence_ids,
                llm_calls=outcome.llm_calls + llm_calls,
                tokens=add_tokens(outcome.tokens, tokens or Tokens()),
                notional_usd=outcome.notional_usd + notional,
                latency_ms=Latency(
                    retrieval=outcome.retrieval_ms,
                    llm=outcome.llm_ms + llm_ms,
                    total=_ms(started),
                ),
                trace=trace,
            )

        if outcome.status in ("declined", "error"):
            declined = outcome.status == "declined"
            trace.append(
                {"step": "abstain", "reason": "graph declined" if declined else "graph failed"}
            )
            return finish(
                Answer.abstain(GRAPH_DECLINED_ANSWER if declined else GRAPH_FAILED_ANSWER), []
            )
        if outcome.status == "empty" and self.abstain_on_empty:
            trace.append({"step": "abstain", "reason": "graph returned no rows"})
            return finish(Answer.abstain(GRAPH_EMPTY_ANSWER), [])

        synthesis = self.synthesizer.synthesize(
            text, outcome.blocks, allowed_ids=outcome.evidence_ids
        )
        trace.extend(synthesis.trace)
        return finish(
            synthesis.answer,
            outcome.evidence_ids,
            llm_calls=synthesis.llm_calls,
            tokens=synthesis.tokens,
            notional=synthesis.notional_usd,
            llm_ms=synthesis.llm_ms,
        )


class AllStoresPipeline:
    """A4: every store for the full question, in parallel; evidence concatenated; one synthesis."""

    arm = "A4"

    def __init__(self, retrievers: StoreRetrievers, synthesizer: Synthesizer) -> None:
        self.retrievers = retrievers
        self.synthesizer = synthesizer

    @property
    def cli_version(self) -> str:
        return self.synthesizer.client.cli_version

    def warmup(self) -> None:
        """Load the retrieval models before the first timed question (no LLM call)."""
        self.retrievers.warmup()

    def run(self, question: str, *, user_id: str | None = None) -> PipelineResult:
        started = time.perf_counter()
        text, redact_event = redact_question(question)
        stores: list[Store] = [s for s in STORES if self.retrievers.available(s, user_id)]
        with ThreadPoolExecutor(max_workers=max(1, len(stores))) as pool:
            futures = [
                pool.submit(self.retrievers.run, store, text, user_id=user_id) for store in stores
            ]
            outcomes = [future.result() for future in futures]
        trace: list[dict[str, Any]] = [redact_event, *(o.event for o in outcomes)]
        blocks, evidence_ids = merge_evidence(outcomes)
        synthesis = self.synthesizer.synthesize(text, blocks, allowed_ids=evidence_ids)
        trace.extend(synthesis.trace)
        usage = store_usage(outcomes).add(
            synthesis.llm_calls, synthesis.tokens, synthesis.notional_usd
        )
        retrieval_ms, store_llm_ms = critical_path_ms(outcomes)
        return PipelineResult(
            answer=synthesis.answer,
            route=None,
            evidence_ids=evidence_ids,
            llm_calls=usage.llm_calls,
            tokens=usage.tokens,
            notional_usd=usage.notional_usd,
            latency_ms=Latency(
                retrieval=retrieval_ms, llm=store_llm_ms + synthesis.llm_ms, total=_ms(started)
            ),
            trace=trace,
        )


# ---------------------------------------------------------------------------------------------
# Shared, process-wide pieces (built once per process, whichever arms ask for them)
# ---------------------------------------------------------------------------------------------

_SHARED_LOCK = threading.Lock()
_SHARED: dict[tuple[Any, ...], Any] = {}


def _shared(key: tuple[Any, ...], build: Any) -> Any:
    with _SHARED_LOCK:
        if key not in _SHARED:
            _SHARED[key] = build()
        return _SHARED[key]


class LockedLinker:
    """The entity linker behind :data:`MODEL_LOCK` when its embedding fallback may run."""

    def __init__(self, linker: Any) -> None:
        self.linker = linker

    def link(self, text: str, *, use_embedding: bool = True) -> list[Any]:
        if use_embedding:
            with MODEL_LOCK:
                return list(self.linker.link(text, use_embedding=True))
        return list(self.linker.link(text, use_embedding=False))


def shared_linker(*, embedding: bool) -> LockedLinker:
    """One entity linker per process (dictionary only, or with the bge-base fallback)."""

    def build() -> LockedLinker:
        from cardpilot.kg.link import EntityLinker

        if embedding:
            return LockedLinker(EntityLinker.from_project())
        return LockedLinker(EntityLinker.from_project(encoder_factory=None))

    linker: LockedLinker = _shared(("linker", embedding), build)
    return linker


def build_graph_retriever(
    client: LLMClient, settings: Settings, *, role: str | None = None
) -> GraphRetriever:
    """A graph retriever on the shared Neo4j driver, vocabulary and linker, prompts prebuilt;
    ``role`` is the LLM role for template selection and Text2Cypher (None: ``query_gen``)."""
    from cardpilot.retrieval.graph import ROLE as GRAPH_ROLE
    from cardpilot.retrieval.graph import GraphRetriever, Neo4jExecutor
    from cardpilot.stores.neo4j import get_driver

    kg = settings.kg

    def driver() -> Any:
        drv = get_driver(kg)
        drv.verify_connectivity()
        atexit.register(drv.close)
        return drv

    executor = Neo4jExecutor(_shared(("neo4j", kg.uri, kg.user, kg.database), driver), kg)

    def vocabulary() -> Any:
        from cardpilot.kg.templates import load_vocabulary

        return load_vocabulary(executor.query)

    retriever = GraphRetriever(
        client,
        settings=settings.graph,
        executor=executor,
        vocabulary=_shared(("vocab", kg.uri, kg.database), vocabulary),
        linker=shared_linker(embedding=settings.graph.link_embedding),
        role=role or GRAPH_ROLE,
    )
    # Lazy builds are thread-safe; building now keeps the schema-card read out of timed questions.
    retriever.prepare()
    return retriever


def _vector_retriever(settings: Settings, overrides: Mapping[str, Any] | None) -> VectorSearcher:
    from cardpilot.retrieval.vector import VectorRetriever

    base = settings.arms.a1.vector.model_dump()
    base.update({k: v for k, v in (overrides or {}).items() if v is not None})
    retriever: VectorSearcher = VectorRetriever.from_settings(VectorConfig(**base))
    return retriever


def build_pipeline(
    arm: str, client: LLMClient, settings: Settings | None = None, **overrides: Any
) -> Pipeline:
    """The configured pipeline for ``arm`` (A1-A8), on ``client``, with models warmed up;
    ``overrides`` go to the arm's factory (e.g. ``golden=`` for A8)."""
    key = arm.strip().upper()
    factories: dict[str, Any] = {
        "A1": make_a1,
        "A2": make_a2,
        "A3": make_a3,
        "A4": make_a4,
        "A5": make_a5,
        "A6": make_a6,
        "A7": make_a7,
        "A8": make_a8,
    }
    if key not in factories:
        raise ValueError(
            f"unknown or not yet implemented arm {arm!r}; available: {', '.join(ARMS)}"
        )
    pipeline: Pipeline = factories[key](client=client, settings=settings, **overrides)
    return pipeline


def _client(arm: str) -> LLMClient:
    settings = get_settings()
    return LLMClient(settings.llm, run_id=f"{arm.lower()}-{time.strftime('%Y%m%d-%H%M%S')}")


def make_a1(
    *,
    strategy: str | None = None,
    embedder: str | None = None,
    mode: str | None = None,
    rerank: bool | None = None,
    k: int | None = None,
    candidate_pool: int | None = None,
    model: str | None = None,
    prompt_version: int | None = None,
    warmup: bool = True,
    client: LLMClient | None = None,
    settings: Settings | None = None,
) -> VectorOnlyPipeline:
    """Runner factory for A1. Unset arguments come from ``arms.a1.vector`` in the settings;
    ``model`` names an ``llm.roles`` entry to use for synthesis instead of ``synthesis``.
    ``warmup`` loads the retrieval models before the first timed question (the runner calls the
    factory once per run, before timing anything)."""
    settings = settings or get_settings()
    given = {
        "strategy": strategy,
        "embedder": embedder,
        "mode": mode,
        "rerank": rerank,
        "k": k,
        "candidate_pool": candidate_pool,
    }
    base = settings.arms.a1.vector.model_dump()
    base.update({key: value for key, value in given.items() if value is not None})
    pipeline = VectorOnlyPipeline.from_settings(
        client or _client("A1"),
        settings,
        config=VectorConfig(**base),
        synthesis_role=model,
        prompt_version=prompt_version,
    )
    if warmup:
        pipeline.warmup()
    return pipeline


def make_a3(
    *,
    max_rows: int | None = None,
    abstain_on_empty: bool | None = None,
    model: str | None = None,
    query_model: str | None = None,
    prompt_version: int | None = None,
    client: LLMClient | None = None,
    settings: Settings | None = None,
) -> SQLOnlyPipeline:
    """Runner factory for A3. Unset arguments come from ``arms.a3``. ``model`` names an
    ``llm.roles`` entry (e.g. ``mid``, ``cheap`` for E5) used for every LLM call of the arm:
    text-to-SQL and synthesis. ``query_model`` overrides the text-to-SQL role alone."""
    settings = settings or get_settings()
    client = client or _client("A3")
    return SQLOnlyPipeline.from_settings(
        client,
        settings,
        max_rows=max_rows,
        abstain_on_empty=abstain_on_empty,
        synthesis_role=model,
        prompt_version=prompt_version,
        query_role=_query_role(client, model, query_model),
    )


def make_a2(
    *,
    mode: str | None = None,
    max_rows: int | None = None,
    abstain_on_empty: bool | None = None,
    model: str | None = None,
    query_model: str | None = None,
    prompt_version: int | None = None,
    client: LLMClient | None = None,
    settings: Settings | None = None,
) -> GraphOnlyPipeline:
    """Runner factory for A2. Unset arguments come from ``arms.a2`` (``mode`` falls back to
    ``graph.mode``). ``model`` names an ``llm.roles`` entry (e.g. ``mid``, ``cheap`` for E5)
    used for every LLM call of the arm: template selection / Text2Cypher and synthesis.
    ``query_model`` overrides the Cypher-generation role alone."""
    settings = settings or get_settings()
    a2 = settings.arms.a2
    if mode is not None and mode not in ("templates", "text2cypher", "both"):
        raise ValueError(f"graph mode must be templates, text2cypher or both, not {mode!r}")
    client = client or _client("A2")
    return GraphOnlyPipeline(
        build_graph_retriever(client, settings, role=_query_role(client, model, query_model)),
        _synthesizer(client, settings, role=model, prompt_version=prompt_version),
        mode=mode or a2.mode or settings.graph.mode,
        max_rows=a2.max_rows if max_rows is None else max_rows,
        abstain_on_empty=a2.abstain_on_empty if abstain_on_empty is None else abstain_on_empty,
    )


def _store_retrievers(
    client: LLMClient,
    settings: Settings,
    *,
    evidence_cap: int,
    graph_mode: str | None,
    vector: Mapping[str, Any] | None,
    weak_vector_score: float | None = None,
    query_role: str | None = None,
) -> StoreRetrievers:
    """The three store retrievers; ``query_role`` is the LLM role for SQL and Cypher generation
    (None: ``query_gen``)."""
    if graph_mode is not None and graph_mode not in ("templates", "text2cypher", "both"):
        raise ValueError(f"graph mode must be templates, text2cypher or both, not {graph_mode!r}")
    vector_retriever = _vector_retriever(settings, vector)
    k = int(getattr(getattr(vector_retriever, "config", None), "k", evidence_cap))
    return StoreRetrievers(
        vector=vector_retriever,
        # role only when set: keeps two-argument stand-ins for build_graph_retriever working.
        graph=build_graph_retriever(
            client, settings, **({"role": query_role} if query_role else {})
        ),
        sql_for_user=PerUserSQL(client, settings, role=query_role),
        caps=EvidenceCaps(
            vector=min(evidence_cap, k),
            graph=min(evidence_cap, settings.arms.a2.max_rows),
            sql=min(evidence_cap, settings.arms.a3.max_rows),
        ),
        graph_mode=graph_mode or settings.arms.a2.mode or settings.graph.mode,
        weak_vector_score=weak_vector_score,
    )


def make_a4(
    *,
    evidence_cap: int | None = None,
    graph_mode: str | None = None,
    vector: Mapping[str, Any] | None = None,
    model: str | None = None,
    query_model: str | None = None,
    prompt_version: int | None = None,
    warmup: bool = True,
    client: LLMClient | None = None,
    settings: Settings | None = None,
) -> AllStoresPipeline:
    """Runner factory for A4. ``vector`` overrides fields of ``arms.a1.vector`` (e.g.
    ``{k: 8}``); the graph and SQL steps are configured as for A2 and A3; at most
    ``evidence_cap`` passages / rows per store reach synthesis. ``model`` names an
    ``llm.roles`` entry used for every LLM call (SQL and Cypher generation, synthesis);
    ``query_model`` overrides the SQL / Cypher generation role alone."""
    settings = settings or get_settings()
    client = client or _client("A4")
    pipeline = AllStoresPipeline(
        _store_retrievers(
            client,
            settings,
            evidence_cap=evidence_cap or settings.arms.a4.evidence_cap,
            graph_mode=graph_mode,
            vector=vector,
            query_role=_query_role(client, model, query_model),
        ),
        _synthesizer(client, settings, role=model, prompt_version=prompt_version),
    )
    if warmup:
        pipeline.warmup()
    return pipeline


def _routed(
    arm: str,
    router: Router,
    client: LLMClient,
    settings: Settings,
    *,
    evidence_cap: int | None,
    retry: bool | None,
    weak_vector_score: float | None,
    graph_mode: str | None,
    vector: Mapping[str, Any] | None,
    model: str | None,
    prompt_version: int | None,
    warmup: bool,
    retrievers: StoreRetrievers | None = None,
    query_model: str | None = None,
) -> RoutedPipeline:
    routed = settings.arms.routed
    pipeline = RoutedPipeline(
        arm,
        router,
        retrievers
        or _store_retrievers(
            client,
            settings,
            evidence_cap=evidence_cap or routed.evidence_cap,
            graph_mode=graph_mode,
            vector=vector,
            weak_vector_score=(
                routed.weak_vector_score if weak_vector_score is None else weak_vector_score
            ),
            query_role=_query_role(client, model, query_model),
        ),
        _synthesizer(client, settings, role=model, prompt_version=prompt_version),
        retry=routed.retry if retry is None else retry,
    )
    if warmup:
        pipeline.warmup()
    return pipeline


def make_a5(
    *,
    router_model: str | None = None,
    router_prompt_version: int | None = None,
    model: str | None = None,
    query_model: str | None = None,
    prompt_version: int | None = None,
    evidence_cap: int | None = None,
    retry: bool | None = None,
    weak_vector_score: float | None = None,
    graph_mode: str | None = None,
    vector: Mapping[str, Any] | None = None,
    warmup: bool = True,
    client: LLMClient | None = None,
    settings: Settings | None = None,
) -> RoutedPipeline:
    """Runner factory for A5 (LLM router). ``model`` names an ``llm.roles`` entry (e.g. ``mid``,
    ``cheap`` for the E5 tier arms) used for every LLM call of the arm: routing, SQL and Cypher
    generation, synthesis. ``router_model`` and ``query_model`` override the routing and the
    SQL / Cypher generation roles alone."""
    from cardpilot.router.llm import ROLE as ROUTER_ROLE
    from cardpilot.router.llm import LLMRouter

    settings = settings or get_settings()
    client = client or _client("A5")
    router = LLMRouter.from_project(
        client,
        as_of=settings.sql.as_of,
        prompt_version=router_prompt_version or settings.arms.routed.router_prompt_version,
        role=router_model or model or ROUTER_ROLE,
    )
    return _routed(
        "A5",
        router,
        client,
        settings,
        evidence_cap=evidence_cap,
        retry=retry,
        weak_vector_score=weak_vector_score,
        graph_mode=graph_mode,
        vector=vector,
        model=model,
        query_model=query_model,
        prompt_version=prompt_version,
        warmup=warmup,
    )


def make_a6(
    *,
    model_path: str | Path | None = None,
    threshold: float | None = None,
    model: str | None = None,
    query_model: str | None = None,
    prompt_version: int | None = None,
    evidence_cap: int | None = None,
    retry: bool | None = None,
    weak_vector_score: float | None = None,
    graph_mode: str | None = None,
    vector: Mapping[str, Any] | None = None,
    warmup: bool = True,
    client: LLMClient | None = None,
    settings: Settings | None = None,
) -> RoutedPipeline:
    """Runner factory for A6 (learned router). Fails with a clear message when no trained model
    exists at ``model_path`` (default ``arms.routed.learned_model``; trained on the
    router-train split). ``model`` / ``query_model`` as for A5 (the router itself makes no
    LLM call)."""
    from cardpilot.retrieval.embed import get_embedder
    from cardpilot.router.learned import LearnedRouter, LearnedRouterNotTrainedError

    settings = settings or get_settings()
    path = resolve_path(Path(model_path or settings.arms.routed.learned_model))
    if not path.exists():  # before loading any model or opening any store
        raise LearnedRouterNotTrainedError(
            f"arm A6 needs a trained learned-router model, and {path} does not exist. Train it on "
            "the router-train split (LearnedRouter(...).fit(...).save(path)) "
            "or pass model_path=..."
        )
    client = client or _client("A6")
    embedder = settings.arms.a1.vector.embedder
    router = LearnedRouter.load(
        path,
        get_embedder(embedder),
        threshold=threshold if threshold is not None else settings.arms.routed.learned_threshold,
    )
    return _routed(
        "A6",
        router,
        client,
        settings,
        evidence_cap=evidence_cap,
        retry=retry,
        weak_vector_score=weak_vector_score,
        graph_mode=graph_mode,
        vector=vector,
        model=model,
        query_model=query_model,
        prompt_version=prompt_version,
        warmup=warmup,
    )


def make_a7(
    *,
    model: str | None = None,
    query_model: str | None = None,
    prompt_version: int | None = None,
    evidence_cap: int | None = None,
    retry: bool | None = None,
    weak_vector_score: float | None = None,
    graph_mode: str | None = None,
    vector: Mapping[str, Any] | None = None,
    warmup: bool = True,
    client: LLMClient | None = None,
    settings: Settings | None = None,
) -> RoutedPipeline:
    """Runner factory for A7 (keyword-rules router over the shared entity linker). ``model`` /
    ``query_model`` as for A5 (the router itself makes no LLM call)."""
    from cardpilot.router.rules import KeywordRouter

    settings = settings or get_settings()
    client = client or _client("A7")
    router = KeywordRouter(shared_linker(embedding=False), as_of=settings.sql.as_of)
    return _routed(
        "A7",
        router,
        client,
        settings,
        evidence_cap=evidence_cap,
        retry=retry,
        weak_vector_score=weak_vector_score,
        graph_mode=graph_mode,
        vector=vector,
        model=model,
        query_model=query_model,
        prompt_version=prompt_version,
        warmup=warmup,
    )


def make_a8(
    *,
    golden: str | Path | None = None,
    model: str | None = None,
    query_model: str | None = None,
    prompt_version: int | None = None,
    evidence_cap: int | None = None,
    retry: bool | None = None,
    weak_vector_score: float | None = None,
    graph_mode: str | None = None,
    vector: Mapping[str, Any] | None = None,
    warmup: bool = True,
    client: LLMClient | None = None,
    settings: Settings | None = None,
) -> RoutedPipeline:
    """Runner factory for A8 (oracle router). ``golden`` is the golden JSONL whose gold stores
    route each question (default ``arms.routed.oracle_golden``, the frozen v1 set). The runner
    does not pass the experiment's golden path to factories, so an experiment on another
    golden file must set ``overrides: {golden: <path>}``. ``model`` / ``query_model`` as for
    A5 (the router itself makes no LLM call)."""
    from cardpilot.router.oracle import OracleRouter

    settings = settings or get_settings()
    router = OracleRouter.from_golden(golden or settings.arms.routed.oracle_golden)
    client = client or _client("A8")
    return _routed(
        "A8",
        router,
        client,
        settings,
        evidence_cap=evidence_cap,
        retry=retry,
        weak_vector_score=weak_vector_score,
        graph_mode=graph_mode,
        vector=vector,
        model=model,
        query_model=query_model,
        prompt_version=prompt_version,
        warmup=warmup,
    )


__all__ = [
    "ARMS",
    "GRAPH_DECLINED_ANSWER",
    "GRAPH_EMPTY_ANSWER",
    "GRAPH_FAILED_ANSWER",
    "NO_USER_ANSWER",
    "ROW_KEY_ORDER",
    "SQL_DECLINED_ANSWER",
    "SQL_EMPTY_ANSWER",
    "SQL_FAILED_ANSWER",
    "AllStoresPipeline",
    "GraphOnlyPipeline",
    "LockedLinker",
    "PerUserSQL",
    "RoutedPipeline",
    "SQLAsker",
    "SQLFactory",
    "SQLOnlyPipeline",
    "VectorOnlyPipeline",
    "VectorSearcher",
    "build_graph_retriever",
    "build_pipeline",
    "chunk_block",
    "graph_blocks",
    "make_a1",
    "make_a2",
    "make_a3",
    "make_a4",
    "make_a5",
    "make_a6",
    "make_a7",
    "make_a8",
    "query_evidence_id",
    "redact_question",
    "shared_linker",
    "sql_blocks",
    "vector_blocks",
    "vector_config",
]


# ---------------------------------------------------------------------------------------------
# A9: the ReAct agent (cardpilot.agent.react)
# ---------------------------------------------------------------------------------------------


def make_a9(
    *,
    max_steps: int | None = None,
    agent_model: str | None = None,
    agent_prompt_version: int | None = None,
    model: str | None = None,
    query_model: str | None = None,
    prompt_version: int | None = None,
    evidence_cap: int | None = None,
    weak_vector_score: float | None = None,
    graph_mode: str | None = None,
    vector: Mapping[str, Any] | None = None,
    warmup: bool = True,
    client: LLMClient | None = None,
    settings: Settings | None = None,
) -> ReActPipeline:
    """Runner factory for A9 (ReAct agent). Unset arguments come from ``arms.a9``; the tools
    are the store retrievers of A5-A8 (vector as ``arms.a1.vector`` with ``vector`` overrides,
    graph as A2, SQL as A3). ``model`` names an ``llm.roles`` entry that swaps every LLM role of
    the arm, as for A2-A8: the decide steps, SQL and Cypher generation, and synthesis.
    ``agent_model`` overrides the decide steps alone, ``query_model`` the SQL / Cypher generation
    alone. ``prompt_version`` is the synthesis prompt, ``agent_prompt_version`` the react_*
    prompts."""
    from cardpilot.agent.react import ROLE as AGENT_ROLE
    from cardpilot.agent.react import ObservationBudget, ReActPipeline
    from cardpilot.router.llm import load_inventory

    settings = settings or get_settings()
    a9 = settings.arms.a9
    client = client or _client("A9")
    cards, documents = load_inventory()
    pipeline = ReActPipeline(
        client,
        _store_retrievers(
            client,
            settings,
            evidence_cap=evidence_cap or a9.evidence_cap,
            graph_mode=graph_mode,
            vector=vector,
            weak_vector_score=(
                settings.arms.routed.weak_vector_score
                if weak_vector_score is None
                else weak_vector_score
            ),
            query_role=_query_role(client, model, query_model),
        ),
        _synthesizer(client, settings, role=model, prompt_version=prompt_version),
        as_of=settings.sql.as_of,
        cards=cards,
        documents=documents,
        max_steps=a9.max_steps if max_steps is None else max_steps,
        role=agent_model or model or AGENT_ROLE,
        prompt_version=agent_prompt_version or a9.prompt_version,
        budget=ObservationBudget(
            block_chars=a9.block_chars,
            step_chars=a9.step_chars,
            total_chars=a9.observation_chars,
        ),
    )
    if warmup:
        pipeline.warmup()
    return pipeline


__all__ += ["make_a9"]
