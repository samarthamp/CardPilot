"""Evidence for answer synthesis: per-store retrieval and deterministic ``DataBlock`` rendering.

Every arm renders what it retrieved with the functions here, so the same evidence produces the
same blocks (byte for byte) whichever arm retrieved it, and identical synthesis requests share
one cache entry:

* :func:`vector_blocks` / :func:`chunk_block`: one block per passage (``chunk:<chunk_id>``).
* :func:`sql_blocks`: one query block (``sql:query:<hash>``) plus one block per keyed record
  (``sql:<table>:<id>``).
* :func:`graph_blocks`: one query block (``kg:Query:<hash>``: the template and parameters, or the
  generated Cypher, what it finds and the result size; rows naming no graph node are tabulated
  in it) plus one block per row group keyed by the most specific graph node the row names
  (``kg:RewardRule:…`` / ``kg:Fee:…`` before ``kg:Clause:…`` before ``kg:Card:…``, see
  :data:`GRAPH_LABEL_PRIORITY`). Clause rows keep their text and list the ``chunk:`` ids of the
  passages holding it, so an answer can cite the text itself.

:class:`StoreRetrievers` runs one store for one (sub-)question and returns a
:class:`StoreOutcome`: the blocks, the evidence ids, a status for the grade step (``ok``,
``empty``, ``weak``, ``declined``, ``error``, ``unavailable``), the sub-call costs and a trace
event. The multi-store arms (A4 and the routed workflow A5-A8) are built on it.

Thread safety: local models (the embedders, the reranker, the entity linker's embedding
fallback) are not safe to call from several threads, and the process-wide encoders are shared
between arms (``cardpilot.retrieval.embed`` caches one instance per model). Every use of them goes
through :data:`MODEL_LOCK`, one process-wide lock, so two arms run by the same experiment runner
never use one model at once. LLM sub-calls (text-to-SQL, Cypher generation) and database
queries run outside it.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from typing import Any, Final, Literal, Protocol

from pydantic import BaseModel, Field

from cardpilot.agent.state import CHUNK_ID, STORES, Store
from cardpilot.agent.synthesis import add_tokens
from cardpilot.evaluation.schema import Tokens
from cardpilot.guardrails.wrap import DataBlock
from cardpilot.retrieval.sql import PRIMARY_KEYS, USER_ID, SQLResult, evidence_ids_for
from cardpilot.retrieval.vector import VectorHit, VectorResult

# One lock for every local-model call in the process (see the module docstring).
MODEL_LOCK: Final = threading.RLock()

# Which primary key names a SQL result row, most specific first (a transaction row that also
# carries its merchant_id is cited as the transaction).
ROW_KEY_ORDER: Final = (
    "line_id",
    "txn_id",
    "payment_id",
    "statement_id",
    "user_card_id",
    "merchant_id",
    "card_id",
)

# Which graph node a result row is cited by, most specific first: a fact (reward rule, fee,
# term, benefit) before the clause, merchant or card it belongs to. Labels not listed come last.
GRAPH_LABEL_PRIORITY: Final = (
    "RewardRule",
    "Fee",
    "Term",
    "Benefit",
    "Clause",
    "Merchant",
    "Card",
    "Regulation",
    "Issuer",
    "Network",
    "Category",
    "Topic",
)

Status = Literal["ok", "empty", "weak", "declined", "error", "unavailable"]


# ---------------------------------------------------------------------------------------------
# Vector
# ---------------------------------------------------------------------------------------------


def _pages(payload: Mapping[str, Any]) -> str | None:
    start, end = payload.get("page_start"), payload.get("page_end")
    if start is None:
        return None
    return f"page {start}" if end in (None, start) else f"pages {start}-{end}"


def chunk_block(hit: VectorHit) -> DataBlock:
    """One passage: a metadata line (document, type, issuer, cards, pages, section) + its text."""
    payload = hit.payload
    parts = [f"document: {payload.get('source_id') or hit.chunk_id.split(':', 1)[0]}"]
    if payload.get("kind"):
        parts.append(f"type: {payload['kind']}")
    if payload.get("issuer"):
        parts.append(f"issuer: {payload['issuer']}")
    cards = payload.get("cards") or []
    if cards:
        parts.append("cards: " + ", ".join(str(c) for c in cards))
    if pages := _pages(payload):
        parts.append(pages)
    if payload.get("section"):
        parts.append(f"section: {payload['section']}")
    if payload.get("effective_from"):
        parts.append(f"effective from: {payload['effective_from']}")
    return DataBlock(source=hit.evidence_id, content=" | ".join(parts) + "\n" + hit.text.strip())


def vector_blocks(result: VectorResult, *, max_hits: int | None = None) -> list[DataBlock]:
    hits = result.hits if max_hits is None else result.hits[:max_hits]
    return [chunk_block(hit) for hit in hits]


# ---------------------------------------------------------------------------------------------
# SQL
# ---------------------------------------------------------------------------------------------


def _cell(value: Any) -> str:
    return "null" if value is None else str(value)


def _row_key(row: Mapping[str, Any], columns: Sequence[str]) -> str | None:
    """The evidence id a result row is cited by, or None if it has no primary-key value."""
    present = set(columns)
    for column in ROW_KEY_ORDER:
        if column in present and row.get(column) is not None:
            return f"sql:{PRIMARY_KEYS[column]}:{row[column]}"
    return None


def query_evidence_id(result: SQLResult) -> str:
    """``sql:query:<hash>`` for the validated query and user (as :func:`evidence_ids_for`)."""
    return evidence_ids_for([], [], result.sql, result.user_id)[0]


def sql_blocks(result: SQLResult, *, max_rows: int) -> tuple[list[DataBlock], list[str]]:
    """Blocks for a successful SQL result, and its evidence ids in rank order.

    The first block (``sql:query:<hash>``) holds the query, what it computes and the result
    size; rows without a primary key are tabulated in it. Rows with one are grouped into one
    block per record id. At most ``max_rows`` rows are shown. The evidence ids are the record
    ids :class:`SQLResult` reports, then the query id (if not already among them).
    """
    query_id = query_evidence_id(result)
    shown = result.rows[:max_rows]
    keyed: dict[str, list[dict[str, Any]]] = {}
    unkeyed: list[dict[str, Any]] = []
    for row in shown:
        key = _row_key(row, result.columns)
        if key is None:
            unkeyed.append(row)
        else:
            keyed.setdefault(key, []).append(row)

    size = f"{result.row_count} row{'s' if result.row_count != 1 else ''}"
    if result.truncated:
        size += " (cut at the row cap; more may exist)"
    lines = [
        "SQL query over the cardholder's own account data (already limited to this cardholder):",
        result.sql,
        f"What it computes: {result.explanation.strip() or '(no explanation given)'}",
        f"Result: {size}.",
    ]
    if result.row_count == 0:
        lines.append("The query matched no records.")
    if keyed:
        lines.append(f"Records with an id are in the {len(keyed)} block(s) that follow.")
    if unkeyed:
        lines.append(" | ".join(result.columns))
        lines.extend(" | ".join(_cell(row.get(c)) for c in result.columns) for row in unkeyed)
    if result.row_count > len(shown):
        lines.append(f"... {result.row_count - len(shown)} more rows not shown.")

    blocks = [DataBlock(source=query_id, content="\n".join(lines))]
    for key, rows in keyed.items():
        content = "\n".join(
            "; ".join(f"{c}: {_cell(row.get(c))}" for c in result.columns) for row in rows
        )
        blocks.append(DataBlock(source=key, content=content))
    ids = list(dict.fromkeys([*result.evidence_ids, query_id]))
    return blocks, ids


# ---------------------------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------------------------


class GraphResultLike(Protocol):
    """The fields of :class:`cardpilot.retrieval.graph.GraphResult` that rendering reads."""

    path: Literal["template", "text2cypher"] | None
    template_id: str | None
    params: dict[str, Any] | None
    cypher: str
    explanation: str
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    truncated: bool
    evidence_ids: list[str]


def graph_query_evidence_id(result: GraphResultLike) -> str:
    """``kg:Query:<hash>`` naming the query that ran (template + parameters, or the Cypher)."""
    payload = json.dumps(
        {
            "path": result.path,
            "template": result.template_id if result.path == "template" else None,
            "params": result.params if result.path == "template" else None,
            "cypher": result.cypher if result.path != "template" else None,
        },
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return f"kg:Query:{hashlib.sha256(payload.encode()).hexdigest()[:12]}"


def _graph_cell(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, str):
        return value
    if isinstance(value, bool | int | float):
        return json.dumps(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _strings(value: Any) -> list[str]:
    """Every string inside a JSON-like value, depth first, in order."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list | tuple):
        return [s for v in value for s in _strings(v)]
    return []


def _label_rank(evidence_id: str) -> int:
    label = evidence_id.split(":", 2)[1]
    return GRAPH_LABEL_PRIORITY.index(label) if label in GRAPH_LABEL_PRIORITY else 99


class _GraphIndex:
    """Maps strings found in rows back to the evidence ids the retriever extracted."""

    def __init__(self, evidence_ids: Sequence[str]) -> None:
        self.kg: dict[str, list[str]] = {}
        self.chunks: set[str] = set()
        for eid in evidence_ids:
            if eid.startswith("kg:"):
                parts = eid.split(":", 2)
                if len(parts) == 3:
                    self.kg.setdefault(parts[2], []).append(eid)
            elif eid.startswith("chunk:"):
                self.chunks.add(eid)

    def row_ids(self, row: Mapping[str, Any]) -> tuple[list[str], list[str]]:
        """(kg ids, chunk ids) a row names, each de-duplicated in order of appearance."""
        kg: dict[str, None] = {}
        chunks: dict[str, None] = {}
        for text in _strings(dict(row)):
            for eid in self.kg.get(text, ()):
                kg[eid] = None
            if CHUNK_ID.fullmatch(text) and f"chunk:{text}" in self.chunks:
                chunks[f"chunk:{text}"] = None
        return list(kg), list(chunks)


def graph_blocks(result: GraphResultLike, *, max_rows: int) -> tuple[list[DataBlock], list[str]]:
    """Blocks for a successful graph result, and its evidence ids in rank order.

    The first block (``kg:Query:<hash>``) says which query ran, what it finds and how many rows
    it returned; rows that name no graph node are tabulated in it. Every other row goes into the
    block of the most specific node it names (rows naming the same node share a block), as
    ``column: value`` pairs, followed by the passage ids (``chunk:…``) of any clause text it
    holds and the other graph nodes it names. At most ``max_rows`` rows are shown. The evidence
    ids are the retriever's (graph nodes, then passages), then the query id.
    """
    query_id = graph_query_evidence_id(result)
    index = _GraphIndex(result.evidence_ids)
    shown = result.rows[:max_rows]
    keyed: dict[str, list[tuple[dict[str, Any], list[str], list[str]]]] = {}
    unkeyed: list[dict[str, Any]] = []
    for row in shown:
        kg_ids, chunk_ids = index.row_ids(row)
        if not kg_ids:
            unkeyed.append(row)
            continue
        primary = min(kg_ids, key=lambda e: (_label_rank(e), kg_ids.index(e)))
        others = [e for e in kg_ids if e != primary]
        keyed.setdefault(primary, []).append((row, others, chunk_ids))

    if result.path == "template":
        params = json.dumps(result.params or {}, sort_keys=True, ensure_ascii=False, default=str)
        head = [
            f"Knowledge-graph query: Cypher template {result.template_id}",
            f"Parameters: {params}",
        ]
    else:
        head = ["Knowledge-graph query (generated Cypher):", result.cypher.strip()]
    size = f"{result.row_count} row{'s' if result.row_count != 1 else ''}"
    if result.truncated:
        size += " (cut at the row cap; more may exist)"
    lines = [
        *head,
        f"What it finds: {result.explanation.strip() or '(no explanation given)'}",
        f"Result: {size}.",
    ]
    if result.row_count == 0:
        lines.append("The query matched nothing in the knowledge graph.")
    if keyed:
        lines.append(f"Rows naming a graph node are in the {len(keyed)} block(s) that follow.")
    if unkeyed:
        lines.append(" | ".join(result.columns))
        lines.extend(" | ".join(_graph_cell(row.get(c)) for c in result.columns) for row in unkeyed)
    if result.row_count > len(shown):
        lines.append(f"... {result.row_count - len(shown)} more rows not shown.")

    blocks = [DataBlock(source=query_id, content="\n".join(lines))]
    for key, group in keyed.items():
        body: list[str] = []
        for row, others, chunk_ids in group:
            body.append("; ".join(f"{c}: {_graph_cell(row.get(c))}" for c in result.columns))
            if chunk_ids:
                body.append("passages with this text: " + ", ".join(chunk_ids))
            if others:
                body.append("also names: " + ", ".join(others))
        blocks.append(DataBlock(source=key, content="\n".join(body)))
    ids = list(dict.fromkeys([*result.evidence_ids, query_id]))
    return blocks, ids


# ---------------------------------------------------------------------------------------------
# Running one store
# ---------------------------------------------------------------------------------------------


class StoreOutcome(BaseModel):
    """One store queried once for one (sub-)question: evidence, a status and what it cost."""

    store: Store
    query: str
    attempt: int = Field(default=0, ge=0)  # 0: the routed round, 1: the grade step's retry
    status: Status
    blocks: list[DataBlock] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    llm_calls: int = Field(default=0, ge=0)
    tokens: Tokens = Field(default_factory=Tokens)
    notional_usd: float = Field(default=0.0, ge=0)
    llm_ms: float = Field(default=0.0, ge=0)
    retrieval_ms: float = Field(default=0.0, ge=0)
    error: str | None = None
    event: dict[str, Any] = Field(default_factory=dict)

    @property
    def usable(self) -> bool:
        """Evidence the grade step trusts (``weak`` and ``empty`` blocks still reach synthesis)."""
        return self.status == "ok"

    @property
    def queried(self) -> bool:
        """The store was actually queried (``unavailable``: SQL without a cardholder)."""
        return self.status != "unavailable"


class VectorSearcher(Protocol):
    def search(self, query: str) -> VectorResult: ...


class GraphAsker(Protocol):
    def ask(self, question: str, *, mode: Any = None) -> Any: ...


class SQLAsker(Protocol):
    def ask(self, question: str) -> SQLResult: ...


SQLFactory = Callable[[str], SQLAsker]


class EvidenceCaps(BaseModel):
    """At most this many passages / rows per store reach synthesis."""

    vector: int = Field(default=5, ge=1)
    graph: int = Field(default=30, ge=1)
    sql: int = Field(default=50, ge=1)


def _sub_event(result: Any) -> dict[str, Any]:
    tokens = Tokens.model_validate(result.tokens)
    return {
        "llm_calls": result.llm_calls,
        "cache_hits": result.cache_hits,
        "tokens": tokens.model_dump(by_alias=True),
        "notional_usd": result.notional_usd,
        "llm_ms": round(result.llm_ms, 1),
    }


def graph_status(result: Any) -> Status:
    if result.error is not None:
        declined = bool(result.attempts) and result.attempts[-1].stage == "declined"
        return "declined" if declined else "error"
    return "ok" if result.row_count > 0 else "empty"


class StoreRetrievers:
    """The three stores behind one interface; one instance is shared by every worker thread.

    ``None`` for a store means the arm cannot query it (the outcome is ``unavailable``).
    ``weak_vector_score``: with reranking on, a vector result whose best reranker score is below
    this is graded ``weak`` (its passages still reach synthesis); ``None`` turns that off.
    """

    def __init__(
        self,
        *,
        vector: VectorSearcher | None,
        graph: GraphAsker | None,
        sql_for_user: SQLFactory | None,
        caps: EvidenceCaps | None = None,
        graph_mode: str | None = None,
        weak_vector_score: float | None = None,
        lock: AbstractContextManager[Any] | None = None,
    ) -> None:
        self.vector_retriever = vector
        self.graph_retriever = graph
        self.sql_for_user = sql_for_user
        self.caps = caps or EvidenceCaps()
        self.graph_mode = graph_mode
        self.weak_vector_score = weak_vector_score
        self.lock = lock if lock is not None else MODEL_LOCK

    def available(self, store: Store, user_id: str | None) -> bool:
        if store == "vector":
            return self.vector_retriever is not None
        if store == "graph":
            return self.graph_retriever is not None
        return (
            self.sql_for_user is not None
            and user_id is not None
            and USER_ID.fullmatch(user_id) is not None
        )

    def warmup(self) -> None:
        """Load the vector models with one throwaway search (no LLM call)."""
        if self.vector_retriever is not None:
            with self.lock:
                self.vector_retriever.search("warm-up")

    def run(
        self, store: Store, query: str, *, user_id: str | None = None, attempt: int = 0
    ) -> StoreOutcome:
        if store == "vector":
            outcome = self.vector(query)
        elif store == "graph":
            outcome = self.graph(query)
        else:
            outcome = self.sql(query, user_id)
        return outcome.model_copy(update={"attempt": attempt})

    def vector(self, query: str) -> StoreOutcome:
        if self.vector_retriever is None:
            return _unavailable("vector", query, "no vector retriever")
        with self.lock:
            result = self.vector_retriever.search(query)
        blocks = vector_blocks(result, max_hits=self.caps.vector)
        ids = [b.source for b in blocks]
        status: Status = "ok" if blocks else "empty"
        best = max((h.score for h in result.hits), default=None)
        if (
            status == "ok"
            and self.weak_vector_score is not None
            and result.config.rerank
            and best is not None
            and best < self.weak_vector_score
        ):
            status = "weak"
        event = {
            "step": "vector_search",
            "query": query,
            "status": status,
            "config": result.config.label,
            "k": result.config.k,
            "hits": [
                {"id": h.evidence_id, "rank": h.rank, "score": round(h.score, 4)}
                for h in result.hits[: self.caps.vector]
            ],
            "encode_ms": round(result.encode_ms, 1),
            "search_ms": round(result.search_ms, 1),
            "rerank_ms": round(result.rerank_ms, 1),
        }
        return StoreOutcome(
            store="vector",
            query=query,
            status=status,
            blocks=blocks,
            evidence_ids=ids,
            retrieval_ms=result.retrieval_ms,
            event=event,
        )

    def graph(self, query: str) -> StoreOutcome:
        if self.graph_retriever is None:
            return _unavailable("graph", query, "no graph retriever")
        result = self.graph_retriever.ask(query, mode=self.graph_mode)
        status = graph_status(result)
        blocks: list[DataBlock] = []
        ids: list[str] = []
        if result.error is None:
            blocks, ids = graph_blocks(result, max_rows=self.caps.graph)
        event = {
            "step": "graph",
            "query": query,
            "status": status,
            "mode": result.mode,
            "path": result.path,
            "template_id": result.template_id,
            "params": result.params,
            "cypher": result.cypher if result.path == "text2cypher" else None,
            "fell_back": result.fell_back,
            "retried": result.retried,
            "attempts": [a.stage for a in result.attempts],
            "row_count": result.row_count,
            "truncated": result.truncated,
            "evidence_ids": len(result.evidence_ids),
            "error": result.error,
            **_sub_event(result),
            "db_ms": round(result.db_ms, 1),
        }
        return StoreOutcome(
            store="graph",
            query=query,
            status=status,
            blocks=blocks,
            evidence_ids=ids,
            llm_calls=result.llm_calls,
            tokens=Tokens.model_validate(result.tokens),
            notional_usd=result.notional_usd,
            llm_ms=result.llm_ms,
            retrieval_ms=result.db_ms,
            error=result.error,
            event=event,
        )

    def sql(self, query: str, user_id: str | None) -> StoreOutcome:
        if not self.available("sql", user_id) or self.sql_for_user is None or user_id is None:
            reason = "no SQL retriever" if self.sql_for_user is None else "no cardholder"
            return _unavailable("sql", query, reason)
        result = self.sql_for_user(user_id).ask(query)
        declined = bool(result.attempts) and result.attempts[-1].stage == "declined"
        status: Status
        if result.error is not None:
            status = "declined" if declined else "error"
        else:
            status = "ok" if result.row_count > 0 else "empty"
        blocks: list[DataBlock] = []
        ids: list[str] = []
        if result.error is None:
            blocks, ids = sql_blocks(result, max_rows=self.caps.sql)
        event = {
            "step": "sql",
            "query": query,
            "status": status,
            "sql": result.sql,
            "explanation": result.explanation,
            "attempts": [a.model_dump() for a in result.attempts],
            "retried": result.retried,
            "row_count": result.row_count,
            "truncated": result.truncated,
            "evidence_ids": len(result.evidence_ids),
            "error": result.error,
            **_sub_event(result),
            "exec_ms": round(result.exec_ms, 1),
        }
        return StoreOutcome(
            store="sql",
            query=query,
            status=status,
            blocks=blocks,
            evidence_ids=ids,
            llm_calls=result.llm_calls,
            tokens=Tokens.model_validate(result.tokens),
            notional_usd=result.notional_usd,
            llm_ms=result.llm_ms,
            retrieval_ms=result.exec_ms,
            error=result.error,
            event=event,
        )


def _unavailable(store: Store, query: str, reason: str) -> StoreOutcome:
    return StoreOutcome(
        store=store,
        query=query,
        status="unavailable",
        error=reason,
        event={
            "step": store if store != "vector" else "vector_search",
            "status": "unavailable",
            "reason": reason,
        },
    )


def merge_evidence(outcomes: Sequence[StoreOutcome]) -> tuple[list[DataBlock], list[str]]:
    """Blocks and evidence ids of several outcomes in a fixed order: store (vector, graph, sql),
    then attempt. A block whose source already appeared is dropped (a retry may return it again).
    """
    ordered = sorted(outcomes, key=lambda o: (STORES.index(o.store), o.attempt))
    blocks: list[DataBlock] = []
    seen: set[str] = set()
    ids: dict[str, None] = {}
    for outcome in ordered:
        for block in outcome.blocks:
            if block.source not in seen:
                seen.add(block.source)
                blocks.append(block)
        for eid in outcome.evidence_ids:
            ids[eid] = None
    return blocks, list(ids)


class Usage(BaseModel):
    """Summed LLM usage over several sub-calls."""

    llm_calls: int = 0
    tokens: Tokens = Field(default_factory=Tokens)
    notional_usd: float = 0.0

    def add(self, llm_calls: int, tokens: Tokens, notional_usd: float) -> Usage:
        return Usage(
            llm_calls=self.llm_calls + llm_calls,
            tokens=add_tokens(self.tokens, tokens),
            notional_usd=self.notional_usd + notional_usd,
        )


def store_usage(outcomes: Sequence[StoreOutcome]) -> Usage:
    usage = Usage()
    for o in outcomes:
        usage = usage.add(o.llm_calls, o.tokens, o.notional_usd)
    return usage


def critical_path_ms(outcomes: Sequence[StoreOutcome]) -> tuple[float, float]:
    """(retrieval ms, LLM ms) of parallel store calls: per attempt, the slowest store's figures
    (stores of one attempt run in parallel), summed over attempts. An approximation of the wall
    time each part adds; the total latency is measured, not derived."""
    retrieval = llm = 0.0
    for attempt in sorted({o.attempt for o in outcomes}):
        group = [o for o in outcomes if o.attempt == attempt]
        retrieval += max((o.retrieval_ms for o in group), default=0.0)
        llm += max((o.llm_ms for o in group), default=0.0)
    return retrieval, llm


__all__ = [
    "GRAPH_LABEL_PRIORITY",
    "MODEL_LOCK",
    "ROW_KEY_ORDER",
    "EvidenceCaps",
    "GraphAsker",
    "SQLAsker",
    "SQLFactory",
    "Status",
    "StoreOutcome",
    "StoreRetrievers",
    "Usage",
    "VectorSearcher",
    "chunk_block",
    "critical_path_ms",
    "graph_blocks",
    "graph_query_evidence_id",
    "graph_status",
    "merge_evidence",
    "query_evidence_id",
    "sql_blocks",
    "store_usage",
    "vector_blocks",
]
