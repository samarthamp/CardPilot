"""The MCP tools as plain, synchronous methods over CardPilot's stores (no MCP types, no LLM calls).

:class:`CardPilotTools` holds one server's stores and its fixed cardholder. Every method returns the
text a client model reads, or raises :class:`ToolInputError` with a reason it can act on;
:mod:`cardpilot.mcp_server.server` turns that into an MCP tool error (``isError``), never a crash.

Safety, by construction:

* **One cardholder per server.** ``user_id`` is fixed when the server starts and no tool takes a
  user id. Without one the SQL tools are off (documents and the graph still work).
* **One safety path.** Caller-written SQL goes through
  :func:`~cardpilot.retrieval.sql.validate_sql`,
  :func:`~cardpilot.retrieval.sql.scope_query` (per-user CTEs) and the locked-down read-only
  :class:`~cardpilot.retrieval.sql.Warehouse`, exactly as text-to-SQL does. Caller-written Cypher
  goes through :meth:`~cardpilot.retrieval.graph.GraphRetriever.check_cypher` (``validate_cypher`` +
  Neo4j ``EXPLAIN``), then a read transaction, exactly as Text2Cypher does. Templates go through
  ``validate_params``.
* **Tool output is data.** Retrieved content is rendered with the arms' own block functions
  (:mod:`cardpilot.agent.evidence`) and wrapped in ``<data source="...">`` blocks after the standard
  preamble (:func:`cardpilot.guardrails.wrap.wrap_evidence`), so the client sees it as untrusted.

Stores are opened lazily on first use (the vector models are only loaded by the first document
search), so a client that only uses the graph never pays for them. A store that cannot be opened
gives a tool error and is retried on the next call.
"""

from __future__ import annotations

import json
import re
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from cardpilot.agent.evidence import (
    MODEL_LOCK,
    chunk_block,
    graph_blocks,
    query_evidence_id,
    sql_blocks,
)
from cardpilot.agent.state import EvidenceId, InvalidEvidenceIdError
from cardpilot.config import SQLSettings
from cardpilot.guardrails.wrap import DataBlock, wrap_evidence
from cardpilot.kg.templates import TemplateParamError, get_template, render_catalogue
from cardpilot.kg.templates import render_vocabulary as render_graph_vocabulary
from cardpilot.retrieval.graph import (
    CypherExecutionError,
    CypherValidationError,
    GraphRetriever,
    rows_and_evidence,
)
from cardpilot.retrieval.sql import (
    PRIMARY_KEYS,
    USER_ID,
    ExampleBank,
    SchemaSpec,
    Scope,
    SQLExecutionError,
    SQLResult,
    SQLValidationError,
    Warehouse,
    evidence_ids_for,
    load_examples,
    load_schema_spec,
    scope_query,
    table_scopes,
    validate_sql,
)
from cardpilot.retrieval.sql import build_schema_card as build_sql_schema_card
from cardpilot.retrieval.vector import SearchFilter, VectorHit, VectorResult
from cardpilot.stores.neo4j import KEY_PROPERTY

MAX_QUERY_CHARS = 1000  # a document-search query longer than this is cut
MAX_STATEMENT_CHARS = 5000  # caller-written SQL longer than this is refused
_RECORD_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")  # sql:<table>:<key> keys
_REMEMBERED_QUERIES = 256  # sql:query:<hash> ids this server can re-run


class ToolInputError(ValueError):
    """A call the server refuses or cannot answer; the message is meant for the client model."""


class DocumentStore(Protocol):
    """Hybrid search + rerank over the chunk collection, and chunk lookup by id."""

    def search(self, query: str, *, k: int, filters: SearchFilter | None) -> VectorResult: ...

    def get_chunk(self, chunk_id: str) -> VectorHit | None: ...


@dataclass(frozen=True)
class SourceInfo:
    """What a passage's source document is called and where it lives."""

    title: str
    url: str


@dataclass(frozen=True)
class Limits:
    """How much a tool returns. Database row caps come from the store settings; these cap what
    is shown (the result says how many rows were left out)."""

    default_k: int = 5
    max_k: int = 20
    graph_rows: int = 30  # rows shown per graph result (as arms.a2.max_rows)
    sql_rows: int = 50  # rows shown per SQL result (as arms.a3.max_rows)


class Lazy[T]:
    """Builds a store once, on first use; a failed build raises :class:`ToolInputError` and is
    retried on the next call."""

    def __init__(self, build: Callable[[], T], what: str) -> None:
        self._build = build
        self._what = what
        self._value: T | None = None
        self._lock = threading.Lock()

    @property
    def built(self) -> bool:
        return self._value is not None

    def get(self) -> T:
        value = self._value
        if value is not None:
            return value
        with self._lock:
            if self._value is None:
                try:
                    self._value = self._build()
                except ToolInputError:
                    raise
                except Exception as exc:
                    raise ToolInputError(
                        f"the {self._what} is unavailable ({type(exc).__name__}: {exc}); "
                        "try again later or use another tool"
                    ) from exc
            return self._value


@dataclass
class _GraphRows:
    """The fields :func:`cardpilot.agent.evidence.graph_blocks` reads, for a query run without an
    LLM (a template or caller-written Cypher)."""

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


def render(header: str, blocks: list[DataBlock], evidence_ids: list[str]) -> str:
    """A tool result: one plain header line, the data preamble and blocks, the evidence ids."""
    ids = ", ".join(evidence_ids) if evidence_ids else "(none)"
    return f"{header}\n\n{wrap_evidence(blocks)}\n\nEvidence ids (cite these): {ids}"


def _cell(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


SQL_RULES = """\
# Warehouse for run_sql (DuckDB)

Rules for run_sql:
- The tables already contain only the current cardholder's data (their user row, cards,
  statements, transactions, statement lines and payments); cards and merchants are shared
  catalogs. Never filter on user_id; you cannot see other cardholders.
- Write exactly one read-only query: SELECT or WITH ... SELECT. Use only the tables below,
  unqualified (no schema or database prefix), no table functions or file reads, and do not name
  a CTE after a warehouse table.
- Aggregate in SQL rather than returning raw rows. Results are capped at {row_cap} rows (a larger
  or missing LIMIT is lowered to that).
- Include id columns (txn_id, statement_id, line_id, payment_id) unaliased when the answer is a
  set of specific records, so they can be cited as sql:<table>:<id>.
- Today's date is {as_of}.
"""

CYPHER_RULES = """\
# Knowledge graph for run_cypher (Neo4j 5)

Rules for run_cypher:
- One pure read query: MATCH, OPTIONAL MATCH, WHERE, WITH, UNWIND, RETURN, ORDER BY, SKIP,
  LIMIT, UNION, EXISTS {{ ... }} / COUNT {{ ... }} subqueries and built-in functions. No writes, no
  CALL (procedures or subqueries), no apoc.* / db.* / dbms.* / gds.*, no USE or SHOW.
- Variable-length relationships need an upper bound of at most {max_depth} (e.g.
  -[:PART_OF*1..2]->); no quantified path patterns.
- Literal values only (no $parameters), plain names (no backticks), no comments, one statement
  without a trailing semicolon. Neo4j's EXPLAIN must classify it as read-only and find every
  label, relationship type and property it names.
- Results are capped at {row_cap} rows (a larger or missing LIMIT is lowered to that). Return the
  identifying keys (card_id, clause key, fact_id, merchant_id, regulation id) next to values so
  rows can be cited as kg:<Label>:<key>; for clauses return text and chunk_ids too.
- Prefer run_graph_template when a template fits (list_graph_templates).
- Today's date is {as_of}.
"""


class CardPilotTools:
    """The tools of one MCP server: its stores, its fixed cardholder and its limits."""

    def __init__(
        self,
        *,
        documents: Callable[[], DocumentStore] | None,
        graph: Callable[[], GraphRetriever] | None,
        warehouse: Callable[[], Warehouse] | None,
        user_id: str | None,
        sql_settings: SQLSettings,
        sql_spec: SchemaSpec | None = None,
        sql_examples: ExampleBank | None = None,
        sources: Mapping[str, SourceInfo] | None = None,
        limits: Limits | None = None,
    ) -> None:
        if user_id is not None and not USER_ID.fullmatch(user_id):
            raise ValueError(f"invalid user id {user_id!r} (expected e.g. u0001)")
        self.user_id = user_id
        self.sql_settings = sql_settings
        self.limits = limits or Limits()
        self.sources = dict(sources or {})
        self._documents = Lazy(documents, "document store (Qdrant)") if documents else None
        self._graph = Lazy(graph, "knowledge graph (Neo4j)") if graph else None
        self._warehouse = (
            Lazy(warehouse, "warehouse (DuckDB)") if warehouse and user_id is not None else None
        )
        self._sql_spec = sql_spec
        self._sql_examples = sql_examples
        self._scopes: dict[str, Scope] | None = None
        self._graph_schema: str | None = None
        self._sql_schema: str | None = None
        self._queries: OrderedDict[str, str] = OrderedDict()  # sql:query:<hash> -> validated SQL
        self._lock = threading.Lock()

    # -- availability -------------------------------------------------------------------------

    @property
    def has_documents(self) -> bool:
        return self._documents is not None

    @property
    def has_graph(self) -> bool:
        return self._graph is not None

    @property
    def has_sql(self) -> bool:
        """SQL tools need both a warehouse and a cardholder fixed at start-up."""
        return self._warehouse is not None and self.user_id is not None

    def _need_documents(self) -> DocumentStore:
        if self._documents is None:
            raise ToolInputError("this server has no document store")
        return self._documents.get()

    def _need_graph(self) -> GraphRetriever:
        if self._graph is None:
            raise ToolInputError("this server has no knowledge graph")
        return self._graph.get()

    def _need_sql(self) -> tuple[Warehouse, str]:
        if self._warehouse is None or self.user_id is None:
            raise ToolInputError(
                "the cardholder's account data is not available: this server was started "
                "without a cardholder (cardpilot mcp serve --user <id>)"
            )
        return self._warehouse.get(), self.user_id

    @property
    def spec(self) -> SchemaSpec:
        if self._sql_spec is None:
            self._sql_spec = load_schema_spec()
        return self._sql_spec

    def _table_scopes(self, warehouse: Warehouse) -> dict[str, Scope]:
        if self._scopes is None:
            self._scopes = table_scopes(warehouse, self.spec)
        return self._scopes

    # -- documents ----------------------------------------------------------------------------

    def _passage(self, hit: VectorHit) -> DataBlock:
        block = chunk_block(hit)
        source = self.sources.get(str(hit.payload.get("source_id") or ""))
        if source is None:
            return block
        return DataBlock(
            source=block.source,
            content=f"title: {source.title} | url: {source.url} | {block.content}",
        )

    def search_documents(
        self, query: str, k: int | None = None, filters: SearchFilter | None = None
    ) -> str:
        text = " ".join((query or "").split())[:MAX_QUERY_CHARS]
        if not text:
            raise ToolInputError("query must not be empty")
        k = self.limits.default_k if k is None else k
        if not 1 <= k <= self.limits.max_k:
            raise ToolInputError(f"k must be between 1 and {self.limits.max_k}, got {k}")
        store = self._need_documents()
        with MODEL_LOCK:  # local models are not thread-safe (cardpilot.agent.evidence)
            result = store.search(text, k=k, filters=filters)
        blocks = [self._passage(hit) for hit in result.hits]
        active = filters.model_dump(exclude_none=True) if filters else {}
        where = f", filters {json.dumps(active, sort_keys=True)}" if active else ""
        header = (
            f"search_documents: {_plural(len(blocks), 'passage')} for {text!r} "
            f"({result.config.label}, k={k}{where}), best first."
        )
        return render(header, blocks, [b.source for b in blocks])

    # -- graph --------------------------------------------------------------------------------

    def list_graph_templates(self) -> str:
        retriever = self._need_graph()
        as_of = retriever.settings.as_of.isoformat()
        return (
            "# Cypher templates (run one with run_graph_template)\n\n"
            f"Optional date parameters default to today ({as_of}). Parameter values must come "
            "from the vocabulary below (close spellings are corrected or suggested).\n\n"
            + render_catalogue(retriever.templates)
            + "\n\n# Graph vocabulary (allowed parameter values)\n\n"
            + render_graph_vocabulary(retriever.vocab)
        )

    def _graph_result(self, rows: _GraphRows, header: str) -> str:
        blocks, ids = graph_blocks(rows, max_rows=self.limits.graph_rows)
        return render(header, blocks, ids)

    def run_graph_template(self, template_id: str, params: Mapping[str, Any] | None = None) -> str:
        retriever = self._need_graph()
        try:
            template = get_template(template_id)
        except KeyError:
            ids = ", ".join(t.id for t in retriever.templates)
            raise ToolInputError(f"unknown template {template_id!r}; templates: {ids}") from None
        if not isinstance(params, Mapping | None):
            raise ToolInputError("params must be an object of parameter name -> value")
        try:
            values, raw = retriever.run_template(template.id, dict(params or {}))
        except TemplateParamError as exc:
            raise ToolInputError(f"invalid parameters: {exc}") from exc
        except CypherExecutionError as exc:
            raise ToolInputError(f"the template failed in Neo4j: {exc}") from exc
        table, evidence = rows_and_evidence(
            raw.keys, raw.records, retriever.vocab, retriever.settings.max_text_chars
        )
        rows = _GraphRows(
            path="template",
            template_id=template.id,
            params=values,
            cypher=template.cypher,
            explanation=template.description,
            columns=list(raw.keys),
            rows=table,
            row_count=len(table),
            truncated=raw.truncated,
            evidence_ids=evidence,
        )
        cap = " (cut at the row cap)" if raw.truncated else ""
        header = (
            f"run_graph_template {template.id}: {_plural(len(table), 'row')}{cap}. "
            f"Validated parameters: {json.dumps(values, sort_keys=True, default=str)}"
        )
        return self._graph_result(rows, header)

    def graph_schema(self) -> str:
        retriever = self._need_graph()
        if self._graph_schema is None:
            settings = retriever.settings
            rules = CYPHER_RULES.format(
                max_depth=settings.max_depth,
                row_cap=settings.row_cap,
                as_of=settings.as_of.isoformat(),
            )
            # The Text2Cypher system prompt, from its conventions on (conventions, examples and
            # the schema card built from the live graph); its own rules are about the output
            # format of the LLM path and are replaced by the rules above.
            prompt = retriever.cypher_system_prompt
            start = prompt.find("## Conventions")
            self._graph_schema = rules + "\n" + (prompt[start:] if start >= 0 else prompt)
        return self._graph_schema

    def run_cypher(self, cypher: str) -> str:
        retriever = self._need_graph()
        if not (cypher or "").strip():
            raise ToolInputError("cypher must not be empty")
        try:
            validated, raw = retriever.run_cypher(cypher)
        except CypherValidationError as exc:
            raise ToolInputError(f"rejected: {exc}") from exc
        except CypherExecutionError as exc:
            raise ToolInputError(f"Neo4j error: {exc}") from exc
        table, evidence = rows_and_evidence(
            raw.keys, raw.records, retriever.vocab, retriever.settings.max_text_chars
        )
        rows = _GraphRows(
            path="text2cypher",
            template_id=None,
            params=None,
            cypher=validated.cypher,
            explanation="Cypher written by the MCP client",
            columns=list(raw.keys),
            rows=table,
            row_count=len(table),
            truncated=raw.truncated,
            evidence_ids=evidence,
        )
        notes = []
        if validated.limit_capped:
            notes.append(f"LIMIT set to the row cap {retriever.settings.row_cap}")
        if raw.truncated:
            notes.append("cut at the row cap")
        extra = f" ({'; '.join(notes)})" if notes else ""
        header = f"run_cypher: {_plural(len(table), 'row')}{extra}."
        return self._graph_result(rows, header)

    # -- SQL ----------------------------------------------------------------------------------

    def sql_schema(self) -> str:
        warehouse, _ = self._need_sql()
        if self._sql_schema is None:
            settings = self.sql_settings
            rules = SQL_RULES.format(row_cap=settings.row_cap, as_of=settings.as_of.isoformat())
            card = build_sql_schema_card(warehouse.con, self.spec)
            bank = self._sql_examples or load_examples()
            shots = "\n\n".join(
                f"Q: {ex.question}\n```sql\n{ex.sql.strip()}\n```" for ex in bank.examples
            )
            self._sql_schema = f"{rules}\n{card}\n\n## Examples (question -> SQL)\n\n{shots}\n"
        return self._sql_schema

    def _execute_sql(self, sql: str) -> SQLResult:
        """validate_sql -> scope_query -> the read-only Warehouse, as text-to-SQL runs a query."""
        warehouse, user_id = self._need_sql()
        if len(sql) > MAX_STATEMENT_CHARS:
            raise ToolInputError(f"query longer than {MAX_STATEMENT_CHARS} characters")
        settings = self.sql_settings
        scopes = self._table_scopes(warehouse)
        try:
            validated = validate_sql(sql, scopes, row_cap=settings.row_cap)
        except SQLValidationError as exc:
            raise ToolInputError(f"rejected: {exc}") from exc
        executed = scope_query(validated, scopes, user_id, warehouse.catalog)
        try:
            output = warehouse.execute(
                executed, timeout_s=settings.timeout_s, max_rows=settings.row_cap
            )
        except SQLExecutionError as exc:
            raise ToolInputError(f"the query failed: {exc}") from exc
        return SQLResult(
            question="(SQL written by the MCP client)",
            user_id=user_id,
            sql=validated.sql,
            executed_sql=executed,
            explanation="SQL written by the MCP client",
            columns=output.columns,
            rows=output.rows,
            row_count=len(output.rows),
            truncated=validated.limit_capped and len(output.rows) >= settings.row_cap,
            evidence_ids=evidence_ids_for(output.columns, output.rows, validated.sql, user_id),
            retried=False,
            attempts=[],
            error=None,
            llm_calls=0,
            cache_hits=0,
            tokens={"in": 0, "out": 0, "cache_read": 0, "cache_write": 0},
            notional_usd=0.0,
            llm_ms=0.0,
            exec_ms=output.exec_ms,
        )

    def _remember(self, result: SQLResult) -> None:
        with self._lock:
            self._queries[query_evidence_id(result)] = result.sql
            while len(self._queries) > _REMEMBERED_QUERIES:
                self._queries.popitem(last=False)

    def run_sql(self, sql: str) -> str:
        if not (sql or "").strip():
            raise ToolInputError("sql must not be empty")
        result = self._execute_sql(sql)
        self._remember(result)
        blocks, ids = sql_blocks(result, max_rows=self.limits.sql_rows)
        cap = " (cut at the row cap)" if result.truncated else ""
        header = f"run_sql: {_plural(result.row_count, 'row')}{cap}, this cardholder only."
        return render(header, blocks, ids)

    # -- evidence -----------------------------------------------------------------------------

    def get_evidence(self, evidence_id: str) -> str:
        text = (evidence_id or "").strip()
        try:
            parsed = EvidenceId.parse(text)
        except InvalidEvidenceIdError as exc:
            raise ToolInputError(
                f"{exc}; expected chunk:<chunk_id>, kg:<Label>:<key> or sql:<table>:<id>"
            ) from exc
        if parsed.store == "vector":
            block = self._chunk_evidence(parsed.key)
        elif parsed.store == "graph":
            block = self._graph_evidence(str(parsed.namespace), parsed.key)
        else:
            if str(parsed.namespace) == "query":
                return self._query_evidence(parsed.key)
            block = self._sql_evidence(str(parsed.namespace), parsed.key)
        return render(f"get_evidence {parsed.format()}: found.", [block], [block.source])

    def _chunk_evidence(self, chunk_id: str) -> DataBlock:
        hit = self._need_documents().get_chunk(chunk_id)
        if hit is None:
            raise ToolInputError(f"no passage chunk:{chunk_id} in the document store")
        return self._passage(hit)

    def _graph_evidence(self, label: str, key: str) -> DataBlock:
        if label == "Query":
            raise ToolInputError(
                "kg:Query ids name a query that ran, not a graph node; run it again with "
                "run_graph_template or run_cypher"
            )
        prop = KEY_PROPERTY.get(label)
        if prop is None:
            raise ToolInputError(
                f"unknown graph label {label!r}; labels: {', '.join(sorted(KEY_PROPERTY))}"
            )
        retriever = self._need_graph()
        settings = retriever.settings
        # A fixed, parameterised lookup (label and property from the allow-list above, the key
        # passed as a parameter) in a read transaction, like the templates.
        cypher = f"MATCH (n:{label} {{{prop}: $key}}) RETURN n LIMIT 1"
        try:
            raw = retriever.executor.run(
                cypher, {"key": key}, timeout_s=settings.timeout_s, max_rows=1
            )
        except CypherExecutionError as exc:
            raise ToolInputError(f"Neo4j error: {exc}") from exc
        rows, evidence = rows_and_evidence(
            raw.keys, raw.records, retriever.vocab, settings.max_text_chars
        )
        node = rows[0].get("n") if rows else None
        if not isinstance(node, dict):
            raise ToolInputError(f"no graph node kg:{label}:{key}")
        lines = [f"{name}: {_cell(value)}" for name, value in node.items() if name != "_labels"]
        chunks = [e for e in evidence if e.startswith("chunk:")]
        if chunks:
            lines.append("passages with this text: " + ", ".join(chunks))
        return DataBlock(source=f"kg:{label}:{key}", content="\n".join([f"label: {label}", *lines]))

    def _sql_evidence(self, table: str, key: str) -> DataBlock:
        pk = next((col for col, tab in PRIMARY_KEYS.items() if tab == table), None)
        if pk is None:
            tables = ", ".join(sorted(set(PRIMARY_KEYS.values())))
            raise ToolInputError(f"unknown table {table!r}; tables with record ids: {tables}")
        if not _RECORD_KEY.fullmatch(key):
            raise ToolInputError(f"bad record id {key!r}")
        # Built from the allow-listed table and its key column, the id checked above; it still
        # goes through validation and per-user scoping like any other query.
        result = self._execute_sql(f"SELECT * FROM {table} WHERE {pk} = '{key}'")
        if not result.rows:
            raise ToolInputError(f"no record sql:{table}:{key} for this cardholder")
        row = result.rows[0]
        content = "; ".join(f"{c}: {_cell(row.get(c))}" for c in result.columns)
        return DataBlock(source=f"sql:{table}:{key}", content=content)

    def _query_evidence(self, digest: str) -> str:
        with self._lock:
            sql = self._queries.get(f"sql:query:{digest}")
        if sql is None:
            raise ToolInputError(
                f"sql:query:{digest} names a query this server has not run since it started; "
                "run the SQL again with run_sql"
            )
        result = self._execute_sql(sql)
        blocks, ids = sql_blocks(result, max_rows=self.limits.sql_rows)
        return render(f"get_evidence sql:query:{digest}: query re-run.", blocks, ids)


__all__ = [
    "CYPHER_RULES",
    "SQL_RULES",
    "CardPilotTools",
    "DocumentStore",
    "Lazy",
    "Limits",
    "SourceInfo",
    "ToolInputError",
    "render",
]
