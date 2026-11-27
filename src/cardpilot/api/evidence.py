"""Resolve an answer's citations to something a person can inspect (the demo's evidence panel).

Every arm cites evidence ids (``chunk:<id>``, ``kg:<Label>:<key>``, ``sql:<table>:<pk>``). The
service records the :class:`~cardpilot.guardrails.wrap.DataBlock` s the synthesis step was given
(the exact text the model saw, keyed by the same ids), and this module adds what a reader needs:

* ``chunk:`` → the passage text, its document's title, the page, and a link to the original
  (PDFs open at ``#page=N``), from the chunk files and the source manifest.
* ``kg:<Label>:<key>`` → the node's properties, read from Neo4j (read-only); ``kg:Query:<hash>``
  is the graph query block itself.
* ``sql:<table>:<pk>`` → the row, re-read through the same user-scoped, read-only path as
  text-to-SQL (:func:`~cardpilot.retrieval.sql.scope_query`), so another cardholder's row can never
  be shown, plus the SQL that produced it. ``sql:query:<hash>`` is the query block (SQL and
  result table).

Lookups that fail (Neo4j down, a row outside the user's scope) degrade to the recorded block, or
to ``found = False``; they never raise.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel
from sqlglot import exp

from cardpilot.guardrails.wrap import DataBlock
from cardpilot.retrieval.sql import (
    DIALECT,
    PRIMARY_KEYS,
    USER_ID,
    Scope,
    Warehouse,
    load_schema_spec,
    scope_query,
    validate_sql,
)

log = logging.getLogger(__name__)

EvidenceKind = Literal["chunk", "kg", "sql", "unknown"]
MAX_TEXT_CHARS = 6000
TABLE_KEY: dict[str, str] = {table: column for column, table in PRIMARY_KEYS.items()}

KGLookup = Callable[[str, str], dict[str, Any] | None]


class EvidenceItem(BaseModel):
    """One cited id, resolved for display."""

    id: str
    kind: EvidenceKind
    title: str
    text: str = ""  # passage text, block content or a rendered row
    found: bool = True
    url: str | None = None  # chunk: link to the original document (PDF: #page=N)
    source_id: str | None = None
    page: int | None = None
    properties: dict[str, Any] | None = None  # kg: node properties
    row: dict[str, Any] | None = None  # sql: the record (this user's only)
    sql: str | None = None  # sql: the query that produced it
    note: str | None = None


def _trim(text: str, limit: int = MAX_TEXT_CHARS) -> str:
    return text if len(text) <= limit else text[:limit] + " …"


def _clean(value: Any) -> Any:
    """JSON-safe, display-sized property values (long numeric vectors are dropped)."""
    if isinstance(value, str):
        return _trim(value, 2000)
    if isinstance(value, list | tuple):
        if len(value) > 50 and all(isinstance(v, int | float) for v in value):
            return f"[{len(value)} numbers]"
        return [_clean(v) for v in value[:50]]
    if isinstance(value, int | float | bool) or value is None:
        return value
    return str(value)


def block_sql(content: str) -> str | None:
    """The SQL in a ``sql:query:<hash>`` block (between the heading and "What it computes:")."""
    lines = content.splitlines()
    if len(lines) < 2:
        return None
    body: list[str] = []
    for line in lines[1:]:
        if line.startswith("What it computes:"):
            break
        body.append(line)
    sql = "\n".join(body).strip()
    return sql or None


def producing_sql(blocks: Sequence[DataBlock]) -> dict[str, str]:
    """Record id → the SQL of the query block it followed (``sql_blocks`` emits a query block,
    then its records)."""
    current: str | None = None
    out: dict[str, str] = {}
    for block in blocks:
        if block.source.startswith("sql:query:"):
            current = block_sql(block.content)
        elif block.source.startswith("sql:") and current is not None:
            out.setdefault(block.source, current)
    return out


def trace_sql(trace: Iterable[Mapping[str, Any]]) -> list[str]:
    """The successful SQL queries in a trace (fallback when no block names the query)."""
    return [
        str(e["sql"])
        for e in trace
        if e.get("step") == "sql" and e.get("sql") and e.get("status") in ("ok", "empty")
    ]


class ScopedRowReader:
    """Reads one warehouse row by primary key, restricted to one cardholder's scope.

    The lookup is built from constants (the table and key column come from ``PRIMARY_KEYS``,
    the value is a quoted literal), then passed through the same ``validate_sql`` and
    ``scope_query`` as text-to-SQL, so it can only see what that user's queries can see.
    """

    def __init__(self, warehouse: Warehouse, scopes: Mapping[str, Scope] | None = None) -> None:
        self.warehouse = warehouse
        if scopes is None:
            present = warehouse.tables()
            spec = load_schema_spec()
            scopes = {name: t.scope for name, t in spec.tables.items() if name in present}
        self.scopes: dict[str, Scope] = dict(scopes)

    def lookup_sql(self, table: str, key: str, user_id: str) -> str:
        if not USER_ID.fullmatch(user_id):
            raise ValueError(f"invalid user id {user_id!r}")
        column = TABLE_KEY.get(table)
        if column is None or table not in self.scopes:
            raise ValueError(f"no keyed table {table!r}")
        query = (
            exp.select("*")
            .from_(exp.to_identifier(table))
            .where(exp.column(column).eq(exp.Literal.string(key)))
        )
        validated = validate_sql(query.sql(dialect=DIALECT), self.scopes, row_cap=2)
        return scope_query(validated, self.scopes, user_id, self.warehouse.catalog)

    def row(self, table: str, key: str, user_id: str) -> dict[str, Any] | None:
        sql = self.lookup_sql(table, key, user_id)
        output = self.warehouse.execute(sql, timeout_s=5.0, max_rows=2)
        return output.rows[0] if output.rows else None


class ChunkIndex:
    """Chunk records by id from the chunk JSONL files, loaded once on first use."""

    def __init__(self, paths: Sequence[Path]) -> None:
        self.paths = list(paths)
        self._lock = threading.Lock()
        self._records: dict[str, dict[str, Any]] | None = None

    def get(self, chunk_id: str) -> dict[str, Any] | None:
        with self._lock:
            if self._records is None:
                records: dict[str, dict[str, Any]] = {}
                for path in self.paths:
                    if not path.exists():
                        continue
                    with path.open(encoding="utf-8") as handle:
                        for line in handle:
                            if line.strip():
                                record = json.loads(line)
                                records[str(record["chunk_id"])] = record
                self._records = records
            return self._records.get(chunk_id)


class SourceInfo(BaseModel):
    title: str
    url: str
    format: str


class EvidenceResolver:
    """Turns cited ids into :class:`EvidenceItem` s (see the module docstring)."""

    def __init__(
        self,
        *,
        chunks: Callable[[str], dict[str, Any] | None] | None = None,
        sources: Callable[[], Mapping[str, SourceInfo]] | None = None,
        kg_lookup: KGLookup | None = None,
        rows: Callable[[], ScopedRowReader] | None = None,
    ) -> None:
        self._chunks = chunks
        self._sources_loader = sources
        self._sources: Mapping[str, SourceInfo] | None = None
        self._kg_lookup = kg_lookup
        self._rows_loader = rows
        self._rows: ScopedRowReader | None = None
        self._lock = threading.Lock()

    # -- lazy dependencies ------------------------------------------------------------------

    def sources(self) -> Mapping[str, SourceInfo]:
        with self._lock:
            if self._sources is None:
                try:
                    self._sources = self._sources_loader() if self._sources_loader else {}
                except Exception as exc:  # a broken manifest must not break the answer
                    log.warning("source manifest unavailable: %s", exc)
                    self._sources = {}
            return self._sources

    def rows(self) -> ScopedRowReader | None:
        with self._lock:
            if self._rows is None and self._rows_loader is not None:
                self._rows = self._rows_loader()
            return self._rows

    # -- resolution -------------------------------------------------------------------------

    def resolve(
        self,
        citations: Sequence[str],
        *,
        user_id: str | None,
        blocks: Sequence[DataBlock] = (),
        trace: Sequence[Mapping[str, Any]] = (),
    ) -> list[EvidenceItem]:
        by_id = {b.source: b for b in blocks}
        producers = producing_sql(blocks)
        fallback_sql = trace_sql(trace)
        items: list[EvidenceItem] = []
        for eid in dict.fromkeys(citations):
            block = by_id.get(eid)
            try:
                if eid.startswith("chunk:"):
                    item = self.chunk(eid, block)
                elif eid.startswith("kg:"):
                    item = self.kg(eid, block)
                elif eid.startswith("sql:"):
                    sql = producers.get(eid) or (
                        fallback_sql[0] if len(fallback_sql) == 1 else None
                    )
                    item = self.sql(eid, block, user_id=user_id, sql=sql)
                else:
                    item = EvidenceItem(
                        id=eid, kind="unknown", title=eid, text=block.content if block else ""
                    )
            except Exception as exc:  # one bad lookup must not lose the rest
                log.warning("could not resolve %s: %s", eid, exc)
                item = EvidenceItem(
                    id=eid,
                    kind="unknown",
                    title=eid,
                    text=_trim(block.content) if block else "",
                    found=block is not None,
                    note=f"lookup failed: {type(exc).__name__}",
                )
            items.append(item)
        return items

    def chunk(self, eid: str, block: DataBlock | None) -> EvidenceItem:
        chunk_id = eid.removeprefix("chunk:")
        record = self._chunks(chunk_id) if self._chunks else None
        source_id = str(record["source_id"]) if record else chunk_id.split(":", 1)[0]
        source = self.sources().get(source_id)
        page = record.get("page_start") if record else None
        url: str | None = None
        if source is not None:
            url = source.url
            if source.format == "pdf" and page:
                url = f"{url}#page={page}"
        if record is not None:
            text = str(record.get("text") or "")
        elif block is not None:  # the block's first line is metadata
            text = block.content.split("\n", 1)[-1]
        else:
            text = ""
        title = source.title if source else source_id
        paged = source is None or source.format == "pdf"  # HTML pages have no page numbers
        if page and paged:
            end = record.get("page_end") if record else None
            title += f", page {page}" if end in (None, page) else f", pages {page}-{end}"
        section = record.get("section") if record else None
        return EvidenceItem(
            id=eid,
            kind="chunk",
            title=title,
            text=_trim(text),
            found=record is not None or block is not None,
            url=url,
            source_id=source_id,
            page=int(page) if page else None,
            note=f"section: {section}" if section else None,
        )

    def kg(self, eid: str, block: DataBlock | None) -> EvidenceItem:
        _, label, key = ([*eid.split(":", 2), "", ""])[:3]
        text = _trim(block.content) if block else ""
        if label == "Query":
            return EvidenceItem(
                id=eid, kind="kg", title="Knowledge-graph query", text=text, found=block is not None
            )
        properties: dict[str, Any] | None = None
        note: str | None = None
        if self._kg_lookup is not None:
            try:
                props = self._kg_lookup(label, key)
                properties = {k: _clean(v) for k, v in sorted(props.items())} if props else None
                if props is None:
                    note = "node not found in the graph"
            except Exception as exc:
                note = f"graph lookup failed ({type(exc).__name__}); showing the retrieved text"
        title = f"{label} {key}"
        if properties:
            name = properties.get("name") or properties.get("title")
            if isinstance(name, str) and name:
                title = f"{label}: {name}"
            else:  # facts (reward rules, fees, ...) have no name: card and kind instead
                parts = [
                    str(properties[k])
                    for k in ("card_id", "category", "kind", "para")
                    if properties.get(k) not in (None, "")
                ]
                if parts:
                    title = f"{label}: {', '.join(parts)}"
        return EvidenceItem(
            id=eid,
            kind="kg",
            title=title,
            text=text,
            found=properties is not None or block is not None,
            properties=properties,
            note=note,
        )

    def sql(
        self, eid: str, block: DataBlock | None, *, user_id: str | None, sql: str | None
    ) -> EvidenceItem:
        _, table, key = ([*eid.split(":", 2), "", ""])[:3]
        if table == "query":
            text = _trim(block.content) if block else ""
            return EvidenceItem(
                id=eid,
                kind="sql",
                title="Query over your account data",
                text=text,
                found=block is not None,
                sql=block_sql(block.content) if block else sql,
            )
        title = f"{table} {key}"
        if user_id is None or not USER_ID.fullmatch(user_id):
            return EvidenceItem(
                id=eid, kind="sql", title=title, found=False, note="no cardholder selected"
            )
        reader = self.rows()
        row = reader.row(table, key, user_id) if reader is not None else None
        if row is None:
            return EvidenceItem(
                id=eid,
                kind="sql",
                title=title,
                found=False,
                sql=sql,
                note="not found in this cardholder's account data",
            )
        text = "; ".join(f"{k}: {'null' if v is None else v}" for k, v in row.items())
        return EvidenceItem(id=eid, kind="sql", title=title, text=text, row=row, sql=sql)


def neo4j_lookup(driver_factory: Callable[[], Any], settings: Any = None) -> KGLookup:
    """A read-only node lookup by label and key property (labels from ``KEY_PROPERTY`` only)."""
    from cardpilot.stores.neo4j import KEY_PROPERTY, run_read

    lock = threading.Lock()
    holder: dict[str, Any] = {}

    def lookup(label: str, key: str) -> dict[str, Any] | None:
        prop = KEY_PROPERTY.get(label)
        if prop is None:
            return None
        with lock:
            if "driver" not in holder:
                holder["driver"] = driver_factory()
            driver = holder["driver"]
        rows = run_read(
            driver,
            f"MATCH (n:`{label}` {{`{prop}`: $key}}) RETURN properties(n) AS props LIMIT 1",
            {"key": key},
            settings=settings,
        )
        return dict(rows[0]["props"]) if rows else None

    return lookup


__all__ = [
    "MAX_TEXT_CHARS",
    "ChunkIndex",
    "EvidenceItem",
    "EvidenceResolver",
    "ScopedRowReader",
    "SourceInfo",
    "block_sql",
    "neo4j_lookup",
    "producing_sql",
    "trace_sql",
]
