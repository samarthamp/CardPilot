"""Graph retrieval over Neo4j: Cypher templates and validated Text2Cypher (E3).

Three modes, the E3 factor, kept as separate and comparable paths:

* ``templates``: the query-generation model (role ``query_gen`` unless the retriever is built
  with another ``role``, e.g. ``mid`` for the E5 tier arms) picks one template from
  :mod:`cardpilot.kg.templates` (or "none") and fills its parameters through structured output,
  with the entity linker's spans as hints. Parameters are validated against the graph's
  vocabulary; on a validation or execution error the model gets one retry with the error.
* ``text2cypher``: the ``query_gen`` model writes Cypher from a schema card. The query is
  validated before it reaches the database (:func:`validate_cypher`: a pure read, no procedure
  calls, bounded variable-length patterns, a capped LIMIT), then checked by Neo4j itself
  (``EXPLAIN`` must report query type ``r`` and no unknown labels, relationship types or
  properties), then run in a read transaction with a timeout. One retry with the error.
* ``both``: templates first; Text2Cypher only when no template fits or the template path fails.

Static context (instructions, template catalogue, vocabulary, schema card) is in the system
prompt, identical for every question, so Claude's prompt cache serves it; the user prompt holds
the question, the linked entities and the as-of date.

Results carry evidence ids ``kg:<Label>:<key>`` for every graph node a row names (returned
nodes, card ids, clause keys, fact ids, merchant ids, regulation ids) and, for clauses, the
``chunk:<chunk_id>`` ids of their text, so an answer can cite the passages the vector store
holds. The same extraction runs for both paths.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from cardpilot.agent.prompts import load_prompt
from cardpilot.agent.state import CHUNK_ID
from cardpilot.config import GraphSettings, KGSettings
from cardpilot.kg.templates import (
    NO_TEMPLATE,
    TEMPLATES,
    GraphVocabulary,
    Template,
    TemplateParamError,
    get_template,
    load_vocabulary,
    params_json_schema,
    render_catalogue,
    render_vocabulary,
    validate_params,
)
from cardpilot.llm.claude_cli import TokenUsage
from cardpilot.llm.client import LLMClient, LLMResult
from cardpilot.stores.neo4j import KEY_PROPERTY

ROLE = "query_gen"  # default LLM role for template selection and Text2Cypher
GraphMode = Literal["templates", "text2cypher", "both"]
GraphPath = Literal["template", "text2cypher"]

# Neo4j EXPLAIN warnings that mean the query names something the graph does not have.
UNKNOWN_NAME_STATUSES = frozenset({"01N50", "01N51", "01N52"})  # label, rel type, property


class CypherValidationError(ValueError):
    """Generated Cypher that is not a safe, bounded, read-only query."""


class CypherExecutionError(RuntimeError):
    """Neo4j rejected the query (syntax, not read-only, unknown names) or it failed/timed out."""


# ---------------------------------------------------------------------------------------------
# Validation of generated Cypher
# ---------------------------------------------------------------------------------------------

# Clauses and commands that write, change schema, administer the DBMS, switch databases, call
# procedures (no procedure is allow-listed) or run subqueries in their own transactions.
FORBIDDEN_KEYWORDS: tuple[str, ...] = (
    "CREATE",
    "MERGE",
    "DELETE",
    "DETACH",
    "SET",
    "REMOVE",
    "DROP",
    "LOAD",
    "FOREACH",
    "CALL",
    "INSERT",
    "USE",
    "SHOW",
    "TERMINATE",
    "ALTER",
    "GRANT",
    "DENY",
    "REVOKE",
)
_FORBIDDEN = re.compile(r"(?<![\w$])(" + "|".join(FORBIDDEN_KEYWORDS) + r")(?![\w])", re.I)
_NAMESPACES = re.compile(r"(?<![\w$])(apoc|dbms|db|gds|genai)\s*\.", re.I)
_PREFIX = re.compile(r"^\s*(EXPLAIN|PROFILE|CYPHER)\b", re.I)
_REL_OPEN = re.compile(r"-\s*\[")
_QUANTIFIER = re.compile(r"\*\s*(\d+)?\s*(?:(\.\.)\s*(\d+)?)?")
_QPP = (
    re.compile(r"\)\s*\{\s*\d*\s*,?\s*\d*\s*\}"),  # ((a)-->(b)){1,3}
    re.compile(r"(?:-|>)\s*(?:\+|\*|\{\s*\d*\s*,?\s*\d*\s*\})"),  # -[r]->{1,3}, -->+
    re.compile(
        r"\)\s*[+*]\s*(?=$|[(\-<,)]|\b(?:WHERE|RETURN|WITH|MATCH|OPTIONAL|UNION)\b)", re.I
    ),  # ((a)-->(b))+
)
_RETURN = re.compile(r"\bRETURN\b", re.I)
_UNION = re.compile(r"\bUNION(?:\s+ALL)?\b", re.I)
_TRAILING_LIMIT = re.compile(r"\bLIMIT\s+(.+?)\s*$", re.I | re.S)
MAX_QUERY_CHARS = 5000


@dataclass(frozen=True)
class ValidatedCypher:
    cypher: str  # as it will run (LIMIT injected or capped)
    limit_capped: bool


def mask_cypher(text: str) -> str:
    """Same-length copy with string contents blanked and comments turned into spaces.

    Keyword checks then run on code only: a keyword inside a string literal or a comment can
    neither trigger nor hide a rejection. Backtick-quoted names are rejected outright (nothing
    in this graph needs quoting, and quoting could hide a procedure namespace).
    """
    out = list(text)
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch in "'\"":
            j = i + 1
            while j < n and text[j] != ch:
                j += 2 if text[j] == "\\" else 1
            if j >= n:
                raise CypherValidationError("unterminated string literal")
            for k in range(i + 1, j):
                out[k] = "x" if text[k] != "\n" else "\n"
            i = j + 1
        elif ch == "`":
            raise CypherValidationError(
                "backtick-quoted names are not allowed; use plain labels and properties"
            )
        elif text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j == -1 else j
            out[i:j] = " " * (j - i)
            i = j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            if j == -1:
                raise CypherValidationError("unterminated /* comment")
            out[i : j + 2] = [c if c == "\n" else " " for c in text[i : j + 2]]
            i = j + 2
        else:
            i += 1
    return "".join(out)


def _closing_bracket(masked: str, start: int) -> int:
    depth = 0
    for k in range(start, len(masked)):
        if masked[k] == "[":
            depth += 1
        elif masked[k] == "]":
            depth -= 1
            if depth == 0:
                return k
    raise CypherValidationError("unbalanced [ in a relationship pattern")


def _check_var_length(masked: str, max_depth: int) -> None:
    for match in _REL_OPEN.finditer(masked):
        open_at = match.end() - 1
        body = masked[open_at + 1 : _closing_bracket(masked, open_at)]
        head = re.split(r"\{|\bWHERE\b", body, maxsplit=1, flags=re.I)[0]
        star = head.find("*")
        if star == -1:
            continue
        quant = _QUANTIFIER.match(head, star)
        if quant is None:  # pragma: no cover - the pattern always matches at a '*'
            raise CypherValidationError("could not read a variable-length quantifier")
        low, dots, high = quant.groups()
        bound = high if dots else low
        if bound is None:
            raise CypherValidationError(
                f"unbounded variable-length relationship [{head.strip()}]; give an upper "
                f"bound of at most {max_depth}, e.g. *1..{max_depth}"
            )
        if int(bound) > max_depth:
            raise CypherValidationError(
                f"variable-length relationship [{head.strip()}] goes deeper than {max_depth} "
                "hops; use a smaller upper bound"
            )


def _cap_branch(text: str, masked: str, start: int, end: int, row_cap: int) -> tuple[str, bool]:
    """Cap (or add) the trailing LIMIT of one UNION branch; returns its new text."""
    branch, mbranch = text[start:end], masked[start:end]
    stripped = len(mbranch.rstrip())
    returns = list(_RETURN.finditer(mbranch))
    if not returns:
        raise CypherValidationError("every query part must end in RETURN")
    tail = mbranch[returns[-1].end() : stripped]
    limit = _TRAILING_LIMIT.search(tail)
    if limit is not None:
        value = limit.group(1)
        if value.isdigit() and int(value) <= row_cap:
            return branch, False
        offset = returns[-1].end() + limit.start(1)
        return branch[:offset] + str(row_cap) + branch[stripped:], True
    return branch[:stripped] + f"\nLIMIT {row_cap}" + branch[stripped:], True


def validate_cypher(text: str, *, row_cap: int, max_depth: int) -> ValidatedCypher:
    """Check generated Cypher; raise CypherValidationError with a model-readable reason."""
    cypher = text.strip()
    if cypher.endswith(";"):
        cypher = cypher[:-1].rstrip()
    if not cypher:
        raise CypherValidationError("empty query")
    if len(cypher) > MAX_QUERY_CHARS:
        raise CypherValidationError(f"query longer than {MAX_QUERY_CHARS} characters")
    masked = mask_cypher(cypher)
    if ";" in masked:
        raise CypherValidationError("exactly one statement is allowed (no ';')")
    if _PREFIX.match(masked):
        raise CypherValidationError("do not prefix the query with EXPLAIN, PROFILE or CYPHER")
    if bad := _FORBIDDEN.search(masked):
        raise CypherValidationError(
            f"{bad.group(1).upper()} is not allowed: only read queries (MATCH, OPTIONAL MATCH, "
            "WITH, UNWIND, WHERE, RETURN, ORDER BY, LIMIT, UNION); no writes, procedure calls "
            "or subquery CALLs"
        )
    if bad := _NAMESPACES.search(masked):
        raise CypherValidationError(f"{bad.group(1)}.* functions and procedures are not allowed")
    if "$" in masked:
        raise CypherValidationError("write literal values; $parameters are not supplied")
    for pattern in _QPP:
        if pattern.search(masked):
            raise CypherValidationError(
                "quantified path patterns are not allowed; use a bounded variable-length "
                f"relationship such as -[:PART_OF*1..{max_depth}]->"
            )
    _check_var_length(masked, max_depth)

    # Cap the trailing LIMIT of every UNION branch.
    bounds = [0, *(p for m in _UNION.finditer(masked) for p in (m.start(), m.end())), len(cypher)]
    pieces: list[str] = []
    capped = False
    for k in range(0, len(bounds), 2):
        start, end = bounds[k], bounds[k + 1]
        piece, was_capped = _cap_branch(cypher, masked, start, end, row_cap)
        capped |= was_capped
        pieces.append(piece)
        if k + 2 < len(bounds):
            pieces.append(cypher[end : bounds[k + 2]])
    return ValidatedCypher("".join(pieces), capped)


# ---------------------------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Explained:
    query_type: str  # 'r' read, 'rw', 'w', 's' (schema)
    warnings: tuple[str, ...]  # unknown labels / relationship types / properties


@dataclass(frozen=True)
class RawResult:
    keys: list[str]
    records: list[list[Any]]  # raw driver values (nodes, dates, ...)
    truncated: bool
    db_ms: float


class GraphExecutor(Protocol):
    def explain(self, cypher: str, *, timeout_s: float) -> Explained: ...

    def run(
        self, cypher: str, params: Mapping[str, Any], *, timeout_s: float, max_rows: int
    ) -> RawResult: ...

    def query(self, cypher: str) -> list[dict[str, Any]]: ...


class Neo4jExecutor:
    """Read-only access: EXPLAIN in a READ session, execution in a read transaction."""

    def __init__(self, driver: Any, settings: KGSettings) -> None:
        self.driver = driver
        self.settings = settings

    def _session(self) -> Any:
        return self.driver.session(database=self.settings.database, default_access_mode="READ")

    def explain(self, cypher: str, *, timeout_s: float) -> Explained:
        from neo4j import Query
        from neo4j.exceptions import Neo4jError

        try:
            with self._session() as session:
                summary = session.run(Query("EXPLAIN " + cypher, timeout=timeout_s)).consume()
        except Neo4jError as exc:
            raise CypherExecutionError(f"Neo4j rejected the query: {exc.message}") from exc
        warnings = tuple(
            str(status.status_description)
            for status in summary.gql_status_objects
            if status.gql_status in UNKNOWN_NAME_STATUSES
        )
        return Explained(str(summary.query_type), warnings)

    def run(
        self, cypher: str, params: Mapping[str, Any], *, timeout_s: float, max_rows: int
    ) -> RawResult:
        from neo4j import unit_of_work
        from neo4j.exceptions import Neo4jError

        @unit_of_work(timeout=timeout_s)
        def work(tx: Any) -> tuple[list[str], list[list[Any]]]:
            result = tx.run(cypher, dict(params))
            keys = list(result.keys())
            records: list[list[Any]] = []
            for record in result:
                records.append(list(record.values()))
                if len(records) > max_rows:
                    break
            result.consume()
            return keys, records

        started = time.perf_counter()
        try:
            with self._session() as session:
                keys, records = session.execute_read(work)
        except Neo4jError as exc:
            raise CypherExecutionError(f"{exc.code}: {exc.message}") from exc
        db_ms = (time.perf_counter() - started) * 1000.0
        return RawResult(keys, records[:max_rows], len(records) > max_rows, db_ms)

    def query(self, cypher: str) -> list[dict[str, Any]]:
        from cardpilot.stores.neo4j import run_read

        return run_read(self.driver, cypher, settings=self.settings)


# ---------------------------------------------------------------------------------------------
# Results: JSON-safe rows and evidence ids
# ---------------------------------------------------------------------------------------------


@dataclass
class _Evidence:
    vocab: GraphVocabulary
    kg: dict[str, None] = field(default_factory=dict)
    chunks: dict[str, None] = field(default_factory=dict)

    def node(self, labels: Sequence[str], props: Mapping[str, Any]) -> None:
        for label in labels:
            key_prop = KEY_PROPERTY.get(label)
            if key_prop and props.get(key_prop) is not None:
                self.kg[f"kg:{label}:{props[key_prop]}"] = None
                if label == "Clause":
                    self.clause(str(props[key_prop]))
                return

    def clause(self, key: str) -> None:
        info = self.vocab.clauses.get(key)
        for chunk in info.chunk_ids if info else ():
            self.chunks[f"chunk:{chunk}"] = None

    def string(self, value: str) -> None:
        vocab = self.vocab
        if value in vocab.clauses:
            self.kg[f"kg:Clause:{value}"] = None
            self.clause(value)
        elif value in vocab.cards:
            self.kg[f"kg:Card:{value}"] = None
        elif value in vocab.fact_labels:
            self.kg[f"kg:{vocab.fact_labels[value]}:{value}"] = None
        elif value in vocab.merchant_ids:
            self.kg[f"kg:Merchant:{value}"] = None
        elif value in vocab.all_regulations:
            self.kg[f"kg:Regulation:{value}"] = None
        elif CHUNK_ID.fullmatch(value):
            self.chunks[f"chunk:{value}"] = None

    def ids(self) -> list[str]:
        return [*self.kg, *self.chunks]


def _jsonable(value: Any, evidence: _Evidence, max_chars: int) -> Any:
    """A JSON-safe copy of a driver value, recording evidence ids on the way."""
    from neo4j.graph import Node, Path, Relationship

    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        evidence.string(value)
        return value if len(value) <= max_chars else value[: max_chars - 1] + "…"
    if isinstance(value, Node):
        props = dict(value.items())
        evidence.node(sorted(value.labels), props)
        return {
            "_labels": sorted(value.labels),
            **{k: _jsonable(v, evidence, max_chars) for k, v in sorted(props.items())},
        }
    if isinstance(value, Relationship):
        props = dict(value.items())
        return {
            "_type": value.type,
            **{k: _jsonable(v, evidence, max_chars) for k, v in sorted(props.items())},
        }
    if isinstance(value, Path):
        return {
            "nodes": [_jsonable(n, evidence, max_chars) for n in value.nodes],
            "relationships": [_jsonable(r, evidence, max_chars) for r in value.relationships],
        }
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v, evidence, max_chars) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v, evidence, max_chars) for v in value]
    iso = getattr(value, "iso_format", None)
    if callable(iso):
        return str(iso())
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def rows_and_evidence(
    keys: Sequence[str], records: Sequence[Sequence[Any]], vocab: GraphVocabulary, max_chars: int
) -> tuple[list[dict[str, Any]], list[str]]:
    """JSON-safe rows and the evidence ids they name (kg ids first, then chunk ids)."""
    evidence = _Evidence(vocab)
    rows = [
        {
            key: _jsonable(value, evidence, max_chars)
            for key, value in zip(keys, record, strict=True)
        }
        for record in records
    ]
    return rows, evidence.ids()


# ---------------------------------------------------------------------------------------------
# Schema card
# ---------------------------------------------------------------------------------------------

LABEL_ORDER: tuple[str, ...] = (
    "Issuer",
    "Card",
    "Network",
    "Fee",
    "Term",
    "Benefit",
    "RewardRule",
    "Category",
    "Merchant",
    "Regulation",
    "Clause",
    "Topic",
)
LABEL_NOTES: dict[str, str] = {
    "Issuer": "a card-issuing bank or NBFC",
    "Card": "a credit card product",
    "Network": "card network",
    "Fee": "one catalog fact about a card's charge (several facts per kind are possible)",
    "Term": "one catalog fact about a card's terms (minimum due, interest-free days, point value)",
    "Benefit": "one catalog fact about a card benefit (lounge tiers are separate facts)",
    "RewardRule": "one reward-earning rule of a card",
    "Category": "spend category",
    "Merchant": "a merchant from the synthetic warehouse; brand groups outlets",
    "Regulation": "an RBI direction, circular or amendment",
    "Clause": "one paragraph or sub-item of a regulation, in one version",
    "Topic": "regulation topic (fixed vocabulary)",
}
PROPERTY_NOTES: dict[tuple[str, str], str] = {
    ("Fee", "amount_inr"): "INR (joining, annual, add-on, redemption fees)",
    ("Fee", "pct"): "percent (forex_markup; finance_charge per pct_period; cash_advance_fee)",
    ("Fee", "min_inr"): "minimum fee in INR (cash_advance_fee)",
    ("Fee", "slabs"): "JSON string: late-fee slabs [{min_due_inr, max_due_inr, fee_inr}]",
    ("Fee", "waiver_spend_inr"): "annual fee waived at this annual spend",
    ("Fee", "value"): "JSON string of the raw catalog value",
    ("Term", "value_inr"): "rupee value of one reward point (reward_point_value)",
    ("Term", "pct_of_outstanding"): "minimum amount due, percent of outstanding",
    ("Term", "min_days"): "interest-free period, minimum days",
    ("Term", "max_days"): "interest-free period, maximum days",
    ("Benefit", "visits"): "lounge visits per period (0 = none)",
    ("Benefit", "spend_condition_inr"): "spend needed for this benefit tier",
    ("RewardRule", "rate"): "cashback percent, or points/miles per per_inr rupees",
    ("RewardRule", "per_inr"): "rupees per `rate` points (null for cashback percent)",
    ("RewardRule", "merchants"): "named merchants; non-empty = applies only at them",
    ("RewardRule", "category"): "same as the APPLIES_TO category",
    ("Clause", "key"): "<source_id>#<para>, or <source_id>#<para>@<first day> for other versions",
    ("Clause", "source_id"): "the regulation the paragraph belongs to",
    ("Clause", "text_source_id"): "the document that prints this version's text",
    ("Clause", "version_of"): "base key, set on non-base versions",
    ("Clause", "effective_from"): "date: first day in force",
    ("Clause", "effective_to"): "date: last day in force (null = still in force)",
    ("Clause", "effective_to_scope"): "who effective_to applies to (else: everyone)",
    ("Clause", "chunk_ids"): "ids of the text chunks holding this clause (cite them)",
    ("Clause", "change_in_2025"): "'removed' for 2022 clauses dropped by the 2025 Directions",
    ("Clause", "new_since_2022"): "true for 2025 clauses with no 2022 predecessor",
    ("Clause", "text_scope"): "'amended provisions only' when the version text is partial",
    ("Regulation", "applies_to"): "scope of its supersession (e.g. commercial banks)",
}
# Low-cardinality properties whose values are listed in the card.
SAMPLED: tuple[tuple[str, str], ...] = (
    ("Card", "segment"),
    ("Fee", "kind"),
    ("Fee", "pct_period"),
    ("Term", "kind"),
    ("Benefit", "kind"),
    ("Benefit", "period"),
    ("RewardRule", "earn_type"),
    ("RewardRule", "cap_period"),
    ("Clause", "source_id"),
    ("Clause", "change_in_2025"),
)
SAMPLED_REL: tuple[tuple[str, str], ...] = (
    ("GOVERNED_BY", "role"),
    ("SUCCEEDED_BY", "change"),
    ("AMENDED_BY", "change"),
)
_HIDDEN_PROPS = frozenset({"link_id", "prompt_version", "model", "flags", "extracted"})


def build_schema_card(run: Callable[[str], list[dict[str, Any]]], vocab: GraphVocabulary) -> str:
    """Labels with counts, keys and properties; relationships; sample values; vocabulary."""
    lines = ["### Node labels (key property first)"]
    for label in LABEL_ORDER:
        rows = run(f"MATCH (n:{label}) UNWIND keys(n) AS k RETURN k, count(*) AS n ORDER BY k")
        count = run(f"MATCH (n:{label}) RETURN count(n) AS n")[0]["n"]
        if not count:
            continue
        key = KEY_PROPERTY[label]
        props = [str(r["k"]) for r in rows if r["k"] != key and r["k"] not in _HIDDEN_PROPS]
        lines.append(f"\n#### {label} ({count} nodes): {LABEL_NOTES[label]}")
        lines.append(f"- {key} (key)")
        for prop in props:
            note = PROPERTY_NOTES.get((label, prop))
            if (label, prop) in SAMPLED:
                values = [
                    str(r["v"])
                    for r in run(
                        f"MATCH (n:{label}) WHERE n.{prop} IS NOT NULL "
                        f"RETURN DISTINCT n.{prop} AS v ORDER BY v"
                    )
                ]
                note = (note + "; " if note else "") + "values: " + ", ".join(values)
            lines.append(f"- {prop}" + (f": {note}" if note else ""))
    lines.append("\n### Relationships")
    rels = run(
        "MATCH (a)-[r]->(b) RETURN labels(a)[0] AS a, type(r) AS t, labels(b)[0] AS b, "
        "count(*) AS n ORDER BY t, a, b"
    )
    rel_props = {
        str(r["t"]): sorted(str(k) for k in r["ks"] if k not in _HIDDEN_PROPS)
        for r in run(
            "MATCH ()-[r]->() UNWIND keys(r) AS k WITH type(r) AS t, collect(DISTINCT k) AS ks "
            "RETURN t, ks ORDER BY t"
        )
    }
    for r in rels:
        props = rel_props.get(str(r["t"]), [])
        shown = f" {{{', '.join(props)}}}" if props else ""
        lines.append(f"- (:{r['a']})-[:{r['t']}{shown}]->(:{r['b']})  ({r['n']})")
    for rel, prop in SAMPLED_REL:
        values = [
            str(r["v"])
            for r in run(
                f"MATCH ()-[r:{rel}]->() WHERE r.{prop} IS NOT NULL "
                f"RETURN DISTINCT r.{prop} AS v ORDER BY v"
            )
        ]
        if values:
            lines.append(f"- {rel}.{prop} values: {', '.join(values)}")
    return "\n".join(lines) + "\n\n" + render_vocabulary(vocab)


# ---------------------------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------------------------


class Linker(Protocol):
    def link(self, text: str, *, use_embedding: bool = True) -> Sequence[Any]: ...


def render_entities(spans: Sequence[Any]) -> str:
    """One line per linked span: kind, id, the words matched, method and score."""
    if not spans:
        return "(none found)"
    lines = []
    for span in spans:
        meta = getattr(span, "meta", {}) or {}
        extra = f", {meta['relation']}" if meta.get("relation") else ""
        lines.append(
            f'- {span.kind}: {span.id} ("{span.text}", {span.method} {span.score:.2f}{extra})'
        )
    return "\n".join(lines)


TEXT2CYPHER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "cypher": {
            "type": "string",
            "description": "One read-only Cypher query, or an empty string if not answerable.",
        },
        "explanation": {"type": "string"},
    },
    "required": ["cypher", "explanation"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------------------------


class GraphAttempt(BaseModel):
    """One generate -> validate -> execute round on one path."""

    path: GraphPath
    template_id: str | None = None
    params: dict[str, Any] | None = None
    cypher: str = ""
    explanation: str = ""
    stage: Literal["ok", "declined", "validation", "execution"]
    error: str | None = None


class GraphResult(BaseModel):
    question: str
    as_of: date
    mode: GraphMode
    path: GraphPath | None  # the path whose query produced the rows (None: nothing ran)
    template_id: str | None
    params: dict[str, Any] | None
    cypher: str  # the query as executed
    explanation: str
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    truncated: bool
    evidence_ids: list[str]
    linked_entities: list[dict[str, Any]]
    fell_back: bool  # mode "both" moved on to Text2Cypher
    retried: bool
    attempts: list[GraphAttempt]
    error: str | None
    llm_calls: int
    cache_hits: int
    tokens: dict[str, int]  # in, out, cache_read, cache_write (contract names)
    notional_usd: float
    llm_ms: float
    db_ms: float
    prompt_version: int = 1
    meta: dict[str, Any] = Field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None

    def as_context(self, max_rows: int = 30) -> str:
        """A compact text rendering for answer synthesis."""
        if self.error:
            return f"Graph query failed: {self.error}"
        head = (
            f"Template {self.template_id} {json.dumps(self.params, sort_keys=True)}"
            if self.path == "template"
            else f"Cypher: {self.cypher}"
        )
        body = [json.dumps(row, ensure_ascii=False, sort_keys=True) for row in self.rows[:max_rows]]
        more = [f"... {self.row_count - max_rows} more rows"] if self.row_count > max_rows else []
        if not self.rows:
            body = ["(no rows)"]
        return "\n".join([head, *body, *more])


@dataclass
class _Tally:
    usage: TokenUsage = field(default_factory=TokenUsage)
    calls: int = 0
    hits: int = 0
    notional: float = 0.0
    llm_ms: float = 0.0
    db_ms: float = 0.0

    def add(self, result: LLMResult, ms: float) -> None:
        self.calls += 1
        self.hits += int(result.cache_hit)
        self.llm_ms += ms
        # Counted on cache hits too, so per-question costs do not depend on cache state.
        self.usage = self.usage + result.response.usage
        self.notional += result.response.notional_cost_usd

    def tokens(self) -> dict[str, int]:
        u = self.usage
        return {
            "in": u.input,
            "out": u.output,
            "cache_read": u.cache_read,
            "cache_write": u.cache_creation,
        }


@dataclass
class _Outcome:
    """What one path produced."""

    attempts: list[GraphAttempt]
    raw: RawResult | None = None
    template_id: str | None = None
    params: dict[str, Any] | None = None
    cypher: str = ""
    explanation: str = ""
    declined: bool = False
    error: str | None = None


# ---------------------------------------------------------------------------------------------
# The retriever
# ---------------------------------------------------------------------------------------------


class GraphRetriever:
    """Answer a question from the knowledge graph by template, by Text2Cypher, or both.

    One instance may serve several threads: the system prompts and the entity linker are built
    lazily, once, under a lock (:meth:`prepare` builds them up front).
    """

    def __init__(
        self,
        client: LLMClient | None,
        *,
        settings: GraphSettings,
        executor: GraphExecutor,
        vocabulary: GraphVocabulary | None = None,
        linker: Linker | None = None,
        schema_card: str | None = None,
        templates: Sequence[Template] = TEMPLATES,
        role: str = ROLE,
    ) -> None:
        if client is not None:
            client.settings.role(role)  # fail fast on an unknown role
        self.client = client
        self.role = role
        self.settings = settings
        self.executor = executor
        self.vocab = vocabulary or load_vocabulary(executor.query)
        self._linker = linker
        self._schema_card = schema_card
        self.templates = tuple(templates)
        version = settings.prompt_version
        self._p_tsys = load_prompt("graph_templates_system", version)
        self._p_tuser = load_prompt("graph_templates", version)
        self._p_tretry = load_prompt("graph_templates_retry", version)
        self._p_csys = load_prompt("text2cypher_system", version)
        self._p_cuser = load_prompt("text2cypher", version)
        self._p_cretry = load_prompt("text2cypher_retry", version)
        self._template_system: str | None = None
        self._cypher_system: str | None = None
        # Guards the lazy builds below (re-entrant: none of them calls another today, but a
        # nested call must not deadlock).
        self._build_lock = threading.RLock()

    def prepare(self) -> None:
        """Build both system prompts now (the Text2Cypher one reads the schema card from
        Neo4j), so no timed question pays for it."""
        _ = self.template_system_prompt, self.cypher_system_prompt

    # -- prompts ----------------------------------------------------------------------------

    @property
    def template_system_prompt(self) -> str:
        prompt = self._template_system
        if prompt is None:
            with self._build_lock:
                if self._template_system is None:
                    self._template_system = self._p_tsys.render(
                        catalogue=render_catalogue(self.templates),
                        vocabulary=render_vocabulary(self.vocab),
                    )
                prompt = self._template_system
        return prompt

    @property
    def cypher_system_prompt(self) -> str:
        prompt = self._cypher_system
        if prompt is None:
            with self._build_lock:
                if self._cypher_system is None:
                    card = self._schema_card or build_schema_card(self.executor.query, self.vocab)
                    self._cypher_system = self._p_csys.render(
                        schema_card=card,
                        row_cap=str(self.settings.row_cap),
                        max_depth=str(self.settings.max_depth),
                    )
                prompt = self._cypher_system
        return prompt

    @property
    def linker(self) -> Linker:
        linker = self._linker
        if linker is None:
            with self._build_lock:
                if self._linker is None:
                    from cardpilot.kg.link import EntityLinker

                    if self.settings.link_embedding:
                        self._linker = EntityLinker.from_project()
                    else:
                        self._linker = EntityLinker.from_project(encoder_factory=None)
                linker = self._linker
        return linker

    def link(self, question: str) -> list[Any]:
        return list(self.linker.link(question, use_embedding=self.settings.link_embedding))

    # -- LLM --------------------------------------------------------------------------------

    def _call(
        self, system: str, prompt: str, schema: Mapping[str, Any], tally: _Tally
    ) -> dict[str, Any]:
        if self.client is None:
            raise RuntimeError("this GraphRetriever has no LLM client (templates only)")
        request = self.client.request_for(self.role, prompt, system=system, json_schema=schema)
        started = time.perf_counter()
        result = self.client.complete(request, role=self.role)
        tally.add(result, (time.perf_counter() - started) * 1000.0)
        payload = result.response.structured
        return payload if isinstance(payload, dict) else {}

    # -- execution ----------------------------------------------------------------------------

    def _execute(self, cypher: str, params: Mapping[str, Any], tally: _Tally) -> RawResult:
        raw = self.executor.run(
            cypher,
            params,
            timeout_s=self.settings.timeout_s,
            max_rows=self.settings.row_cap,
        )
        tally.db_ms += raw.db_ms
        return raw

    def run_template(
        self, template_id: str, params: Mapping[str, Any], *, as_of: date | None = None
    ) -> tuple[dict[str, Any], RawResult]:
        """Validate and run one template directly (no LLM); returns (params, raw result)."""
        template = get_template(template_id)
        values = validate_params(template, params, self.vocab, as_of=as_of or self.settings.as_of)
        raw = self._execute(template.cypher, {**values, "row_cap": self.settings.row_cap}, _Tally())
        return values, raw

    def check_cypher(self, cypher: str) -> ValidatedCypher:
        """The Text2Cypher safety path, without the LLM: :func:`validate_cypher` (pure read,
        bounded depth, capped LIMIT), then Neo4j's own ``EXPLAIN`` (query type ``r`` and no
        unknown labels, relationship types or properties). Raises
        :class:`CypherValidationError` or :class:`CypherExecutionError` (EXPLAIN failed)."""
        validated = validate_cypher(
            cypher, row_cap=self.settings.row_cap, max_depth=self.settings.max_depth
        )
        explained = self.executor.explain(validated.cypher, timeout_s=self.settings.timeout_s)
        if explained.query_type != "r":
            raise CypherValidationError(
                f"Neo4j classifies the query as {explained.query_type!r}, not read-only"
            )
        if explained.warnings:
            raise CypherValidationError("; ".join(explained.warnings))
        return validated

    def run_cypher(self, cypher: str) -> tuple[ValidatedCypher, RawResult]:
        """Check (:meth:`check_cypher`) and run caller-written Cypher in a read transaction
        (no LLM); returns (the validated query as run, the raw result)."""
        validated = self.check_cypher(cypher)
        return validated, self._execute(validated.cypher, {}, _Tally())

    # -- paths ------------------------------------------------------------------------------

    def _template_path(self, question: str, as_of: date, entities: str, tally: _Tally) -> _Outcome:
        schema = params_json_schema(self.templates)
        prompt = self._p_tuser.render(
            question=question.strip(), as_of=as_of.isoformat(), entities=entities
        )
        out = _Outcome(attempts=[])
        for _ in range(self.settings.max_retries + 1):
            payload = self._call(self.template_system_prompt, prompt, schema, tally)
            template_id = str(payload.get("template_id") or NO_TEMPLATE)
            raw_params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
            reason = str(payload.get("reason") or "")
            attempt = GraphAttempt(
                path="template",
                template_id=template_id,
                params=dict(raw_params or {}),
                explanation=reason,
                stage="ok",
            )
            out.attempts.append(attempt)
            if template_id == NO_TEMPLATE:
                attempt.stage = "declined"
                out.declined, out.error = True, f"no template fits: {reason}"
                return out
            try:
                template = next(t for t in self.templates if t.id == template_id)
                values = validate_params(template, raw_params, self.vocab, as_of=as_of)
            except (StopIteration, TemplateParamError) as exc:
                message = (
                    str(exc)
                    if not isinstance(exc, StopIteration)
                    else (f"unknown template {template_id!r}")
                )
                attempt.stage, attempt.error = "validation", f"validation: {message}"
                out.error = attempt.error
                prompt = self._retry_prompt(
                    self._p_tretry, question, as_of, entities, payload, attempt.error
                )
                continue
            attempt.params, attempt.cypher = values, template.cypher
            try:
                raw = self._execute(
                    template.cypher, {**values, "row_cap": self.settings.row_cap}, tally
                )
            except CypherExecutionError as exc:
                attempt.stage, attempt.error = "execution", f"execution: {exc}"
                out.error = attempt.error
                prompt = self._retry_prompt(
                    self._p_tretry, question, as_of, entities, payload, attempt.error
                )
                continue
            out.raw, out.template_id, out.params = raw, template_id, values
            out.cypher, out.explanation, out.error = template.cypher, reason, None
            return out
        return out

    def _cypher_path(self, question: str, as_of: date, entities: str, tally: _Tally) -> _Outcome:
        prompt = self._p_cuser.render(
            question=question.strip(), as_of=as_of.isoformat(), entities=entities
        )
        out = _Outcome(attempts=[])
        for _ in range(self.settings.max_retries + 1):
            payload = self._call(self.cypher_system_prompt, prompt, TEXT2CYPHER_SCHEMA, tally)
            cypher = str(payload.get("cypher") or "")
            explanation = str(payload.get("explanation") or "")
            attempt = GraphAttempt(
                path="text2cypher", cypher=cypher, explanation=explanation, stage="ok"
            )
            out.attempts.append(attempt)
            if not cypher.strip():
                attempt.stage = "declined"
                out.declined, out.error = True, f"not answerable from the graph: {explanation}"
                return out
            try:
                validated = self.check_cypher(cypher)
            except (CypherValidationError, CypherExecutionError) as exc:
                stage: Literal["validation", "execution"] = (
                    "validation" if isinstance(exc, CypherValidationError) else "execution"
                )
                attempt.stage, attempt.error = stage, f"{stage}: {exc}"
                out.error = attempt.error
                prompt = self._retry_prompt(
                    self._p_cretry, question, as_of, entities, cypher, attempt.error
                )
                continue
            try:
                raw = self._execute(validated.cypher, {}, tally)
            except CypherExecutionError as exc:
                attempt.stage, attempt.error = "execution", f"execution: {exc}"
                out.error = attempt.error
                prompt = self._retry_prompt(
                    self._p_cretry, question, as_of, entities, validated.cypher, attempt.error
                )
                continue
            out.raw, out.cypher, out.explanation, out.error = (
                raw,
                validated.cypher,
                explanation,
                None,
            )
            return out
        return out

    @staticmethod
    def _retry_prompt(
        prompt: Any, question: str, as_of: date, entities: str, previous: Any, error: str
    ) -> str:
        shown = previous if isinstance(previous, str) else json.dumps(previous, sort_keys=True)
        rendered: str = prompt.render(
            question=question.strip(),
            as_of=as_of.isoformat(),
            entities=entities,
            previous=shown.strip(),
            error=error.strip(),
        )
        return rendered

    # -- entry point --------------------------------------------------------------------------

    def ask(
        self, question: str, *, as_of: date | None = None, mode: GraphMode | None = None
    ) -> GraphResult:
        if self.client is None:  # fail before loading the entity linker
            raise RuntimeError("this GraphRetriever has no LLM client (templates only)")
        as_of = as_of or self.settings.as_of
        mode = mode or self.settings.mode
        spans = self.link(question)
        entities = render_entities(spans)
        tally = _Tally()
        outcomes: list[tuple[GraphPath, _Outcome]] = []
        if mode in ("templates", "both"):
            outcomes.append(("template", self._template_path(question, as_of, entities, tally)))
        fell_back = False
        if mode == "text2cypher" or (mode == "both" and outcomes[-1][1].raw is None):
            fell_back = mode == "both"
            outcomes.append(("text2cypher", self._cypher_path(question, as_of, entities, tally)))
        path, final = outcomes[-1]
        attempts = [a for _, o in outcomes for a in o.attempts]
        common: dict[str, Any] = {
            "question": question,
            "as_of": as_of,
            "mode": mode,
            "linked_entities": [
                s.model_dump() if hasattr(s, "model_dump") else dict(vars(s)) for s in spans
            ],
            "fell_back": fell_back,
            "retried": any(len(o.attempts) > 1 for _, o in outcomes),
            "attempts": attempts,
            "llm_calls": tally.calls,
            "cache_hits": tally.hits,
            "tokens": tally.tokens(),
            "notional_usd": tally.notional,
            "llm_ms": tally.llm_ms,
            "db_ms": tally.db_ms,
            "prompt_version": self.settings.prompt_version,
        }
        if final.raw is None:
            errors = [o.error for _, o in outcomes if o.error]
            return GraphResult(
                path=None,
                template_id=final.attempts[-1].template_id if final.attempts else None,
                params=final.attempts[-1].params if final.attempts else None,
                cypher=final.attempts[-1].cypher if final.attempts else "",
                explanation=final.attempts[-1].explanation if final.attempts else "",
                columns=[],
                rows=[],
                row_count=0,
                truncated=False,
                evidence_ids=[],
                error=" | ".join(errors) or "no query produced",
                **common,
            )
        rows, evidence = rows_and_evidence(
            final.raw.keys, final.raw.records, self.vocab, self.settings.max_text_chars
        )
        return GraphResult(
            path=path,
            template_id=final.template_id,
            params=final.params,
            cypher=final.cypher,
            explanation=final.explanation,
            columns=final.raw.keys,
            rows=rows,
            row_count=len(rows),
            truncated=final.raw.truncated,
            evidence_ids=evidence,
            error=None,
            **common,
        )


def open_retriever(
    client: LLMClient, *, settings: GraphSettings | None = None, kg: KGSettings | None = None
) -> tuple[GraphRetriever, Callable[[], None]]:
    """A retriever on the configured Neo4j, and a function that closes its driver."""
    from cardpilot.config import get_settings
    from cardpilot.stores.neo4j import get_driver

    config = get_settings()
    kg = kg or config.kg
    driver = get_driver(kg)
    driver.verify_connectivity()
    retriever = GraphRetriever(
        client, settings=settings or config.graph, executor=Neo4jExecutor(driver, kg)
    )
    return retriever, driver.close


__all__ = [
    "TEXT2CYPHER_SCHEMA",
    "CypherExecutionError",
    "CypherValidationError",
    "Explained",
    "GraphAttempt",
    "GraphExecutor",
    "GraphMode",
    "GraphResult",
    "GraphRetriever",
    "Neo4jExecutor",
    "RawResult",
    "ValidatedCypher",
    "build_schema_card",
    "mask_cypher",
    "open_retriever",
    "render_entities",
    "rows_and_evidence",
    "validate_cypher",
]
