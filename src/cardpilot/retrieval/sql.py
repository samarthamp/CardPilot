"""Validated text-to-SQL over the DuckDB warehouse, scoped to one user.

The pipeline for one question:

1. **Generate** with the ``query_gen`` role (or the retriever's ``role``, e.g. ``mid`` for the
   E5 tier arms) and structured output ``{"sql", "explanation"}``.
   The system prompt (instructions + schema card + few-shot bank) is identical for every
   question, so Claude's prompt cache can reuse it; the user prompt holds only the question and
   the as-of date.
2. **Validate** with sqlglot (DuckDB dialect) before anything runs: one statement, a query
   (SELECT / WITH / set operation) and nothing else anywhere in the tree, only allow-listed
   warehouse tables (unqualified), no table functions or file reads, and a LIMIT capped at the
   row cap.
3. **Scope** in code: every user table the query names is shadowed by a CTE of the same name
   that keeps only this user's rows (``users``/``user_cards`` by ``user_id``, then the user's
   cards, then their statements); ``cards`` and ``merchants`` stay global. The CTE bodies read
   the base tables by fully qualified name, which the validator forbids in generated SQL.
4. **Execute** on a read-only connection with external access disabled and the configuration
   locked (no ATTACH, no file reads, no SET), with a timeout that interrupts the query.
5. **Retry once** (``max_retries``) on a validation or execution error, with the error appended
   to the user prompt.

Results carry evidence ids ``sql:<table>:<primary key>`` for every primary-key column in the
result (e.g. ``sql:transactions:t0001234``), or one query-level id ``sql:query:<hash>`` when the
result has none (aggregates).
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from functools import cache
from pathlib import Path
from typing import Any, Literal

import duckdb
import sqlglot
import yaml
from pydantic import BaseModel, Field
from sqlglot import exp

from cardpilot.config import SQLSettings, resolve_path
from cardpilot.llm.claude_cli import TokenUsage
from cardpilot.llm.client import LLMClient, LLMResult

PROMPT_VERSION = "sql-v1"
ROLE = "query_gen"  # default LLM role for query generation
DIALECT = "duckdb"

_HERE = Path(__file__).parent
SCHEMA_SPEC_PATH = _HERE / "sql_schema.yaml"
EXAMPLES_PATH = _HERE / "sql_examples.yaml"

USER_ID = re.compile(r"u\d{4,}")

Scope = Literal["user_id", "user_card_id", "statement_id", "global"]

# Primary key column → table, for evidence ids.
PRIMARY_KEYS: dict[str, str] = {
    "user_id": "users",
    "card_id": "cards",
    "user_card_id": "user_cards",
    "merchant_id": "merchants",
    "txn_id": "transactions",
    "statement_id": "statements",
    "line_id": "statement_lines",
    "payment_id": "payments",
}

# Anything other than a read-only query, anywhere in the tree.
_FORBIDDEN_NODES: tuple[type[exp.Expr], ...] = tuple(
    getattr(exp, name)
    for name in (
        "Insert",
        "Update",
        "Delete",
        "Merge",
        "Create",
        "Drop",
        "Alter",
        "TruncateTable",
        "Command",
        "Pragma",
        "Set",
        "Attach",
        "Detach",
        "Copy",
        "Use",
        "Describe",
        "Show",
        "Summarize",
        "Install",
        "Load",
        "Export",
        "Transaction",
        "Commit",
        "Rollback",
        "Placeholder",
        "Parameter",
        "Into",
    )
    if hasattr(exp, name)
)

# Function names that read files, other databases or engine internals (checked on every call,
# scalar or table). Table functions are rejected anyway; this also catches scalar forms.
_FORBIDDEN_FUNCTION = re.compile(
    r"^(read_\w*|\w*_scan|glob|query|query_table|sniff_csv|parquet_\w*|duckdb_\w*|pragma_\w*"
    r"|getenv|current_setting|which_secret|load_\w*|install_\w*|sqlite_\w*|postgres_\w*"
    r"|mysql_\w*|iceberg_\w*|delta_\w*|http\w*|json_execute_serialized_sql|enable_\w*"
    r"|disable_\w*|checkpoint|force_checkpoint|set_\w*)$",
    re.IGNORECASE,
)


class SQLValidationError(ValueError):
    """The generated SQL is not a safe, allow-listed, read-only query."""


class SQLExecutionError(RuntimeError):
    """The query failed or timed out in DuckDB."""


# ---------------------------------------------------------------------------------------------
# Schema spec, few-shot bank and the schema card
# ---------------------------------------------------------------------------------------------


class TableSpec(BaseModel):
    scope: Scope
    about: str
    columns: dict[str, str] = Field(default_factory=dict)
    samples: list[str] = Field(default_factory=list)  # columns whose distinct values are listed


class SchemaSpec(BaseModel):
    version: int
    tables: dict[str, TableSpec]
    conventions: list[str]


class Example(BaseModel):
    question: str
    sql: str


class ExampleBank(BaseModel):
    version: int
    examples: list[Example]


@cache
def load_schema_spec(path: Path = SCHEMA_SPEC_PATH) -> SchemaSpec:
    return SchemaSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


@cache
def load_examples(path: Path = EXAMPLES_PATH) -> ExampleBank:
    return ExampleBank.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    nullable: bool


def _columns(con: duckdb.DuckDBPyConnection, table: str) -> list[Column]:
    rows = con.execute(
        "SELECT column_name, data_type, is_nullable FROM information_schema.columns "
        "WHERE table_schema = 'main' AND table_name = ? ORDER BY ordinal_position",
        [table],
    ).fetchall()
    return [Column(str(name), str(dtype), nullable == "YES") for name, dtype, nullable in rows]


def _distinct_values(
    con: duckdb.DuckDBPyConnection, table: str, column: str, limit: int = 25
) -> list[str]:
    # Identifiers come from the hand-written spec, checked against information_schema.
    rows = con.execute(
        f'SELECT DISTINCT "{column}" FROM main."{table}" WHERE "{column}" IS NOT NULL '
        f"ORDER BY 1 LIMIT {limit + 1}"
    ).fetchall()
    values = [str(row[0]) for row in rows]
    return [*values[:limit], "..."] if len(values) > limit else values


def build_schema_card(con: duckdb.DuckDBPyConnection, spec: SchemaSpec) -> str:
    """The compact schema card: tables, typed columns with meanings, samples, conventions.

    Types, keys and sample values come from the live warehouse; meanings from ``spec``. Output
    is deterministic for a given warehouse, so the system prompt (and its cache key) is stable.
    """
    lines = ["## Tables (DuckDB)"]
    for table, tspec in spec.tables.items():
        columns = _columns(con, table)
        if not columns:
            continue
        lines.append(f"\n### {table}: {tspec.about}")
        for col in columns:
            notes: list[str] = []
            if PRIMARY_KEYS.get(col.name) == table:
                notes.append("PK")
            elif col.name in PRIMARY_KEYS:
                notes.append(f"-> {PRIMARY_KEYS[col.name]}")
            if col.nullable:
                notes.append("nullable")
            meaning = tspec.columns.get(col.name)
            if meaning:
                notes.append(meaning)
            if col.name in tspec.samples:
                values = _distinct_values(con, table, col.name)
                notes.append("values: " + ", ".join(values))
            suffix = f" -- {'; '.join(notes)}" if notes else ""
            lines.append(f"- {col.name} {col.type}{suffix}")
    lines.append("\n## Conventions")
    lines.extend(f"- {rule}" for rule in spec.conventions)
    return "\n".join(lines)


INSTRUCTIONS = f"""\
You write one DuckDB SQL query that answers a cardholder's question about their own credit
cards, from the warehouse described below. ({PROMPT_VERSION})

Rules:
- The tables already contain only the current user's data (their user row, cards, statements,
  transactions, statement lines and payments); cards and merchants are shared catalogs. Never
  filter on user_id and never ask which user is meant.
- Write exactly one read-only query: SELECT or WITH ... SELECT. Use only the tables listed
  below, unqualified (no schema or database prefix), and no table functions or file reads.
- Answer the question directly: aggregate in SQL rather than returning raw rows to be summed.
  Give money columns readable aliases ending in _inr. Keep results small (at most a few dozen
  rows); results are capped at {{row_cap}} rows.
- When the answer is a set of specific records, include their id columns unaliased (txn_id,
  statement_id, line_id, payment_id) so they can be cited.
- Resolve relative dates ("last quarter", "this year") against the date given with the
  question, then keep to the data window in the conventions.
- If the warehouse cannot answer the question (e.g. it asks about card rules, fees or
  regulations rather than the user's own records), return an empty sql string and say why in
  the explanation.
- explanation: one or two sentences on what the query computes and any assumption made.
"""


def build_system_prompt(card: str, bank: ExampleBank, *, row_cap: int) -> str:
    """Instructions + schema card + few-shot bank: static, identical for every question."""
    shots = "\n\n".join(f"Q: {ex.question}\n```sql\n{ex.sql.strip()}\n```" for ex in bank.examples)
    return (
        INSTRUCTIONS.replace("{row_cap}", str(row_cap))
        + "\n"
        + card
        + "\n\n## Examples (question -> SQL)\n\n"
        + shots
        + "\n"
    )


def build_user_prompt(question: str, as_of: date) -> str:
    return f"Today's date: {as_of.isoformat()}\nQuestion: {question.strip()}"


def build_retry_prompt(question: str, as_of: date, previous_sql: str, error: str) -> str:
    return (
        build_user_prompt(question, as_of)
        + f"\n\nYour previous query:\n```sql\n{previous_sql.strip()}\n```\n"
        + f"failed with this error:\n{error.strip()}\n\nWrite a corrected query."
    )


OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "sql": {
            "type": "string",
            "description": "One DuckDB SELECT query, or an empty string if not answerable.",
        },
        "explanation": {"type": "string"},
    },
    "required": ["sql", "explanation"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------------------------
# Validation and scoping
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ValidatedSQL:
    sql: str  # the query as it will run (normalised by sqlglot, LIMIT capped), before scoping
    tables: tuple[str, ...]  # allow-listed tables it reads, sorted
    limit_capped: bool  # True if the LIMIT was injected or lowered to the row cap
    tree: exp.Query


def _cte_names(tree: exp.Expr) -> set[str]:
    return {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}


def _function_name(node: exp.Func) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.name)
    return node.sql_name()


def _cap_limit(tree: exp.Query, row_cap: int) -> tuple[exp.Query, bool]:
    limit = tree.args.get("limit")
    if isinstance(limit, exp.Limit):
        value = limit.expression
        plain = not limit.args.get("limit_options")
        if plain and isinstance(value, exp.Literal) and value.is_int and int(value.name) <= row_cap:
            return tree, False
        limit.set("expression", exp.Literal.number(row_cap))
        limit.set("limit_options", None)
        return tree, True
    if limit is not None:  # e.g. FETCH FIRST: replace with a plain LIMIT
        tree.set("limit", None)
    return tree.limit(row_cap, copy=False), True


def validate_sql(sql: str, allowed_tables: Iterable[str], *, row_cap: int) -> ValidatedSQL:
    """Parse and check generated SQL; raise SQLValidationError with a model-readable reason."""
    allowed = {t.lower() for t in allowed_tables}
    text = sql.strip().rstrip(";").strip()
    if not text:
        raise SQLValidationError("empty query")
    try:
        statements = [s for s in sqlglot.parse(text, read=DIALECT) if s is not None]
    except sqlglot.errors.SqlglotError as exc:
        raise SQLValidationError(f"could not parse the SQL: {exc}") from exc
    if len(statements) != 1:
        raise SQLValidationError(f"exactly one statement is allowed, got {len(statements)}")
    tree = statements[0]
    if not isinstance(tree, exp.Query):
        raise SQLValidationError(
            f"only SELECT queries are allowed, got {tree.key.upper()} "
            "(no DDL, DML, ATTACH, COPY, PRAGMA, SET, INSTALL, LOAD or CALL)"
        )
    for node in tree.walk():
        if isinstance(node, _FORBIDDEN_NODES):
            raise SQLValidationError(f"{node.key.upper()} is not allowed in a read-only query")
        if isinstance(node, exp.Func) and _FORBIDDEN_FUNCTION.match(_function_name(node)):
            raise SQLValidationError(f"function {_function_name(node)}() is not allowed")

    ctes = _cte_names(tree)
    shadowing = sorted(ctes & allowed)
    if shadowing:
        raise SQLValidationError(
            f"CTE names must not reuse warehouse table names: {', '.join(shadowing)}"
        )
    tables: set[str] = set()
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            raise SQLValidationError(
                f"table functions are not allowed ({table.this.sql(DIALECT)[:60]}); "
                f"read only the warehouse tables: {', '.join(sorted(allowed))}"
            )
        name = table.name.lower()
        if table.args.get("db") or table.args.get("catalog"):
            raise SQLValidationError(
                f"qualified table names are not allowed ({table.sql(DIALECT)}); "
                "use the bare table name"
            )
        if name in ctes:
            continue
        if name not in allowed:
            raise SQLValidationError(
                f"table {table.name!r} is not available; allowed tables: "
                f"{', '.join(sorted(allowed))}"
            )
        tables.add(name)

    tree, capped = _cap_limit(tree, row_cap)
    return ValidatedSQL(
        sql=tree.sql(dialect=DIALECT),
        tables=tuple(sorted(tables)),
        limit_capped=capped,
        tree=tree,
    )


def _scope_body(table: str, scope: Scope, user_id: str, catalog: str) -> str:
    def q(name: str) -> str:
        return f'"{catalog}".main."{name}"'

    user = f"'{user_id}'"  # user_id is checked against USER_ID before it gets here
    cards = f"SELECT user_card_id FROM {q('user_cards')} WHERE user_id = {user}"
    if scope == "user_id":
        where = f"user_id = {user}"
    elif scope == "user_card_id":
        where = f"user_card_id IN ({cards})"
    elif scope == "statement_id":
        where = (
            f"statement_id IN (SELECT statement_id FROM {q('statements')} "
            f"WHERE user_card_id IN ({cards}))"
        )
    else:
        return f"SELECT * FROM {q(table)}"
    return f"SELECT * FROM {q(table)} WHERE {where}"


def scope_query(
    validated: ValidatedSQL, scopes: Mapping[str, Scope], user_id: str, catalog: str
) -> str:
    """Prepend one CTE per table the query reads, shadowing it with this user's rows only."""
    if not USER_ID.fullmatch(user_id):
        raise ValueError(f"invalid user id {user_id!r}")
    tree = validated.tree.copy()
    ctes = [
        exp.CTE(
            this=sqlglot.parse_one(
                _scope_body(table, scopes[table], user_id, catalog), read=DIALECT
            ),
            alias=exp.TableAlias(this=exp.to_identifier(table)),
        )
        for table in validated.tables
    ]
    if not ctes:
        return tree.sql(dialect=DIALECT)
    key = "with_" if "with_" in type(tree).arg_types else "with"
    existing = tree.args.get(key)
    if isinstance(existing, exp.With):
        existing.set("expressions", [*ctes, *existing.expressions])
    else:
        tree.set(key, exp.With(expressions=ctes))
    return tree.sql(dialect=DIALECT)


# ---------------------------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime | date):
        return value.isoformat()
    return value


@dataclass(frozen=True)
class QueryOutput:
    columns: list[str]
    rows: list[dict[str, Any]]
    exec_ms: float


class Warehouse:
    """A locked-down, read-only DuckDB connection to the warehouse (never the labels file)."""

    def __init__(self, path: Path) -> None:
        if path.stem.lower().startswith("labels"):
            raise ValueError(f"{path.name} is evaluation-only; the copilot never opens it")
        if not path.exists():
            raise FileNotFoundError(f"warehouse not found: {path} (run `make synth`)")
        self.path = path
        self.con = duckdb.connect(
            str(path),
            read_only=True,
            config={"enable_external_access": False, "lock_configuration": True},
        )
        row = self.con.execute("SELECT current_database()").fetchone()
        self.catalog = str(row[0]) if row else path.stem
        self._lock = threading.Lock()

    def tables(self) -> set[str]:
        rows = self.con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
        ).fetchall()
        return {str(r[0]) for r in rows}

    def execute(self, sql: str, *, timeout_s: float, max_rows: int) -> QueryOutput:
        """Run one query on a fresh cursor; interrupt it after ``timeout_s`` seconds."""
        with self._lock:
            cursor = self.con.cursor()
        outcome: dict[str, Any] = {}

        def work() -> None:
            try:
                cursor.execute(sql)
                outcome["columns"] = [d[0] for d in cursor.description or []]
                outcome["rows"] = cursor.fetchmany(max_rows)
            except Exception as exc:
                outcome["error"] = exc

        started = time.perf_counter()
        worker = threading.Thread(target=work, name="sql-exec", daemon=True)
        worker.start()
        worker.join(timeout_s)
        timed_out = worker.is_alive()
        if timed_out:
            cursor.interrupt()
            worker.join(5.0)
        exec_ms = (time.perf_counter() - started) * 1000.0
        cursor.close()
        if timed_out:
            raise SQLExecutionError(
                f"query timed out after {timeout_s:g}s; simplify it (fewer joins, aggregate)"
            )
        if "error" in outcome:
            error = outcome["error"]
            raise SQLExecutionError(f"{type(error).__name__}: {error}") from error
        columns: list[str] = outcome["columns"]
        rows = [
            {col: _jsonable(value) for col, value in zip(columns, row, strict=True)}
            for row in outcome["rows"]
        ]
        return QueryOutput(columns=columns, rows=rows, exec_ms=exec_ms)

    def close(self) -> None:
        self.con.close()


@cache
def get_warehouse(path: Path) -> Warehouse:
    """One shared Warehouse per file and process.

    DuckDB refuses a second connection to the same file with a different configuration, so
    other in-process readers (gold SQL in tests, evaluation) should use ``.con`` of this one.
    """
    return Warehouse(path)


# ---------------------------------------------------------------------------------------------
# The retriever
# ---------------------------------------------------------------------------------------------


class SQLAttempt(BaseModel):
    """One generate → validate → execute round."""

    sql: str  # as generated by the model
    explanation: str
    stage: Literal["ok", "declined", "validation", "execution"]
    error: str | None = None


class SQLResult(BaseModel):
    question: str
    user_id: str
    sql: str  # the validated query (LIMIT capped), as run inside the user-scoping CTEs
    executed_sql: str  # with the scoping CTEs
    explanation: str
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    truncated: bool  # the row cap may have cut the result
    evidence_ids: list[str]
    retried: bool
    attempts: list[SQLAttempt]
    error: str | None
    llm_calls: int
    cache_hits: int
    tokens: dict[str, int]  # in, out, cache_read, cache_write (contract names)
    notional_usd: float
    llm_ms: float
    exec_ms: float  # successful execution only
    prompt_version: str = PROMPT_VERSION

    @property
    def ok(self) -> bool:
        return self.error is None

    def as_context(self, max_rows: int = 50) -> str:
        """A compact text rendering for answer synthesis."""
        if self.error:
            return f"SQL failed: {self.error}"
        head = " | ".join(self.columns)
        body = [
            " | ".join("" if row[c] is None else str(row[c]) for c in self.columns)
            for row in self.rows[:max_rows]
        ]
        more = [f"... {self.row_count - max_rows} more rows"] if self.row_count > max_rows else []
        return "\n".join([f"SQL: {self.sql}", head, *body, *more])


def evidence_ids_for(
    columns: Sequence[str], rows: Sequence[Mapping[str, Any]], sql: str, user_id: str
) -> list[str]:
    """``sql:<table>:<pk>`` for each primary-key value in the result; else one query-level id.

    ``user_id`` columns are skipped (always the scoped user). The query-level id hashes the user
    and the validated SQL, so the same query for two users gives two ids.
    """
    ids: dict[str, None] = {}
    pk_columns = [c for c in columns if c in PRIMARY_KEYS and c != "user_id"]
    for row in rows:
        for column in pk_columns:
            value = row.get(column)
            if value is not None:
                ids[f"sql:{PRIMARY_KEYS[column]}:{value}"] = None
    if ids:
        return list(ids)
    digest = hashlib.sha256(f"{user_id}\n{sql}".encode()).hexdigest()[:12]
    return [f"sql:query:{digest}"]


def table_scopes(warehouse: Warehouse, spec: SchemaSpec) -> dict[str, Scope]:
    """The allow-listed tables (those in the spec that exist in the warehouse) and their scope."""
    present = warehouse.tables()
    return {name: t.scope for name, t in spec.tables.items() if name in present}


class SQLRetriever:
    """Text-to-SQL for one user: every query it runs can only see that user's rows."""

    def __init__(
        self,
        client: LLMClient,
        user_id: str,
        *,
        settings: SQLSettings,
        warehouse: Warehouse | None = None,
        spec: SchemaSpec | None = None,
        examples: ExampleBank | None = None,
        role: str = ROLE,
    ) -> None:
        if not USER_ID.fullmatch(user_id):
            raise ValueError(f"invalid user id {user_id!r} (expected e.g. u0001)")
        client.settings.role(role)  # fail fast on an unknown role
        self.client = client
        self.role = role
        self.user_id = user_id
        self.settings = settings
        self.warehouse = warehouse or get_warehouse(resolve_path(settings.warehouse_path))
        self.spec = spec or load_schema_spec()
        self.scopes: dict[str, Scope] = table_scopes(self.warehouse, self.spec)
        card = build_schema_card(self.warehouse.con, self.spec)
        self.system_prompt = build_system_prompt(
            card, examples or load_examples(), row_cap=settings.row_cap
        )

    def generate(self, prompt: str) -> tuple[str, str, float, LLMResult]:
        """One query-generation call (``self.role``) → (sql, explanation, llm_ms, LLMResult)."""
        request = self.client.request_for(
            self.role, prompt, system=self.system_prompt, json_schema=OUTPUT_SCHEMA
        )
        started = time.perf_counter()
        result = self.client.complete(request, role=self.role)
        llm_ms = (time.perf_counter() - started) * 1000.0
        payload = result.response.structured if isinstance(result.response.structured, dict) else {}
        return str(payload.get("sql") or ""), str(payload.get("explanation") or ""), llm_ms, result

    def ask(self, question: str) -> SQLResult:
        as_of = self.settings.as_of
        prompt = build_user_prompt(question, as_of)
        attempts: list[SQLAttempt] = []
        usage = TokenUsage()
        llm_calls = cache_hits = 0
        notional = llm_ms = exec_ms = 0.0
        final: tuple[ValidatedSQL, str, QueryOutput, str] | None = None
        error: str | None = None

        for _ in range(self.settings.max_retries + 1):
            sql, explanation, ms, llm_result = self.generate(prompt)
            llm_calls += 1
            cache_hits += int(llm_result.cache_hit)
            llm_ms += ms
            # Counted on cache hits too, so per-question costs do not depend on cache state.
            usage = usage + llm_result.response.usage
            notional += llm_result.response.notional_cost_usd
            if not sql.strip():
                attempts.append(SQLAttempt(sql="", explanation=explanation, stage="declined"))
                error = f"not answerable from the warehouse: {explanation}"
                break
            try:
                validated = validate_sql(sql, self.scopes, row_cap=self.settings.row_cap)
            except SQLValidationError as exc:
                error = f"validation: {exc}"
                attempts.append(
                    SQLAttempt(sql=sql, explanation=explanation, stage="validation", error=error)
                )
                prompt = build_retry_prompt(question, as_of, sql, error)
                continue
            executed = scope_query(validated, self.scopes, self.user_id, self.warehouse.catalog)
            try:
                output = self.warehouse.execute(
                    executed, timeout_s=self.settings.timeout_s, max_rows=self.settings.row_cap
                )
            except SQLExecutionError as exc:
                error = f"execution: {exc}"
                attempts.append(
                    SQLAttempt(sql=sql, explanation=explanation, stage="execution", error=error)
                )
                prompt = build_retry_prompt(question, as_of, validated.sql, error)
                continue
            exec_ms += output.exec_ms
            attempts.append(SQLAttempt(sql=sql, explanation=explanation, stage="ok"))
            final = (validated, executed, output, explanation)
            error = None
            break

        tokens = {
            "in": usage.input,
            "out": usage.output,
            "cache_read": usage.cache_read,
            "cache_write": usage.cache_creation,
        }
        common: dict[str, Any] = {
            "question": question,
            "user_id": self.user_id,
            "retried": len(attempts) > 1,
            "attempts": attempts,
            "llm_calls": llm_calls,
            "cache_hits": cache_hits,
            "tokens": tokens,
            "notional_usd": notional,
            "llm_ms": llm_ms,
            "exec_ms": exec_ms,
        }
        if final is None:
            last = attempts[-1] if attempts else None
            return SQLResult(
                sql=last.sql if last else "",
                executed_sql="",
                explanation=last.explanation if last else "",
                columns=[],
                rows=[],
                row_count=0,
                truncated=False,
                evidence_ids=[],
                error=error or "no query generated",
                **common,
            )
        validated, executed, output, explanation = final
        return SQLResult(
            sql=validated.sql,
            executed_sql=executed,
            explanation=explanation,
            columns=output.columns,
            rows=output.rows,
            row_count=len(output.rows),
            truncated=validated.limit_capped and len(output.rows) >= self.settings.row_cap,
            evidence_ids=evidence_ids_for(output.columns, output.rows, validated.sql, self.user_id),
            error=None,
            **common,
        )
