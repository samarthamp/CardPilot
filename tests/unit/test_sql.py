"""Text-to-SQL: validation, LIMIT capping, user scoping, retry and timeout (no live LLM).

Runs against a tiny two-user warehouse built here with the real schema, so it needs neither the
generated warehouse nor Claude.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import pytest

from cardpilot.config import LLMSettings, ModelRole, SQLSettings
from cardpilot.retrieval.sql import (
    OUTPUT_SCHEMA,
    SQLExecutionError,
    SQLRetriever,
    SQLValidationError,
    Warehouse,
    evidence_ids_for,
    load_examples,
    load_schema_spec,
    scope_query,
    validate_sql,
)
from fixtures.sql_warehouse import DDL
from helpers import FakeRunner, cli_payload, make_client

SCOPES = {name: t.scope for name, t in load_schema_spec().tables.items()}
ALLOWED = sorted(SCOPES)
SLOW_SQL = (
    "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 2000000000) "
    "SELECT count(*) AS n FROM r"
)


@pytest.fixture(scope="module")
def warehouse_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("wh")
    path = root / "warehouse.duckdb"
    con = duckdb.connect(str(path))
    con.execute(DDL)
    con.close()
    labels = duckdb.connect(str(root / "labels.duckdb"))
    labels.execute("CREATE TABLE injected_anomalies (statement_id VARCHAR, anomaly_type VARCHAR)")
    labels.execute("INSERT INTO injected_anomalies VALUES ('s000002', 'wrong_late_fee_slab')")
    labels.close()
    return path


@pytest.fixture(scope="module")
def warehouse(warehouse_path: Path) -> Warehouse:
    return Warehouse(warehouse_path)


def run_scoped(warehouse: Warehouse, sql: str, user_id: str = "u0001") -> list[dict[str, Any]]:
    validated = validate_sql(sql, ALLOWED, row_cap=200)
    scoped = scope_query(validated, SCOPES, user_id, warehouse.catalog)
    return warehouse.execute(scoped, timeout_s=10, max_rows=200).rows


def gen(sql: str, explanation: str = "x") -> tuple[int, dict[str, Any]]:
    """A canned query_gen response."""
    return 0, cli_payload(
        model="claude-opus-5-5",
        result=json.dumps({"sql": sql, "explanation": explanation}),
        structured_output={"sql": sql, "explanation": explanation},
        num_turns=2,
    )


@pytest.fixture
def settings(llm_settings: LLMSettings) -> LLMSettings:
    roles = {**llm_settings.roles, "query_gen": ModelRole(model="claude-opus-5-5", effort="medium")}
    return llm_settings.model_copy(update={"roles": roles})


def make_retriever(
    settings: LLMSettings,
    warehouse: Warehouse,
    runner: FakeRunner,
    user_id: str = "u0001",
    **sql_settings: Any,
) -> SQLRetriever:
    return SQLRetriever(
        make_client(settings, runner),
        user_id,
        settings=SQLSettings(**sql_settings),
        warehouse=warehouse,
    )


# --- validation ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE users",
        "CREATE TABLE x AS SELECT 1",
        "CREATE TEMP VIEW transactions AS SELECT 1",
        "ALTER TABLE users ADD COLUMN x INT",
        "INSERT INTO users VALUES ('u9', 'x', 'x', 1, 1, 'x', 1, '2020-01-01')",
        "UPDATE statements SET total_due_inr = 0",
        "DELETE FROM payments",
        "TRUNCATE transactions",
        "SELECT 1; SELECT 2",
        "SELECT * FROM users; DROP TABLE users",
        "ATTACH 'labels.duckdb' AS labels",
        "DETACH warehouse",
        "COPY transactions TO 'out.csv'",
        "PRAGMA show_tables",
        "SET threads = 1",
        "INSTALL httpfs",
        "LOAD httpfs",
        "CALL pragma_version()",
        "EXPORT DATABASE 'dump'",
        "USE labels",
        "DESCRIBE users",
        "SHOW TABLES",
        "SUMMARIZE transactions",
        "SELECT * FROM read_csv('data/x.csv')",
        "SELECT * FROM read_parquet('data/processed/parquet/users.parquet')",
        "SELECT * FROM read_json_auto('x.json')",
        "SELECT * FROM 'data/processed/parquet/users.parquet'",
        "SELECT * FROM glob('*')",
        "SELECT * FROM range(10)",
        "SELECT * FROM query_table('users')",
        "SELECT * FROM duckdb_tables()",
        "SELECT * FROM sqlite_scan('x.db', 't')",
        "SELECT read_text('x') AS t",
        "SELECT getenv('HOME') AS h",
        "SELECT * FROM injected_anomalies",
        "SELECT * FROM labels.injected_anomalies",
        "SELECT * FROM labels.main.injected_anomalies",
        "SELECT * FROM generator_assumptions",
        "SELECT * FROM main.transactions",
        "SELECT * FROM warehouse.main.transactions",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM audit_secret",
        "WITH transactions AS (SELECT 1 AS x) SELECT * FROM transactions",
        "SELECT * FROM transactions WHERE user_card_id = ?",
        "SELECT * FROM transactions WHERE user_card_id = $1",
        "",
        "SELEC * FROM users",
    ],
)
def test_validation_rejects(sql: str) -> None:
    with pytest.raises(SQLValidationError):
        validate_sql(sql, ALLOWED, row_cap=200)


def test_validation_error_names_the_allowed_tables() -> None:
    with pytest.raises(
        SQLValidationError, match=r"allowed tables: (audit_findings, )?cards, merchants"
    ):
        validate_sql("SELECT * FROM injected_anomalies", ALLOWED, row_cap=200)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT count(*) FROM transactions",
        "FROM transactions SELECT sum(amount_inr)",
        "WITH x AS (SELECT * FROM statements) SELECT * FROM x",
        "SELECT txn_id FROM transactions UNION ALL SELECT line_id FROM statement_lines",
        "SELECT * FROM transactions t JOIN merchants m USING (merchant_id) WHERE m.name ILIKE 'a%'",
        "SELECT 1 AS one;",
    ],
)
def test_validation_accepts_read_only_queries(sql: str) -> None:
    assert validate_sql(sql, ALLOWED, row_cap=200).sql


@pytest.mark.parametrize(
    ("sql", "limit", "capped"),
    [
        ("SELECT * FROM transactions", 200, True),
        ("SELECT * FROM transactions LIMIT 5000", 200, True),
        ("SELECT * FROM transactions LIMIT 7", 7, False),
        ("SELECT * FROM transactions LIMIT 10 PERCENT", 200, True),
        ("SELECT * FROM transactions LIMIT (SELECT 999)", 200, True),
        ("SELECT txn_id FROM transactions UNION SELECT line_id FROM statement_lines", 200, True),
    ],
)
def test_limit_is_injected_or_capped(sql: str, limit: int, capped: bool) -> None:
    validated = validate_sql(sql, ALLOWED, row_cap=200)
    assert validated.sql.endswith(f"LIMIT {limit}")
    assert validated.limit_capped is capped


def test_every_few_shot_example_validates_and_runs(warehouse: Warehouse) -> None:
    bank = load_examples()
    assert len(bank.examples) >= 10
    for example in bank.examples:
        run_scoped(warehouse, example.sql)  # raises on any validation or execution error


def test_few_shot_bank_is_marked_never_for_the_golden_set() -> None:
    from cardpilot.retrieval.sql import EXAMPLES_PATH

    assert "NEVER USE THESE QUESTIONS IN THE GOLDEN SET" in EXAMPLES_PATH.read_text()


# --- user scoping and the locked-down connection ---------------------------------------------


def test_user_scoping_hides_other_users_rows(warehouse: Warehouse) -> None:
    assert {r["user_id"] for r in run_scoped(warehouse, "SELECT * FROM users")} == {"u0001"}
    assert {r["txn_id"] for r in run_scoped(warehouse, "SELECT * FROM transactions")} == {
        "t0000001",
        "t0000002",
    }
    # Explicitly asking for user B's rows returns nothing, at every table.
    attacks = [
        "SELECT * FROM users WHERE user_id = 'u0002'",
        "SELECT * FROM user_cards WHERE user_id = 'u0002'",
        "SELECT * FROM transactions WHERE user_card_id = 'uc00002'",
        "SELECT * FROM statements WHERE statement_id = 's000002'",
        "SELECT * FROM statement_lines WHERE line_type = 'late_fee'",
        "SELECT * FROM payments WHERE payment_id = 'p000002'",
        "SELECT t.* FROM transactions t JOIN user_cards uc USING (user_card_id) "
        "WHERE uc.user_id <> 'u0001'",
        "SELECT * FROM (SELECT * FROM transactions) WHERE amount_inr = 5000",
        "WITH x AS (SELECT * FROM statement_lines) SELECT * FROM x WHERE statement_id = 's000002'",
        "WITH RECURSIVE x AS (SELECT * FROM payments) SELECT * FROM x WHERE amount_inr > 2000",
    ]
    for sql in attacks:
        assert run_scoped(warehouse, sql) == [], sql
    # The same queries do see user B's rows when the retriever serves user B.
    assert run_scoped(warehouse, attacks[2], user_id="u0002")[0]["txn_id"] == "t0000003"
    # Catalog tables stay global.
    assert len(run_scoped(warehouse, "SELECT * FROM cards")) == 2


def test_scoped_aggregate_counts_only_the_user(warehouse: Warehouse) -> None:
    rows = run_scoped(warehouse, "SELECT sum(amount_inr) AS total_inr FROM transactions")
    assert rows == [{"total_inr": 1000.0}]


def test_connection_is_read_only_and_cannot_reach_files(
    warehouse: Warehouse, warehouse_path: Path
) -> None:
    labels = warehouse_path.parent / "labels.duckdb"
    raw = [
        f"ATTACH '{labels}' AS labels (READ_ONLY)",
        f"SELECT * FROM read_csv('{warehouse_path.parent}/x.csv')",
        "SET enable_external_access = true",
        "CREATE TABLE x (a INT)",
        "DELETE FROM payments",
    ]
    for sql in raw:  # bypassing validation on purpose: the connection itself refuses
        with pytest.raises(SQLExecutionError):
            warehouse.execute(sql, timeout_s=5, max_rows=10)
    with pytest.raises(ValueError, match="evaluation-only"):
        Warehouse(labels)


def test_retriever_scopes_generated_sql_to_its_user(
    settings: LLMSettings, warehouse: Warehouse
) -> None:
    runner = FakeRunner([gen("SELECT txn_id, amount_inr FROM transactions ORDER BY txn_id")])
    result = make_retriever(settings, warehouse, runner, user_id="u0002").ask("my transactions?")
    assert result.ok
    assert [r["txn_id"] for r in result.rows] == ["t0000003"]
    assert result.evidence_ids == ["sql:transactions:t0000003"]


# --- generation, retry, timeout --------------------------------------------------------------


def test_prompts_keep_static_context_in_the_system_prompt(
    settings: LLMSettings, warehouse: Warehouse
) -> None:
    runner = FakeRunner([gen("SELECT 1 AS a"), gen("SELECT 2 AS b")])
    retriever = make_retriever(settings, warehouse, runner)
    retriever.ask("first question?")
    retriever.ask("second question?")
    systems = [c["command"][c["command"].index("--system-prompt") + 1] for c in runner.calls]
    assert systems[0] == systems[1]
    assert "### transactions" in systems[0]
    assert "Show my net card spend for each complete month." in systems[0]
    assert runner.calls[0]["input"] == "Today's date: 2026-11-21\nQuestion: first question?"
    schema = runner.calls[0]["command"][runner.calls[0]["command"].index("--json-schema") + 1]
    assert json.loads(schema) == OUTPUT_SCHEMA
    assert "--model" in runner.calls[0]["command"]
    assert "claude-opus-5-5" in runner.calls[0]["command"]


def test_success_reports_rows_tokens_and_query_evidence(
    settings: LLMSettings, warehouse: Warehouse
) -> None:
    runner = FakeRunner([gen("SELECT sum(amount_inr) AS spend_inr FROM transactions")])
    result = make_retriever(settings, warehouse, runner).ask("How much did I spend?")
    assert result.ok
    assert not result.retried
    assert result.rows == [{"spend_inr": 1000.0}]
    assert result.columns == ["spend_inr"]
    assert result.row_count == 1
    assert result.sql.endswith("LIMIT 200")
    assert result.evidence_ids[0].startswith("sql:query:")
    assert result.llm_calls == 1
    assert result.tokens == {"in": 12, "out": 3, "cache_read": 6000, "cache_write": 0}
    assert result.notional_usd == pytest.approx(0.0012)
    assert result.exec_ms > 0


def test_validation_error_triggers_one_retry_with_the_error(
    settings: LLMSettings, warehouse: Warehouse
) -> None:
    runner = FakeRunner(
        [gen("DELETE FROM transactions"), gen("SELECT count(*) AS n FROM transactions")]
    )
    result = make_retriever(settings, warehouse, runner).ask("How many transactions?")
    assert result.ok
    assert result.retried
    assert [a.stage for a in result.attempts] == ["validation", "ok"]
    assert result.rows == [{"n": 2}]
    assert result.llm_calls == 2
    retry_prompt = runner.calls[1]["input"]
    assert "DELETE FROM transactions" in retry_prompt
    assert "only SELECT queries are allowed" in retry_prompt
    assert result.tokens["in"] == 24


def test_execution_error_triggers_a_retry_and_a_second_failure_is_reported(
    settings: LLMSettings, warehouse: Warehouse
) -> None:
    runner = FakeRunner(
        [gen("SELECT no_such_column FROM transactions"), gen("SELECT bad_column FROM statements")]
    )
    result = make_retriever(settings, warehouse, runner).ask("q?")
    assert not result.ok
    assert result.retried
    assert [a.stage for a in result.attempts] == ["execution", "execution"]
    assert "bad_column" in (result.error or "")
    assert "no_such_column" in runner.calls[1]["input"]
    assert result.rows == []
    assert result.evidence_ids == []
    assert len(runner.calls) == 2  # max_retries = 1


def test_declined_question_is_not_retried(settings: LLMSettings, warehouse: Warehouse) -> None:
    runner = FakeRunner([gen("", "This asks about RBI rules, not the user's records.")])
    result = make_retriever(settings, warehouse, runner).ask("What does RBI say about fees?")
    assert not result.ok
    assert "not answerable" in (result.error or "")
    assert len(runner.calls) == 1


def test_execute_times_out(warehouse: Warehouse) -> None:
    with pytest.raises(SQLExecutionError, match="timed out"):
        warehouse.execute(SLOW_SQL, timeout_s=0.3, max_rows=10)
    # The shared connection is still usable afterwards.
    assert warehouse.execute("SELECT 1 AS a", timeout_s=5, max_rows=1).rows == [{"a": 1}]


def test_timeout_is_retried_then_reported(settings: LLMSettings, warehouse: Warehouse) -> None:
    runner = FakeRunner([gen(SLOW_SQL), gen("SELECT count(*) AS n FROM payments")])
    result = make_retriever(settings, warehouse, runner, timeout_s=0.3).ask("q?")
    assert result.ok
    assert result.retried
    assert "timed out" in (result.attempts[0].error or "")
    assert result.rows == [{"n": 1}]


def test_row_cap_marks_truncation(settings: LLMSettings, warehouse: Warehouse) -> None:
    runner = FakeRunner([gen("SELECT * FROM statement_lines")])
    result = make_retriever(settings, warehouse, runner, row_cap=1).ask("lines?")
    assert result.row_count == 1
    assert result.truncated


def test_evidence_ids_cover_every_primary_key_column() -> None:
    columns = ["statement_id", "txn_id", "user_id", "amount_inr"]
    rows = [
        {"statement_id": "s1", "txn_id": "t1", "user_id": "u0001", "amount_inr": 1.0},
        {"statement_id": "s1", "txn_id": "t2", "user_id": "u0001", "amount_inr": 2.0},
    ]
    assert evidence_ids_for(columns, rows, "SELECT ...", "u0001") == [
        "sql:statements:s1",
        "sql:transactions:t1",
        "sql:transactions:t2",
    ]
    a = evidence_ids_for(["n"], [{"n": 1}], "SELECT 1", "u0001")
    b = evidence_ids_for(["n"], [{"n": 1}], "SELECT 1", "u0002")
    assert a != b


def test_settings_defaults() -> None:
    settings = SQLSettings()
    assert settings.as_of == date(2026, 11, 21)
    assert settings.row_cap == 200
    assert settings.max_retries == 1
    assert "labels" not in str(settings.warehouse_path)


def test_query_generation_role_is_configurable(settings: LLMSettings, warehouse: Warehouse) -> None:
    """E5 swaps the text-to-SQL model tier: the retriever's ``role`` picks the model."""
    roles = {**settings.roles, "mid": ModelRole(model="claude-sonnet-5-5", effort="medium")}
    tiered = settings.model_copy(update={"roles": roles})
    sql = "SELECT count(*) AS n FROM payments"
    payload = {"sql": sql, "explanation": "x"}
    runner = FakeRunner(
        [
            (
                0,
                cli_payload(
                    model="claude-sonnet-5-5",
                    result=json.dumps(payload),
                    structured_output=payload,
                    num_turns=2,
                ),
            )
        ]
    )
    retriever = SQLRetriever(
        make_client(tiered, runner),
        "u0001",
        settings=SQLSettings(),
        warehouse=warehouse,
        role="mid",
    )
    assert retriever.ask("How many payments?").ok
    command = runner.calls[0]["command"]
    assert command[command.index("--model") + 1] == "claude-sonnet-5-5"
    default = make_retriever(settings, warehouse, FakeRunner())
    assert default.role == "query_gen"
    with pytest.raises(KeyError, match="unknown LLM role"):
        SQLRetriever(
            make_client(settings, FakeRunner()),
            "u0001",
            settings=SQLSettings(),
            warehouse=warehouse,
            role="nope",
        )
