"""The demo API: SSE event order and format, validation, error events, evidence
resolution and user scoping. Fake pipelines only: no models, no Docker, no LLM calls."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar

import duckdb
import pytest
from fastapi.testclient import TestClient

from cardpilot.agent.pipeline import Pipeline, PipelineResult
from cardpilot.agent.state import Answer
from cardpilot.api.app import MAX_QUESTION_CHARS, create_app
from cardpilot.api.client import parse_sse
from cardpilot.api.evidence import (
    EvidenceResolver,
    ScopedRowReader,
    SourceInfo,
    block_sql,
    producing_sql,
)
from cardpilot.api.service import CopilotService, StageHooks, api_llm_settings, quota_error
from cardpilot.config import LLMSettings
from cardpilot.guardrails.wrap import DataBlock
from cardpilot.llm.claude_cli import CLIRequest
from cardpilot.llm.client import QuotaPausedError
from cardpilot.retrieval.sql import Scope, Warehouse
from helpers import FakeRunner, make_client, rate_limited_payload, session_limit_payload

QUERY_SQL = "SELECT txn_id, amount_inr FROM transactions WHERE amount_inr > 100"

# ---------------------------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------------------------


class _Decision:
    stores: ClassVar[list[str]] = ["vector", "sql"]
    sub_questions: ClassVar[dict[str, str]] = {
        "vector": "food delivery rewards",
        "sql": "my food orders",
    }
    out_of_scope = False


class _Router:
    name = "fake"

    def route(self, question: str, *, user_id: str | None = None) -> _Decision:
        return _Decision()


class _Outcome:
    def __init__(self, status: str, ids: list[str]) -> None:
        self.status = status
        self.evidence_ids = ids


class _Retrievers:
    def vector(self, query: str) -> _Outcome:
        return _Outcome("ok", ["chunk:doc-a:structural:0001"])

    def graph(self, query: str) -> _Outcome:
        return _Outcome("ok", ["kg:Card:hdfc-millennia"])

    def sql(self, query: str, user_id: str | None) -> _Outcome:
        return _Outcome("ok", ["sql:transactions:t1"])


class _Synth:
    def __init__(self) -> None:
        self.seen: list[DataBlock] = []

    def synthesize(self, question: str, blocks: Sequence[DataBlock], **kw: Any) -> str:
        self.seen = list(blocks)
        return "ok"


BLOCKS = [
    DataBlock(source="chunk:doc-a:structural:0001", content="document: doc-a | page 3\nFive pct."),
    DataBlock(source="kg:Card:hdfc-millennia", content="card: HDFC Millennia"),
    DataBlock(
        source="sql:query:abc123",
        content="SQL query over the cardholder's own account data (already limited):\n"
        f"{QUERY_SQL}\nWhat it computes: big orders\nResult: 1 row.",
    ),
    DataBlock(source="sql:transactions:t1", content="txn_id: t1; amount_inr: 500"),
    DataBlock(source="sql:transactions:t2", content="txn_id: t2; amount_inr: 900"),
]


class FakePipeline:
    """Goes through router -> retrievers -> synthesizer like the routed arms."""

    def __init__(
        self,
        arm: str,
        *,
        citations: Sequence[str] = ("chunk:doc-a:structural:0001",),
        error: Exception | None = None,
    ) -> None:
        self.arm = arm
        self.router = _Router()
        self.retrievers = _Retrievers()
        self.synthesizer = _Synth()
        self.citations = list(citations)
        self.error = error
        self.calls: list[tuple[str, str | None]] = []

    def run(self, question: str, *, user_id: str | None = None) -> PipelineResult:
        self.calls.append((question, user_id))
        self.router.route(question, user_id=user_id)
        self.retrievers.vector(question)
        self.retrievers.sql(question, user_id)
        if self.error is not None:
            raise self.error
        self.synthesizer.synthesize(question, BLOCKS, allowed_ids=self.citations)
        return PipelineResult(
            answer=Answer(answer="Millennia earns most.", value=42.5, citations=self.citations),
            route=["vector", "sql"],
            evidence_ids=[b.source for b in BLOCKS],
            llm_calls=3,
            notional_usd=0.0123,
            trace=[
                {"step": "redact", "redactions": {}},
                {
                    "step": "route",
                    "router": "fake",
                    "stores": ["vector", "sql"],
                    "sub_questions": _Decision.sub_questions,
                    "ranking": [],
                },
                {"step": "sql", "status": "ok", "sql": QUERY_SQL, "query": "q", "attempts": []},
            ],
        )


@pytest.fixture
def warehouse(tmp_path: Path) -> Warehouse:
    path = tmp_path / "wh.duckdb"
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE users (user_id VARCHAR PRIMARY KEY, persona VARCHAR, city VARCHAR)")
    con.execute("INSERT INTO users VALUES ('u0001','salaried','Pune'),('u0002','student','Agra')")
    con.execute("CREATE TABLE cards (card_id VARCHAR PRIMARY KEY, name VARCHAR)")
    con.execute("INSERT INTO cards VALUES ('hdfc-millennia','HDFC Millennia')")
    con.execute(
        "CREATE TABLE user_cards (user_card_id VARCHAR PRIMARY KEY, user_id VARCHAR, "
        "card_id VARCHAR)"
    )
    con.execute(
        "INSERT INTO user_cards VALUES ('uc1','u0001','hdfc-millennia'),"
        "('uc2','u0002','hdfc-millennia')"
    )
    con.execute(
        "CREATE TABLE transactions (txn_id VARCHAR PRIMARY KEY, user_card_id VARCHAR, "
        "amount_inr DECIMAL(12,2))"
    )
    con.execute("INSERT INTO transactions VALUES ('t1','uc1',500), ('t2','uc2',900)")
    con.close()
    return Warehouse(path)


SCOPES: dict[str, Scope] = {
    "users": "user_id",
    "cards": "global",
    "user_cards": "user_id",
    "transactions": "user_card_id",
}


def make_resolver(warehouse: Warehouse, kg_calls: list[tuple[str, str]] | None = None) -> Any:
    chunks = {
        "doc-a:structural:0001": {
            "chunk_id": "doc-a:structural:0001",
            "source_id": "doc-a",
            "text": "Five percent cashback on Swiggy and Zomato.",
            "page_start": 3,
            "page_end": 3,
            "section": "Rewards",
        }
    }
    sources = {
        "doc-a": SourceInfo(
            title="HDFC Millennia MITC", url="https://bank.example/a.pdf", format="pdf"
        )
    }

    def kg_lookup(label: str, key: str) -> dict[str, Any] | None:
        if kg_calls is not None:
            kg_calls.append((label, key))
        if (label, key) == ("Card", "hdfc-millennia"):
            return {"card_id": key, "name": "HDFC Millennia", "embedding": [0.1] * 384}
        return None

    return EvidenceResolver(
        chunks=chunks.get,
        sources=lambda: sources,
        kg_lookup=kg_lookup,
        rows=lambda: ScopedRowReader(warehouse, SCOPES),
    )


USERS = [
    {"user_id": "u0001", "label": "u0001 · salaried"},
    {"user_id": "u0002", "label": "u0002 · student"},
]


def make_service(
    warehouse: Warehouse,
    factory: Callable[[str], Pipeline] | None = None,
    built: list[str] | None = None,
) -> CopilotService:
    def default_factory(arm: str) -> Pipeline:
        if built is not None:
            built.append(arm)
        return FakePipeline(arm)

    return CopilotService(
        factory=factory or default_factory,
        resolver=make_resolver(warehouse),
        users=lambda: USERS,
        disabled=lambda arm: "A6 is disabled: not trained" if arm == "A6" else None,
    )


def ask(client: TestClient, **payload: Any) -> list[tuple[str, dict[str, Any]]]:
    body = {"question": "Which card is best?", "user_id": "u0001", **payload}
    with client.stream("POST", "/ask", json=body) as response:
        assert response.status_code == 200, response.read()
        assert response.headers["content-type"].startswith("text/event-stream")
        return list(parse_sse(response.iter_lines()))


# ---------------------------------------------------------------------------------------------
# Event stream
# ---------------------------------------------------------------------------------------------


def test_events_arrive_in_order_with_json_payloads(warehouse: Warehouse) -> None:
    client = TestClient(create_app(make_service(warehouse)))
    events = ask(client, arm="a5", thread_id="t-1")
    kinds = [e for e, _ in events]

    assert kinds[0] == "status"
    assert events[0][1]["stage"] == "start"
    assert kinds[-1] == "status"
    assert events[-1][1]["stage"] == "done"
    first_answer = kinds.index("answer")
    assert all(k == "status" for k in kinds[:first_answer])
    assert kinds[first_answer:-1] == ["answer", "evidence", "trace"]
    stages = [d["stage"] for e, d in events[:first_answer]]
    # Stages stream from the hooks, in pipeline order.
    assert stages.index("route") < stages.index("vector") < stages.index("synthesis")
    route = next(d for e, d in events if e == "status" and d.get("stores"))
    assert route["sub_questions"]["sql"] == "my food orders"

    answer = events[first_answer][1]
    assert answer["answer"] == "Millennia earns most."
    assert answer["value"] == 42.5
    assert answer["citations"] == ["chunk:doc-a:structural:0001"]
    assert answer["abstained"] is False
    assert answer["arm"] == "A5"
    # thread_id is echoed on the start, answer and done events.
    assert {events[0][1]["thread_id"], answer["thread_id"], events[-1][1]["thread_id"]} == {"t-1"}

    trace = dict(events)["trace"]
    assert trace["route"] == ["vector", "sql"]
    assert trace["llm_calls"] == 3
    assert trace["notional_usd"] == pytest.approx(0.0123)
    assert trace["sql"][0]["sql"] == QUERY_SQL
    assert trace["sub_questions"]["vector"] == "food delivery rewards"
    assert trace["steps"][0].startswith("redact")


def test_missing_thread_id_gets_one(warehouse: Warehouse) -> None:
    client = TestClient(create_app(make_service(warehouse)))
    events = ask(client)
    thread = events[0][1]["thread_id"]
    assert thread
    assert dict(events)["answer"]["thread_id"] == thread


def test_arms_build_lazily_once(warehouse: Warehouse) -> None:
    built: list[str] = []
    client = TestClient(create_app(make_service(warehouse, built=built)))
    assert built == []
    assert client.get("/health").json()["loaded_arms"] == []
    ask(client)
    ask(client)
    ask(client, arm="A1")
    assert built == ["A5", "A1"]
    arms = {a["id"]: a for a in client.get("/arms").json()}
    assert arms["A5"]["default"]
    assert arms["A5"]["loaded"]
    assert not arms["A6"]["enabled"]
    assert "not trained" in arms["A6"]["disabled_reason"]
    assert len(arms) == 9


def test_users_endpoint(warehouse: Warehouse) -> None:
    client = TestClient(create_app(make_service(warehouse)))
    assert client.get("/users").json() == USERS


# ---------------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        ({"user_id": "alice"}, 422),
        ({"user_id": "u01"}, 422),
        ({"user_id": "u0001; DROP TABLE users"}, 422),
        ({"user_id": "u9999"}, 422),  # well-formed but unknown
        ({"arm": "A10"}, 422),
        ({"arm": "A6"}, 400),  # untrained: disabled
        ({"question": ""}, 422),
        ({"question": "   "}, 422),
        ({"question": "x" * (MAX_QUESTION_CHARS + 1)}, 422),
        ({"thread_id": "bad thread id!"}, 422),
        ({"extra": 1}, 422),
    ],
)
def test_bad_requests_are_rejected_before_streaming(
    warehouse: Warehouse, payload: dict[str, Any], status: int
) -> None:
    built: list[str] = []
    client = TestClient(create_app(make_service(warehouse, built=built)))
    body = {"question": "Which card?", "user_id": "u0001", **payload}
    response = client.post("/ask", json=body)
    assert response.status_code == status
    assert built == []
    if status == 400:
        assert "disabled" in response.json()["detail"]


# ---------------------------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------------------------


def test_exception_becomes_an_error_event(warehouse: Warehouse) -> None:
    def factory(arm: str) -> Pipeline:
        return FakePipeline(arm, error=RuntimeError("neo4j down"))

    client = TestClient(create_app(make_service(warehouse, factory=factory)))
    events = ask(client)
    assert events[-1][0] == "error"
    assert events[-1][1]["kind"] == "internal"
    assert "neo4j down" in events[-1][1]["message"]
    assert "answer" not in [e for e, _ in events]


def test_build_failure_becomes_an_error_event(warehouse: Warehouse) -> None:
    def factory(arm: str) -> Pipeline:
        raise FileNotFoundError("warehouse not found")

    client = TestClient(create_app(make_service(warehouse, factory=factory)))
    events = ask(client)
    assert events[-1][0] == "error"
    assert "warehouse not found" in events[-1][1]["message"]


def test_quota_pause_becomes_an_error_event_with_the_reset_time(warehouse: Warehouse) -> None:
    exc = QuotaPausedError(
        "usage limit reached; it resets at 2026-11-22 19:10 IST. Resume the run after that (x)"
    )

    def factory(arm: str) -> Pipeline:
        return FakePipeline(arm, error=exc)

    client = TestClient(create_app(make_service(warehouse, factory=factory)))
    events = ask(client)
    kind, data = events[-1]
    assert kind == "error"
    assert data["kind"] == "quota"
    assert data["resets_at"] == "2026-11-22 19:10 IST"


def test_quota_error_without_reset_time() -> None:
    data = quota_error(QuotaPausedError("still rate-limited after waiting 0s; resume later"))
    assert data["kind"] == "quota"
    assert data["resets_at"] is None


def test_api_client_never_sleeps_on_a_usage_window(llm_settings: LLMSettings) -> None:
    settings = api_llm_settings(llm_settings)
    assert settings.backoff.wait_for_reset is False
    assert llm_settings.backoff.wait_for_reset is True  # the original is untouched
    request = CLIRequest(prompt="hi", model="claude-sonnet-5-5")

    sleeps: list[float] = []
    client = make_client(settings, FakeRunner([(1, session_limit_payload())]), sleeps)
    with pytest.raises(QuotaPausedError, match="resets at"):
        client.complete(request)
    assert sleeps == []

    sleeps = []
    client = make_client(settings, FakeRunner([(1, rate_limited_payload())]), sleeps)
    with pytest.raises(QuotaPausedError):
        client.complete(request)
    assert sleeps == []


# ---------------------------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------------------------


def test_evidence_events_resolve_every_store(warehouse: Warehouse) -> None:
    cites = [
        "chunk:doc-a:structural:0001",
        "kg:Card:hdfc-millennia",
        "sql:transactions:t1",
        "sql:query:abc123",
    ]

    def factory(arm: str) -> Pipeline:
        return FakePipeline(arm, citations=cites)

    client = TestClient(create_app(make_service(warehouse, factory=factory)))
    evidence = [d for e, d in ask(client) if e == "evidence"]
    by_id = {d["id"]: d for d in evidence}
    assert [d["n"] for d in evidence] == [1, 2, 3, 4]

    chunk = by_id["chunk:doc-a:structural:0001"]
    assert chunk["kind"] == "chunk"
    assert chunk["url"] == "https://bank.example/a.pdf#page=3"
    assert chunk["title"] == "HDFC Millennia MITC, page 3"
    assert "Swiggy" in chunk["text"]

    node = by_id["kg:Card:hdfc-millennia"]
    assert node["properties"]["name"] == "HDFC Millennia"
    assert node["properties"]["embedding"] == "[384 numbers]"
    assert node["title"] == "Card: HDFC Millennia"

    row = by_id["sql:transactions:t1"]
    assert row["found"]
    assert row["row"]["txn_id"] == "t1"
    assert row["row"]["amount_inr"] == 500.0
    assert row["sql"] == QUERY_SQL  # the query whose result held it

    query = by_id["sql:query:abc123"]
    assert query["sql"] == QUERY_SQL
    assert "big orders" in query["text"]


def test_another_users_row_is_never_returned(warehouse: Warehouse) -> None:
    # t2 belongs to u0002. Even if a citation named it (and a block held it), u0001 never sees it.
    def factory(arm: str) -> Pipeline:
        return FakePipeline(arm, citations=["sql:transactions:t2", "sql:user_cards:uc2"])

    client = TestClient(create_app(make_service(warehouse, factory=factory)))
    evidence = [d for e, d in ask(client, user_id="u0001") if e == "evidence"]
    assert len(evidence) == 2
    for item in evidence:
        assert item["found"] is False
        assert item["row"] is None
        assert "900" not in item["text"]

    # The same citation for its owner resolves.
    evidence = [d for e, d in ask(client, user_id="u0002") if e == "evidence"]
    assert evidence[0]["row"]["txn_id"] == "t2"


def test_scoped_reader_uses_the_text_to_sql_scope(warehouse: Warehouse) -> None:
    reader = ScopedRowReader(warehouse, SCOPES)
    sql = reader.lookup_sql("transactions", "t1", "u0001")
    assert "u0001" in sql
    assert "user_cards" in sql
    assert reader.row("transactions", "t1", "u0001") is not None
    assert reader.row("transactions", "t1", "u0002") is None
    assert reader.row("cards", "hdfc-millennia", "u0002") is not None  # global table
    # A hostile key stays a literal.
    assert reader.row("transactions", "t1' OR '1'='1", "u0001") is None
    with pytest.raises(ValueError, match="no keyed table"):
        reader.lookup_sql("statement_lines_x", "1", "u0001")
    with pytest.raises(ValueError, match="invalid user id"):
        reader.lookup_sql("transactions", "t1", "u1' OR 1=1")


def test_resolver_degrades_without_lookups() -> None:
    resolver = EvidenceResolver()
    items = resolver.resolve(
        ["chunk:doc-b:fixed:0002", "kg:Query:abc", "kg:Fee:f1", "sql:transactions:t1", "odd:1"],
        user_id=None,
        blocks=[
            DataBlock(source="chunk:doc-b:fixed:0002", content="document: doc-b\nPassage text."),
            DataBlock(source="kg:Query:abc", content="template: t1"),
        ],
    )
    chunk, query, fee, row, odd = items
    assert chunk.text == "Passage text."
    assert chunk.url is None
    assert chunk.found
    assert query.text == "template: t1"
    assert fee.found is False
    assert row.found is False
    assert row.note == "no cardholder selected"
    assert odd.kind == "unknown"


def test_kg_lookup_failure_falls_back_to_the_block() -> None:
    def broken(label: str, key: str) -> dict[str, Any] | None:
        raise ConnectionError("down")

    resolver = EvidenceResolver(kg_lookup=broken)
    [item] = resolver.resolve(
        ["kg:Card:x"], user_id="u0001", blocks=[DataBlock(source="kg:Card:x", content="card x")]
    )
    assert item.found
    assert item.text == "card x"
    assert "lookup failed" in (item.note or "")


def test_producing_sql_follows_block_order() -> None:
    assert block_sql(BLOCKS[2].content) == QUERY_SQL
    assert producing_sql(BLOCKS) == {
        "sql:transactions:t1": QUERY_SQL,
        "sql:transactions:t2": QUERY_SQL,
    }


# ---------------------------------------------------------------------------------------------
# Hooks
# ---------------------------------------------------------------------------------------------


def test_hooks_only_observe() -> None:
    pipeline = FakePipeline("A5")
    hooks = StageHooks()
    hooks.install(pipeline)
    hooks.install(pipeline)  # idempotent
    seen: list[str] = []
    hooks.start(lambda stage, message, extra: seen.append(stage))
    result = pipeline.run("q", user_id="u0001")
    hooks.stop()
    assert result.answer.citations == ["chunk:doc-a:structural:0001"]
    assert pipeline.synthesizer.seen == BLOCKS  # arguments passed through unchanged
    assert hooks.blocks == BLOCKS
    assert seen == ["route", "route", "vector", "vector", "sql", "sql", "synthesis"]
    # Without an emitter the wrappers stay silent.
    pipeline.run("q", user_id="u0001")
    assert len(seen) == 7


def test_hooks_wrap_the_a3_sql_factory() -> None:
    class _Result:
        error = None
        row_count = 2

    class _Asker:
        def ask(self, question: str) -> _Result:
            return _Result()

    class _A3:
        arm = "A3"

        def __init__(self) -> None:
            self.sql_for_user = lambda user_id: _Asker()

    pipeline = _A3()
    hooks = StageHooks()
    hooks.install(pipeline)
    messages: list[str] = []
    hooks.start(lambda stage, message, extra: messages.append(message))
    assert pipeline.sql_for_user("u0001").ask("q").row_count == 2
    assert messages[-1] == "sql: ok, 2 row(s)"


def test_event_payloads_are_json(warehouse: Warehouse) -> None:
    client = TestClient(create_app(make_service(warehouse)))
    with client.stream("POST", "/ask", json={"question": "q?", "user_id": "u0001"}) as response:
        lines = [line for line in response.iter_lines() if line.startswith("data:")]
    assert lines
    assert all(isinstance(json.loads(line[5:]), dict) for line in lines)


def test_merchants_load_while_the_shared_warehouse_is_open(tmp_path: Path) -> None:
    # The API opens the locked-down warehouse (users, SQL rows) before it builds a routed arm,
    # whose entity linker then reads the merchants: that must not fail on DuckDB's
    # "different configuration" check.
    from cardpilot.kg.product import load_merchants
    from cardpilot.retrieval.sql import get_warehouse

    path = tmp_path / "wh.duckdb"
    con = duckdb.connect(str(path))
    con.execute(
        "CREATE TABLE merchants (merchant_id VARCHAR, name VARCHAR, category VARCHAR, "
        "mcc VARCHAR, is_online BOOLEAN, city VARCHAR)"
    )
    con.execute(
        "INSERT INTO merchants VALUES ('m1', 'Swiggy', 'food_delivery', '5812', true, NULL)"
    )
    con.close()
    before = load_merchants(path, attempts=1, wait_s=0)
    get_warehouse(path)
    assert load_merchants(path, attempts=1, wait_s=0) == before
    assert before[0]["name"] == "Swiggy"


def test_titles_for_html_pages_and_unnamed_facts() -> None:
    resolver = EvidenceResolver(
        chunks={"rbi:structural:0001": {"source_id": "rbi", "text": "t", "page_start": 1}}.get,
        sources=lambda: {
            "rbi": SourceInfo(title="RBI Directions", url="https://rbi", format="html")
        },
        kg_lookup=lambda label, key: {
            "fact_id": key,
            "card_id": "hdfc-millennia",
            "category": "dining",
        },
    )
    chunk, fact = resolver.resolve(["chunk:rbi:structural:0001", "kg:RewardRule:r1"], user_id=None)
    assert chunk.title == "RBI Directions"  # no page number for an HTML page
    assert chunk.url == "https://rbi"
    assert fact.title == "RewardRule: hdfc-millennia, dining"
