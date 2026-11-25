"""The routed LangGraph workflow (A5-A8) with fake routers, retrievers and a FakeRunner client:
fan-out, grade & retry (at most once), out-of-scope abstention, cost aggregation, threads,
streaming and the SQLite-checkpointed chat path."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from cardpilot.agent.evidence import EvidenceCaps, StoreRetrievers
from cardpilot.agent.pipeline import Pipeline
from cardpilot.agent.synthesis import NO_EVIDENCE_ANSWER, Synthesizer
from cardpilot.agent.workflow import (
    NO_USER_ANSWER,
    OUT_OF_SCOPE_ANSWER,
    RoutedPipeline,
)
from cardpilot.config import LLMSettings, ModelRole
from cardpilot.llm.client import LLMClient, QuotaPausedError
from cardpilot.router.base import RouteDecision
from fixtures.fake_stores import (
    AGG,
    AS_OF,
    FEES,
    GRAPH_EMPTY,
    GRAPH_FAILED,
    HITS,
    OPUS,
    SQL_FAILED,
    USER,
    FakeGraph,
    FakeRouter,
    FakeSQL,
    FakeVector,
    decision,
    hit,
    reply,
    structured,
)
from helpers import FakeRunner, make_client

PAN = "ABCPE1234F"


@pytest.fixture
def settings(llm_settings: LLMSettings) -> LLMSettings:
    roles = {
        **llm_settings.roles,
        "synthesis": ModelRole(model=OPUS, effort="medium"),
        "router": ModelRole(model=OPUS, effort="medium"),
    }
    return llm_settings.model_copy(update={"roles": roles})


def stores(
    vector: FakeVector | None = None,
    graph: FakeGraph | None = None,
    sql: FakeSQL | None = None,
    *,
    weak: float | None = None,
) -> StoreRetrievers:
    return StoreRetrievers(
        vector=vector,
        graph=graph,
        sql_for_user=sql.for_user if sql is not None else None,
        caps=EvidenceCaps(vector=5, graph=20, sql=20),
        weak_vector_score=weak,
    )


def pipeline(
    client: LLMClient, router: Any, retrievers: StoreRetrievers, retry: bool = True
) -> RoutedPipeline:
    return RoutedPipeline("A8", router, retrievers, Synthesizer(client, as_of=AS_OF), retry=retry)


def steps(result: Any) -> list[str]:
    return [e["step"] for e in result.trace]


def ok_runner(n: int = 1) -> FakeRunner:
    return FakeRunner([structured(reply(["kg:Fee:axis-ace:annual_fee"])) for _ in range(n)])


# --- routing -> fan-out -> synthesis ---------------------------------------------------------


def test_router_fans_out_to_the_chosen_stores_with_sub_questions(settings: LLMSettings) -> None:
    runner = ok_runner()
    vector, graph, sql = FakeVector(), FakeGraph(), FakeSQL()
    router = FakeRouter(
        decision(["sql", "graph"], sub_questions={"sql": "My dining spend in August 2026"})
    )
    p = pipeline(make_client(settings, runner), router, stores(vector, graph, sql))
    q = "Which of my cards earns most on my August dining spend?"
    result = p.run(q, user_id=USER)

    assert isinstance(p, Pipeline)
    assert p.arm == "A8"
    assert router.calls == [(q, USER)]
    assert vector.queries == []  # not routed there
    assert graph.questions == [q]
    assert sql.questions == ["My dining spend in August 2026"]
    assert result.route == ["graph", "sql"]  # stores actually queried, canonical order
    prompt = runner.calls[0]["input"]
    assert prompt.index('source="kg:Query:') < prompt.index('source="sql:query:')
    assert f"Question: {q}" in prompt  # synthesis gets the full question
    assert result.answer.citations == ["kg:Fee:axis-ace:annual_fee"]
    assert steps(result)[:2] == ["redact", "route"]
    assert sorted(steps(result)[2:4]) == ["graph", "sql"]
    assert steps(result)[4:] == ["grade", "synthesis", "citations"]
    grade = result.trace[4]
    assert grade["statuses"] == {"graph": "ok", "sql": "ok"}
    assert grade["retry"] == []
    assert result.evidence_ids[: len(FEES.evidence_ids)] == FEES.evidence_ids


def test_out_of_scope_abstains_without_retrieval_or_synthesis(settings: LLMSettings) -> None:
    runner = FakeRunner()
    vector, graph, sql = FakeVector(), FakeGraph(), FakeSQL()
    router = FakeRouter(RouteDecision(out_of_scope=True, rationale="bitcoin"))
    result = pipeline(make_client(settings, runner), router, stores(vector, graph, sql)).run(
        "How much is one Bitcoin in rupees today?", user_id=USER
    )
    assert runner.calls == []
    assert vector.queries == graph.questions == sql.questions == []
    assert result.answer.abstained
    assert result.answer.answer == OUT_OF_SCOPE_ANSWER
    assert result.route == []
    assert result.evidence_ids == []
    assert result.llm_calls == 0
    assert steps(result) == ["redact", "route", "abstain"]


# --- grade & retry ---------------------------------------------------------------------------


def test_nothing_usable_reroutes_once_to_the_next_ranked_store(settings: LLMSettings) -> None:
    runner = ok_runner()
    vector, graph = FakeVector(hits=[]), FakeGraph(GRAPH_EMPTY)
    router = FakeRouter(decision(["graph"], ranking=["graph", "vector", "sql"]))
    result = pipeline(make_client(settings, runner), router, stores(vector, graph, FakeSQL())).run(
        "Which cards have zero forex markup and lounge access?", user_id=USER
    )
    # graph empty -> retry vector (next in ranking) -> vector empty too -> no second retry.
    assert graph.questions == ["Which cards have zero forex markup and lounge access?"]
    assert len(vector.queries) == 1
    grades = [e for e in result.trace if e["step"] == "grade"]
    assert [g["attempt"] for g in grades] == [0, 1]
    assert grades[0]["retry"] == [{"store": "vector", "reason": "re-route"}]
    assert grades[1]["retry"] == []
    assert result.route == ["vector", "graph"]
    # The empty graph result still says "no rows" to synthesis.
    assert len(runner.calls) == 1
    assert "matched nothing" in runner.calls[0]["input"]


def test_failed_sub_question_is_relaxed_to_the_full_question(settings: LLMSettings) -> None:
    runner = ok_runner()
    sql = FakeSQL([SQL_FAILED, AGG])
    vector = FakeVector()
    router = FakeRouter(
        decision(["sql"], ranking=["sql", "vector", "graph"], sub_questions={"sql": "sub"})
    )
    q = "How much did I spend on dining?"
    result = pipeline(make_client(settings, runner), router, stores(vector, None, sql)).run(
        q, user_id=USER
    )
    assert sql.questions == ["sub", q]  # relaxed retry
    assert vector.queries == [q]  # and re-routed, since nothing was usable
    retry = next(e for e in result.trace if e["step"] == "grade")["retry"]
    assert retry == [{"store": "sql", "reason": "relax"}, {"store": "vector", "reason": "re-route"}]
    assert result.llm_calls == 2 + 1 + 1  # failed SQL (2 calls) + retry SQL + synthesis


def test_partial_failure_does_not_retry_and_retry_can_be_disabled(settings: LLMSettings) -> None:
    runner = ok_runner(2)
    graph, sql = FakeGraph(GRAPH_FAILED), FakeSQL()
    router = FakeRouter(decision(["graph", "sql"]))
    client = make_client(settings, runner)
    result = pipeline(client, router, stores(FakeVector(), graph, sql)).run("q?", user_id=USER)
    assert len(graph.questions) == 1
    assert len(sql.questions) == 1
    assert [e["step"] for e in result.trace].count("grade") == 1

    vector = FakeVector(hits=[])
    off = pipeline(client, FakeRouter(decision(["vector"])), stores(vector, FakeGraph()), False)
    result = off.run("q2?")
    assert len(vector.queries) == 1
    assert result.answer.answer == NO_EVIDENCE_ANSWER  # no blocks: abstains without a call


def test_weak_vector_evidence_triggers_the_retry_but_still_reaches_synthesis(
    settings: LLMSettings,
) -> None:
    runner = ok_runner()
    weak = FakeVector(hits=[hit("hdfc-mitc:structural:0001", "Unrelated.", score=0.001)])
    graph = FakeGraph()
    router = FakeRouter(decision(["vector"], ranking=["vector", "graph", "sql"]))
    p = pipeline(make_client(settings, runner), router, stores(weak, graph, weak=0.01))
    result = p.run("Does the ACE card have lounge access?")
    assert next(e for e in result.trace if e["step"] == "grade")["statuses"] == {"vector": "weak"}
    assert len(graph.questions) == 1
    prompt = runner.calls[0]["input"]
    assert 'source="chunk:hdfc-mitc:structural:0001"' in prompt  # weak passages kept
    assert prompt.index('source="chunk:') < prompt.index('source="kg:Query:')


def test_sql_without_a_cardholder(settings: LLMSettings) -> None:
    runner = FakeRunner()
    sql = FakeSQL()
    router = FakeRouter(decision(["sql"]))
    result = pipeline(make_client(settings, runner), router, stores(sql=sql)).run(
        "How much did I spend?"
    )
    assert sql.questions == []
    assert runner.calls == []
    assert result.answer.answer == NO_USER_ANSWER
    assert result.route == []  # sql was never actually queried

    runner = ok_runner()
    vector = FakeVector()
    result = pipeline(make_client(settings, runner), router, stores(vector, None, sql)).run(
        "How much did I spend?"
    )
    assert len(vector.queries) == 1
    assert result.route == ["vector"]


# --- costs, PII, errors ----------------------------------------------------------------------


def test_costs_and_latency_add_up_over_router_stores_and_synthesis(settings: LLMSettings) -> None:
    runner = ok_runner()
    router = FakeRouter(decision(["graph", "sql", "vector"], llm_calls=1))
    result = pipeline(
        make_client(settings, runner), router, stores(FakeVector(), FakeGraph(), FakeSQL())
    ).run("Was my late fee correct?", user_id=USER)
    assert result.llm_calls == 1 + 1 + 1 + 1  # router, graph, sql, synthesis
    assert result.tokens.model_dump(by_alias=True) == {
        "in": 7 + 50 + 100 + 12,
        "out": 9 + 20 + 50 + 3,
        "cache_read": 2000 + 3000 + 4000 + 6000,
        "cache_write": 500 + 1000,
    }
    assert result.notional_usd == pytest.approx(0.01 + 0.02 + 0.05 + 0.0012)
    assert result.latency_ms.retrieval == pytest.approx(35.0)  # slowest parallel store
    assert 900.0 + 2000.0 <= result.latency_ms.llm < 900.0 + 2000.0 + 1500.0
    assert result.latency_ms.total >= 0
    route = next(e for e in result.trace if e["step"] == "route")
    assert route["llm_calls"] == 1
    assert route["router"] == "fake"


def test_pii_never_reaches_the_router_stores_llm_or_checkpoint(
    settings: LLMSettings, tmp_path: Path
) -> None:
    runner = ok_runner(2)
    vector = FakeVector()
    router = FakeRouter(decision(["vector"]))
    p = pipeline(make_client(settings, runner), router, stores(vector))
    q = f"My PAN is {PAN}. What does RBI say about late fees?"
    result = p.run(q)
    assert PAN not in router.calls[0][0]
    assert "[PAN]" in router.calls[0][0]
    assert PAN not in vector.queries[0]
    assert PAN not in runner.calls[0]["input"]
    assert result.trace[0] == {"step": "redact", "redactions": {"PAN": 1}}

    db = tmp_path / "chat.sqlite"
    p.chat(q, thread_id="t1", checkpoint_path=db)
    raw = b"".join(
        bytes(v) if isinstance(v, bytes | memoryview) else str(v).encode()
        for row in sqlite3.connect(db).execute("SELECT * FROM checkpoints")
        for v in row
        if v is not None
    )
    assert PAN.encode() not in raw


def test_quota_pause_propagates_out_of_a_parallel_branch(settings: LLMSettings) -> None:
    class PausingGraph(FakeGraph):
        def ask(self, question: str, *, mode: Any = None) -> Any:
            raise QuotaPausedError("usage window exhausted")

    router = FakeRouter(decision(["vector", "graph"]))
    p = pipeline(make_client(settings, FakeRunner()), router, stores(FakeVector(), PausingGraph()))
    with pytest.raises(QuotaPausedError):
        p.run("Which cards give lounge access?")


# --- threads, streaming, chat ----------------------------------------------------------------


def test_one_instance_serves_concurrent_questions(settings: LLMSettings) -> None:
    questions = [f"Question {i}: which card has the lower fee?" for i in range(8)]
    by_question = {
        f"Question {i}: which card has the lower fee?": decision(
            ["graph"] if i % 2 else ["vector", "graph"]
        )
        for i in range(8)
    }
    runner = FakeRunner([structured(reply([HITS[0].evidence_id])) for _ in range(8)])
    vector, graph = FakeVector(), FakeGraph()
    router = FakeRouter(by_question=by_question)
    p = pipeline(make_client(settings, runner), router, stores(vector, graph))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(p.run, questions))
    assert len(runner.calls) == 8
    assert sorted(graph.questions) == sorted(questions)
    assert len(vector.queries) == 4
    for i, result in enumerate(results):
        assert result.route == (["graph"] if i % 2 else ["vector", "graph"])
        assert steps(result).count("route") == 1
        assert steps(result).count("synthesis") == 1


def test_stream_yields_each_node_as_it_finishes(settings: LLMSettings) -> None:
    runner = ok_runner()
    router = FakeRouter(decision(["vector", "graph"]))
    p = pipeline(make_client(settings, runner), router, stores(FakeVector(), FakeGraph()))
    nodes = [node for node, _ in p.stream("Which cards give lounge access?")]
    assert nodes == ["guardrails", "route", "retrieve", "retrieve", "grade", "synthesize"]
    updates = dict(p.stream("Which cards give lounge access?"))
    assert updates["synthesize"]["answer"].citations == ["kg:Fee:axis-ace:annual_fee"]


def test_chat_checkpoints_by_thread_and_resets_per_turn_state(
    settings: LLMSettings, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    runner = ok_runner(4)
    graph = FakeGraph()
    router = FakeRouter(decision(["graph"]))
    p = pipeline(make_client(settings, runner), router, stores(FakeVector(), graph))
    db = tmp_path / "chat.sqlite"
    first = p.chat("Which card has the lower fee?", thread_id="a", checkpoint_path=db)
    second = p.chat("And the annual fee of ACE?", thread_id="a", checkpoint_path=db)
    p.chat("Unrelated thread?", thread_id="b", checkpoint_path=db)
    assert first.evidence_ids == second.evidence_ids  # per-turn outcomes do not accumulate
    assert steps(second).count("route") == 1
    history = p.history(thread_id="a", checkpoint_path=db)
    assert [h["question"] for h in history] == [
        "Which card has the lower fee?",
        "And the annual fee of ACE?",
    ]
    assert len(p.history(thread_id="b", checkpoint_path=db)) == 1
    streamed = [n for n, _ in p.stream("Third?", thread_id="a", checkpoint_path=db)]
    assert streamed[-1] == "synthesize"
    assert len(p.history(thread_id="a", checkpoint_path=db)) == 3
    with pytest.raises(ValueError, match="checkpoint_path"):
        list(p.stream("x", thread_id="a"))
    # The state's own types are allow-listed for deserialisation (no "unregistered type").
    assert "unregistered type" not in caplog.text
