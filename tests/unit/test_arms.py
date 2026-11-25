"""Arms A2 (graph-only) and A4 (all stores, no routing), graph evidence blocks, the shared
synthesis prompt across arms, and the runner factories (fakes only: no stores, no models)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from cardpilot.agent.evidence import (
    EvidenceCaps,
    StoreRetrievers,
    graph_blocks,
    graph_query_evidence_id,
    sql_blocks,
    vector_blocks,
)
from cardpilot.agent.pipeline import Pipeline
from cardpilot.agent.pipelines import (
    GRAPH_DECLINED_ANSWER,
    GRAPH_EMPTY_ANSWER,
    GRAPH_FAILED_ANSWER,
    AllStoresPipeline,
    GraphOnlyPipeline,
    SQLOnlyPipeline,
    VectorOnlyPipeline,
    build_pipeline,
)
from cardpilot.agent.state import is_evidence_id
from cardpilot.agent.synthesis import Synthesizer
from cardpilot.agent.workflow import RoutedPipeline
from cardpilot.config import LLMSettings, ModelRole, Settings
from cardpilot.llm.client import LLMClient
from fixtures.fake_stores import (
    AGG,
    AS_OF,
    CLAUSE_IDS,
    CLAUSES,
    FEE_COLUMNS,
    FEES,
    GRAPH_DECLINED,
    GRAPH_EMPTY,
    GRAPH_FAILED,
    HITS,
    OPUS,
    USER,
    FakeGraph,
    FakeRouter,
    FakeSQL,
    FakeVector,
    decision,
    graph_result,
    reply,
    structured,
)
from helpers import FakeRunner, cli_payload, make_client


@pytest.fixture
def settings(llm_settings: LLMSettings) -> LLMSettings:
    roles = {
        **llm_settings.roles,
        "synthesis": ModelRole(model=OPUS, effort="medium"),
        "query_gen": ModelRole(model=OPUS, effort="medium"),
        "router": ModelRole(model=OPUS, effort="medium"),
        "mid": ModelRole(model="claude-sonnet-5-5", effort="medium"),
    }
    return llm_settings.model_copy(update={"roles": roles})


def synth(client: LLMClient) -> Synthesizer:
    return Synthesizer(client, as_of=AS_OF)


def stdin(runner: FakeRunner, index: int = 0) -> str:
    prompt: str = runner.calls[index]["input"]
    return prompt


def a2(client: LLMClient, result: Any = FEES, **kwargs: Any) -> tuple[GraphOnlyPipeline, FakeGraph]:
    graph = FakeGraph(result)
    return GraphOnlyPipeline(graph, synth(client), **kwargs), graph


def all_stores(
    vector: FakeVector | None = None,
    graph: FakeGraph | None = None,
    sql: FakeSQL | None = None,
    cap: int = 20,
) -> StoreRetrievers:
    return StoreRetrievers(
        vector=vector,
        graph=graph,
        sql_for_user=sql.for_user if sql is not None else None,
        caps=EvidenceCaps(vector=min(cap, 5), graph=min(cap, 30), sql=min(cap, 50)),
    )


# --- graph evidence blocks --------------------------------------------------------------------


def test_graph_blocks_key_rows_by_their_most_specific_node() -> None:
    blocks, ids = graph_blocks(FEES, max_rows=30)
    query_id = graph_query_evidence_id(FEES)
    assert [b.source for b in blocks] == [
        query_id,
        "kg:Fee:hdfc-millennia:annual_fee",
        "kg:Fee:axis-ace:annual_fee",
    ]
    assert ids == [*FEES.evidence_ids, query_id]
    assert all(is_evidence_id(i) for i in ids)
    head = blocks[0].content.splitlines()
    assert head[0] == "Knowledge-graph query: Cypher template compare_cards_fee"
    assert head[1] == 'Parameters: {"cards": ["hdfc-millennia", "axis-ace"]}'
    assert "Result: 2 rows." in head
    assert blocks[1].content.splitlines() == [
        "card_id: hdfc-millennia; card_name: HDFC Bank Millennia Credit Card; "
        "fee_kind: annual_fee; amount_inr: 1000; fact_id: hdfc-millennia:annual_fee",
        "also names: kg:Card:hdfc-millennia",
    ]


def test_graph_clause_rows_keep_their_text_and_passage_ids() -> None:
    blocks, ids = graph_blocks(CLAUSES, max_rows=30)
    clause = blocks[1]
    assert clause.source == "kg:Clause:rbi-cc-dc-directions-2025#23(5)"
    assert "text: Late payment charges only when past due" in clause.content
    assert (
        "passages with this text: chunk:rbi-cc-dc-directions-2025:structural:0042" in clause.content
    )
    assert ids[:2] == CLAUSE_IDS  # the chunk id is citable


def test_graph_rows_without_a_node_are_tabulated_in_the_query_block() -> None:
    result = graph_result(
        ["category", "cards"],
        [{"category": "dining", "cards": 3}, {"category": "fuel", "cards": None}],
        [],
        path="text2cypher",
        cypher="MATCH (k:Category) RETURN k.name AS category, count(*) AS cards",
    )
    blocks, ids = graph_blocks(result, max_rows=1)
    assert len(blocks) == 1
    lines = blocks[0].content.splitlines()
    assert lines[0] == "Knowledge-graph query (generated Cypher):"
    assert lines[1].startswith("MATCH (k:Category)")
    assert "category | cards" in lines
    assert "dining | 3" in lines
    assert "... 1 more rows not shown." in lines
    assert ids == [graph_query_evidence_id(result)]


def test_graph_node_values_from_text2cypher_are_found_inside_dicts() -> None:
    node = {"_labels": ["Card"], "card_id": "axis-ace", "name": "Axis Bank ACE Credit Card"}
    result = graph_result(["c"], [{"c": node}], ["kg:Card:axis-ace"], path="text2cypher")
    blocks, _ = graph_blocks(result, max_rows=5)
    assert blocks[1].source == "kg:Card:axis-ace"
    assert '"card_id": "axis-ace"' in blocks[1].content


def test_graph_query_id_is_deterministic_and_query_specific() -> None:
    again = graph_result(FEE_COLUMNS, [], [])
    assert graph_query_evidence_id(FEES) == graph_query_evidence_id(again)
    other = graph_result(FEE_COLUMNS, [], [], params={"cards": ["axis-ace"]})
    assert graph_query_evidence_id(FEES) != graph_query_evidence_id(other)
    assert graph_query_evidence_id(FEES).startswith("kg:Query:")


def test_empty_graph_result_says_so() -> None:
    blocks, _ = graph_blocks(GRAPH_EMPTY, max_rows=5)
    assert "The query matched nothing in the knowledge graph." in blocks[0].content


# --- A2 ---------------------------------------------------------------------------------------


def test_a2_answers_from_graph_blocks_and_adds_up_costs(settings: LLMSettings) -> None:
    runner = FakeRunner([structured(reply(["kg:Fee:axis-ace:annual_fee"], value=499))])
    pipeline, graph = a2(make_client(settings, runner), mode="templates")
    result = pipeline.run("Which has the lower annual fee, Millennia or ACE?")

    assert isinstance(pipeline, Pipeline)
    assert pipeline.arm == "A2"
    assert graph.modes == ["templates"]
    prompt = stdin(runner)
    assert '<data source="kg:Fee:axis-ace:annual_fee">' in prompt
    assert result.answer.citations == ["kg:Fee:axis-ace:annual_fee"]
    assert result.answer.value == 499
    assert result.route is None
    assert result.evidence_ids == [*FEES.evidence_ids, graph_query_evidence_id(FEES)]
    assert result.llm_calls == 2  # template pick + synthesis
    assert result.tokens.model_dump(by_alias=True) == {
        "in": 50 + 12,
        "out": 20 + 3,
        "cache_read": 3000 + 6000,
        "cache_write": 500,
    }
    assert result.notional_usd == pytest.approx(0.02 + 0.0012)
    assert result.latency_ms.retrieval == pytest.approx(8.0)
    assert result.latency_ms.llm >= 1500.0
    assert [e["step"] for e in result.trace] == ["redact", "graph", "synthesis", "citations"]


@pytest.mark.parametrize(
    ("result", "answer", "calls"),
    [(GRAPH_DECLINED, GRAPH_DECLINED_ANSWER, 1), (GRAPH_FAILED, GRAPH_FAILED_ANSWER, 2)],
)
def test_a2_abstains_without_synthesis_when_the_graph_step_fails(
    settings: LLMSettings, result: Any, answer: str, calls: int
) -> None:
    runner = FakeRunner()
    pipeline, _ = a2(make_client(settings, runner), result)
    out = pipeline.run("What is the reward rate on the HDFC Zephyr card?")
    assert runner.calls == []
    assert out.answer.abstained
    assert out.answer.answer == answer
    assert out.llm_calls == calls
    assert out.evidence_ids == []


def test_a2_empty_result_goes_to_synthesis_unless_configured(settings: LLMSettings) -> None:
    runner = FakeRunner([structured(reply([], abstained=True))])
    pipeline, _ = a2(make_client(settings, runner), GRAPH_EMPTY)
    pipeline.run("Which cards have zero forex and lounge access?")
    assert len(runner.calls) == 1
    assert "The query matched nothing" in stdin(runner)

    runner = FakeRunner()
    pipeline, _ = a2(make_client(settings, runner), GRAPH_EMPTY, abstain_on_empty=True)
    out = pipeline.run("Which cards have zero forex and lounge access?")
    assert runner.calls == []
    assert out.answer.answer == GRAPH_EMPTY_ANSWER


# --- A4 ---------------------------------------------------------------------------------------


def test_a4_queries_every_store_and_concatenates_in_a_fixed_order(settings: LLMSettings) -> None:
    runner = FakeRunner([structured(reply(["kg:Fee:axis-ace:annual_fee"]))])
    vector, graph, sql = FakeVector(), FakeGraph(), FakeSQL()
    pipeline = AllStoresPipeline(
        all_stores(vector, graph, sql), synth(make_client(settings, runner))
    )
    q = "How much did I spend on dining and which card has the lower fee?"
    result = pipeline.run(q, user_id=USER)

    assert vector.queries == graph.questions == sql.questions == [q]
    assert sql.users == [USER]
    prompt = stdin(runner)
    positions = [
        prompt.index('source="chunk:rbi-cc-dc-directions-2025:structural:0042"'),
        prompt.index('source="kg:Fee:hdfc-millennia:annual_fee"'),
        prompt.index('source="sql:query:'),
    ]
    assert positions == sorted(positions)
    assert result.route is None
    assert result.llm_calls == 1 + 1 + 1  # graph, sql, synthesis
    assert result.notional_usd == pytest.approx(0.02 + 0.05 + 0.0012)
    assert result.tokens.in_ == 50 + 100 + 12
    # Parallel stores: the slowest store's time, not the sum.
    assert result.latency_ms.retrieval == pytest.approx(35.0)
    assert result.latency_ms.llm >= 2000.0
    assert result.latency_ms.llm < 2000.0 + 1500.0
    steps = [e["step"] for e in result.trace]
    assert steps == ["redact", "vector_search", "graph", "sql", "synthesis", "citations"]


def test_a4_without_a_user_skips_sql_and_caps_each_store(settings: LLMSettings) -> None:
    runner = FakeRunner([structured(reply([]))])
    vector, graph, sql = FakeVector(), FakeGraph(), FakeSQL()
    pipeline = AllStoresPipeline(
        all_stores(vector, graph, sql, cap=1), synth(make_client(settings, runner))
    )
    result = pipeline.run("Which card has the lower annual fee?")
    assert sql.questions == []
    prompt = stdin(runner)
    assert prompt.count('source="chunk:') == 1  # capped at one passage
    assert "... 1 more rows not shown." in prompt  # graph capped at one row
    assert "sql:" not in "".join(result.evidence_ids)


# --- the one synthesis step -------------------------------------------------------------------


def test_identical_evidence_gives_an_identical_synthesis_request_in_every_arm(
    settings: LLMSettings,
) -> None:
    """A1 vs A4/A8 restricted to vector, A3 vs A8 routed to sql, A2 vs A8 routed to graph: the
    same synthesis cache key, so later arms are served from the first arm's cache entry."""
    q = "When can my bank charge a late fee?"
    runner = FakeRunner([structured(reply([])) for _ in range(3)])
    client = make_client(settings, runner)  # one cache, as in a real run

    def synthesis_event(pipeline: Any, user: str | None = None) -> dict[str, Any]:
        result = pipeline.run(q, user_id=user)
        event: dict[str, Any] = next(e for e in result.trace if e["step"] == "synthesis")
        return event

    def routed(stores: list[Any], retrievers: StoreRetrievers) -> Any:
        router = FakeRouter(decision(stores))
        return RoutedPipeline("A8", router, retrievers, synth(client), retry=False)

    e1 = synthesis_event(VectorOnlyPipeline(FakeVector(), synth(client)))
    e4 = synthesis_event(AllStoresPipeline(all_stores(FakeVector()), synth(client)))
    e8 = synthesis_event(routed(["vector"], all_stores(FakeVector())))
    assert e1["key"] == e4["key"] == e8["key"]
    assert (e1["cache_hit"], e4["cache_hit"], e8["cache_hit"]) == (False, True, True)

    sql = FakeSQL()
    e3 = synthesis_event(SQLOnlyPipeline(sql.for_user, synth(client), max_rows=50), USER)
    e8s = synthesis_event(routed(["sql"], all_stores(sql=FakeSQL(), cap=50)), USER)
    assert e3["key"] == e8s["key"]
    assert e8s["cache_hit"]

    e2 = synthesis_event(a2(client, max_rows=30)[0])
    e8g = synthesis_event(routed(["graph"], all_stores(graph=FakeGraph(), cap=30)))
    assert e2["key"] == e8g["key"]
    assert e8g["cache_hit"]
    assert len(runner.calls) == 3  # one live synthesis call per distinct evidence set
    assert len({e1["key"], e3["key"], e2["key"]}) == 3


def test_renderers_are_reexported_unchanged_from_pipelines() -> None:
    from cardpilot.agent import evidence, pipelines

    assert pipelines.vector_blocks is evidence.vector_blocks
    assert pipelines.sql_blocks is evidence.sql_blocks
    assert vector_blocks(FakeVector().search("q"))[0].source == HITS[0].evidence_id
    blocks, ids = sql_blocks(AGG, max_rows=50)
    assert ids[-1] == blocks[0].source


# --- factories --------------------------------------------------------------------------------


@pytest.fixture
def patched(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Factories without Neo4j, Qdrant or models: fake graph, vector and linker."""
    from cardpilot.agent import pipelines
    from cardpilot.retrieval import vector

    seen: dict[str, Any] = {"graphs": [], "vectors": [], "linkers": 0}

    def fake_graph(client: LLMClient, settings: Settings, *, role: str | None = None) -> FakeGraph:
        graph = FakeGraph()
        graph.role = role  # type: ignore[attr-defined]
        seen["graphs"].append(graph)
        return graph

    def fake_vector(config: Any) -> FakeVector:
        fake = FakeVector()
        fake.k = config.k  # type: ignore[attr-defined]
        seen["vectors"].append((config, fake))
        return fake

    class FakeLinker:
        def link(self, text: str, *, use_embedding: bool = True) -> list[Any]:
            return []

    def fake_linker(*, embedding: bool) -> FakeLinker:
        seen["linkers"] += 1
        return FakeLinker()

    monkeypatch.setattr(pipelines, "build_graph_retriever", fake_graph)
    monkeypatch.setattr(pipelines, "shared_linker", fake_linker)
    monkeypatch.setattr(vector.VectorRetriever, "from_settings", staticmethod(fake_vector))
    return seen


def test_make_a2_and_a4_apply_overrides(settings: LLMSettings, patched: dict[str, Any]) -> None:
    from cardpilot.agent import pipelines

    client = make_client(settings, FakeRunner())
    app = Settings()
    a2_default = pipelines.make_a2(client=client, settings=app)
    assert a2_default.mode == (app.arms.a2.mode or app.graph.mode)
    assert a2_default.max_rows == app.arms.a2.max_rows
    assert a2_default.cli_version == "9.9.9"
    custom = pipelines.make_a2(mode="text2cypher", max_rows=5, model="mid", client=client)
    assert (custom.mode, custom.max_rows, custom.synthesizer.role) == ("text2cypher", 5, "mid")
    with pytest.raises(ValueError, match="graph mode"):
        pipelines.make_a2(mode="sideways", client=client, settings=app)

    a4 = pipelines.make_a4(evidence_cap=3, vector={"k": 8}, client=client, settings=app)
    config, fake = patched["vectors"][-1]
    assert config.k == 8
    assert config.strategy == app.arms.a1.vector.strategy
    assert fake.queries == ["warm-up"]  # warmed up in the factory
    assert a4.retrievers.caps == EvidenceCaps(vector=3, graph=3, sql=3)
    assert a4.cli_version == "9.9.9"
    pipelines.make_a4(warmup=False, client=client, settings=app)
    assert patched["vectors"][-1][1].queries == []


def test_make_a5_to_a8_build_the_same_workflow_with_different_routers(
    settings: LLMSettings, patched: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cardpilot.agent import pipelines
    from cardpilot.router import llm as llm_router

    monkeypatch.setattr(llm_router, "load_inventory", lambda: ("- Card A", "- Doc B"))
    golden = Path(__file__).resolve().parents[1] / "fixtures" / "golden_routed.jsonl"
    client = make_client(settings, FakeRunner())
    app = Settings()

    a5 = pipelines.make_a5(client=client, settings=app, warmup=False)
    a7 = pipelines.make_a7(client=client, settings=app, retry=False, warmup=False)
    a8 = pipelines.make_a8(golden=golden, client=client, settings=app, warmup=False)
    assert [p.arm for p in (a5, a7, a8)] == ["A5", "A7", "A8"]
    assert [p.router.name for p in (a5, a7, a8)] == ["llm", "rules", "oracle"]
    assert a5.router.role == "router"  # type: ignore[attr-defined]
    assert a7.retry_enabled is False
    assert a5.retry_enabled is app.arms.routed.retry
    assert a5.retrievers.weak_vector_score == app.arms.routed.weak_vector_score
    assert all(isinstance(p, Pipeline) and p.cli_version == "9.9.9" for p in (a5, a7, a8))

    tier = pipelines.make_a5(model="mid", client=client, settings=app, warmup=False)
    assert tier.router.role == "mid"  # type: ignore[attr-defined]
    assert tier.synthesizer.role == "mid"

    with pytest.raises(FileNotFoundError, match="golden"):
        pipelines.make_a8(golden=tmp_path / "missing.jsonl", client=client, settings=app)


class TierRunner(FakeRunner):
    """Answers every call by its output schema, echoing the requested model (no queue)."""

    def __call__(self, command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append({"command": command, **kwargs})
        model = command[command.index("--model") + 1]
        schema = json.loads(command[command.index("--json-schema") + 1])
        props = schema.get("properties", {})
        payload: dict[str, Any]
        if "template_id" in props:
            payload = {
                "template_id": "card_benefits",
                "params": {"card": "axis-ace"},
                "reason": "x",
            }
        elif "sql" in props:
            payload = {"sql": "SELECT count(*) AS n FROM payments", "explanation": "x"}
        elif "sub_questions" in props:
            payload = {
                "rationale": "x",
                "out_of_scope": False,
                "stores": ["graph", "sql"],
                "ranking": ["graph", "sql", "vector"],
                "sub_questions": {"vector": "", "graph": "", "sql": ""},
            }
        else:
            payload = reply([])
        out = cli_payload(
            model=model, result=json.dumps(payload), structured_output=payload, num_turns=2
        )
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(out), stderr="")


@pytest.mark.parametrize("arm", ["A2", "A3", "A5"])
def test_e5_tier_arms_send_no_opus_request(
    settings: LLMSettings,
    patched: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm: str,
) -> None:
    """``model="mid"`` swaps every LLM role of the arm (router, SQL / Cypher generation,
    synthesis), so not one request goes to Opus. The graph and SQL retrievers are real (fake
    executor, tiny warehouse); only their stores are fakes."""
    from cardpilot.agent import pipelines
    from cardpilot.kg.templates import GraphVocabulary
    from cardpilot.retrieval.graph import Explained, GraphRetriever, RawResult
    from cardpilot.retrieval.sql import SQLRetriever, Warehouse
    from cardpilot.router import llm as llm_router
    from fixtures.sql_warehouse import build_warehouse

    class Executor:
        def explain(self, cypher: str, *, timeout_s: float) -> Explained:
            return Explained("r", ())

        def run(self, cypher: str, params: Any, *, timeout_s: float, max_rows: int) -> RawResult:
            return RawResult(["card_id"], [["axis-ace"]], False, 1.0)

        def query(self, cypher: str) -> list[dict[str, Any]]:
            return []

    class NoLinker:
        def link(self, text: str, *, use_embedding: bool = True) -> list[Any]:
            return []

    vocab = GraphVocabulary(
        cards={"axis-ace": "Axis Bank ACE"},
        issuers={},
        networks=(),
        categories=("dining",),
        topics={},
        numeric_fee_kinds=(),
        charge_kinds=(),
        governed_kinds=(),
        benefit_kinds=(),
        merchant_brands=(),
        regulations={},
    )

    def real_graph(client: LLMClient, app: Settings, *, role: str | None = None) -> GraphRetriever:
        retriever = GraphRetriever(
            client,
            settings=app.graph.model_copy(update={"mode": "templates"}),
            executor=Executor(),
            vocabulary=vocab,
            linker=NoLinker(),
            schema_card="card",
            **({"role": role} if role else {}),
        )
        retriever.prepare()
        return retriever

    warehouse = Warehouse(build_warehouse(tmp_path / "warehouse.duckdb"))
    monkeypatch.setattr(pipelines, "build_graph_retriever", real_graph)
    monkeypatch.setattr(
        pipelines,
        "SQLRetriever",
        lambda *args, **kwargs: SQLRetriever(*args, warehouse=warehouse, **kwargs),
    )
    monkeypatch.setattr(llm_router, "load_inventory", lambda: ("- Card A", "- Doc B"))
    runner = TierRunner()
    client = make_client(settings, runner)
    app = Settings()
    factory = {"A2": pipelines.make_a2, "A3": pipelines.make_a3, "A5": pipelines.make_a5}[arm]
    kwargs: dict[str, Any] = {"mode": "templates"} if arm == "A2" else {}
    if arm == "A5":
        kwargs.update(warmup=False, graph_mode="templates")
    pipeline = factory(model="mid", client=client, settings=app, **kwargs)
    result = pipeline.run("What did I pay, and what perks does the ACE give?", user_id=USER)

    kinds = []
    for call in runner.calls:
        command = call["command"]
        assert command[command.index("--model") + 1] == "claude-sonnet-5-5"
        assert OPUS not in command
        props = json.loads(command[command.index("--json-schema") + 1])["properties"]
        kinds.append(
            "graph"
            if "template_id" in props
            else "sql"
            if "sql" in props
            else "router"
            if "sub_questions" in props
            else "synthesis"
        )
    expected = {
        "A2": ["graph", "synthesis"],
        "A3": ["sql", "synthesis"],
        "A5": ["router", "graph", "sql", "synthesis"],
    }[arm]
    assert sorted(kinds) == sorted(expected), kinds
    assert result.answer is not None

    # query_model overrides query generation alone; the default stays on query_gen (Opus).
    if arm == "A3":
        split = pipelines.make_a3(model="mid", query_model="cheap", client=client, settings=app)
        assert split.sql_for_user(USER).role == "cheap"  # type: ignore[attr-defined]
        assert split.synthesizer.role == "mid"
        default = pipelines.make_a3(client=client, settings=app)
        assert default.sql_for_user(USER).role == "query_gen"  # type: ignore[attr-defined]


def test_make_a6_refuses_to_start_without_a_trained_model(
    settings: LLMSettings, patched: dict[str, Any], tmp_path: Path
) -> None:
    from cardpilot.agent import pipelines
    from cardpilot.router.learned import LearnedRouterNotTrainedError

    client = make_client(settings, FakeRunner())
    with pytest.raises(LearnedRouterNotTrainedError, match="router-train split"):
        pipelines.make_a6(model_path=tmp_path / "none.joblib", client=client, warmup=False)
    assert patched["vectors"] == []  # failed before building anything


def test_make_a6_loads_a_saved_model(
    settings: LLMSettings,
    patched: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cardpilot.agent import pipelines
    from cardpilot.retrieval import embed
    from cardpilot.router.learned import LearnedRouter
    from fixtures.fake_stores import TOY, KeywordEncoder

    encoder = KeywordEncoder()
    encoder.name = "bge-base"
    path = LearnedRouter(encoder).fit(*TOY).save(tmp_path / "router.joblib")
    monkeypatch.setattr(embed, "get_embedder", lambda name: encoder)
    a6 = pipelines.make_a6(model_path=path, client=make_client(settings, FakeRunner()))
    assert a6.arm == "A6"
    assert a6.router.name == "learned"
    assert a6.router.route("How much did I spend last month?", user_id=USER).stores[0] == "sql"


def test_build_pipeline_knows_every_arm_and_rejects_others(
    settings: LLMSettings, patched: dict[str, Any]
) -> None:
    client = make_client(settings, FakeRunner())
    assert build_pipeline("a2", client, Settings()).arm == "A2"
    with pytest.raises(ValueError, match="A9"):
        build_pipeline("A9", client)
