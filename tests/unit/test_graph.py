"""Graph retrieval: Cypher validation, template parameters, evidence ids and the
retriever's selection / retry / fallback paths. No Neo4j and no live LLM: a fake executor
stands in for the database and a FakeRunner for the Claude CLI."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pytest
from neo4j.graph import Graph, Node
from neo4j.time import Date

from cardpilot.config import GraphSettings, LLMSettings, ModelRole
from cardpilot.kg.templates import (
    NO_TEMPLATE,
    PARAM_JSON_TYPES,
    TEMPLATES,
    ClauseInfo,
    GraphVocabulary,
    TemplateParamError,
    get_template,
    params_json_schema,
    render_catalogue,
    validate_params,
)
from cardpilot.retrieval.graph import (
    TEXT2CYPHER_SCHEMA,
    CypherExecutionError,
    CypherValidationError,
    Explained,
    GraphRetriever,
    RawResult,
    mask_cypher,
    render_entities,
    rows_and_evidence,
    validate_cypher,
)
from helpers import FakeRunner, cli_payload, make_client

AS_OF = date(2026, 11, 21)
D25 = "rbi-cc-dc-directions-2025"
MD22 = "rbi-cc-dc-master-direction-2022"

VOCAB = GraphVocabulary(
    cards={"axis-ace": "Axis Bank ACE Credit Card", "hdfc-millennia": "HDFC Bank Millennia"},
    issuers={"axis": "Axis Bank", "hdfc": "HDFC Bank"},
    networks=("RuPay", "Visa"),
    categories=("all_other", "dining", "food_delivery", "fuel"),
    topics={"closure": "closing cards", "late_fee": "late payment charges"},
    numeric_fee_kinds=("annual_fee", "forex_markup", "joining_fee"),
    charge_kinds=("annual_fee", "forex_markup", "joining_fee", "late_payment_fee"),
    governed_kinds=("annual_fee", "late_payment_fee"),
    benefit_kinds=("domestic_lounge_access", "international_lounge_access"),
    merchant_brands=("Cult.fit", "Swiggy", "Zomato"),
    regulations={D25: ("2025 Directions", "2025-11-28"), MD22: ("2022 MD", "2022-07-01")},
    clauses={
        f"{D25}#23(5)": ClauseInfo(f"{D25}#23(5)", None, (f"{D25}:structural:0028",)),
        f"{D25}#23(5)@2027-04-01": ClauseInfo(
            f"{D25}#23(5)@2027-04-01", f"{D25}#23(5)", ("rbi-cc-dc-amendment-2026:structural:0002",)
        ),
        f"{MD22}#8(a)": ClauseInfo(f"{MD22}#8(a)", None, (f"{MD22}:structural:0013",)),
    },
    fact_labels={
        "axis-ace:annual_fee_inr:abc": "Fee",
        "axis-ace:reward_rule:def": "RewardRule",
    },
    merchant_ids=frozenset({"m0001"}),
    all_regulations=frozenset({D25, MD22, "rbi-kyc-master-direction"}),
)


# --- Cypher validation ------------------------------------------------------------------------


def check(cypher: str) -> str:
    return validate_cypher(cypher, row_cap=50, max_depth=4).cypher


@pytest.mark.parametrize(
    "cypher",
    [
        "CREATE (n:Card {card_id: 'x'}) RETURN n",
        "MERGE (n:Card {card_id: 'x'}) RETURN n",
        "MATCH (n) DETACH DELETE n",
        "MATCH (n:Card) DELETE n RETURN 1",
        "MATCH (c:Card) SET c.x = 1 RETURN c",
        "match (c:Card) set c.x = 1 return c",
        "MATCH (c:Card)\tsEt\nc.x = 1 RETURN c",
        "MATCH (c:Card) REMOVE c.name RETURN c",
        "DROP INDEX card_name_idx",
        "LOAD CSV FROM 'file:///etc/passwd' AS row RETURN row",
        "MATCH (c:Card) FOREACH (x IN [1] | SET c.y = x) RETURN c",
        "CALL db.labels() YIELD label RETURN label",
        "call db.labels() yield label return label",
        "CALL { MATCH (n) RETURN n } RETURN n",
        "MATCH (c) CALL (c) { RETURN 1 AS x } RETURN x",
        "MATCH (n) CALL { WITH n DETACH DELETE n } IN TRANSACTIONS RETURN 1",
        "RETURN apoc.text.join(['a', 'b'], ',') AS x",
        "RETURN APOC . version() AS v",
        "MATCH (n) WHERE dbms.something() RETURN n",
        "RETURN db.nameFromElementId('x') AS n",
        "SHOW TRANSACTIONS",
        "TERMINATE TRANSACTIONS 'x'",
        "USE system MATCH (n) RETURN n",
        "INSERT (n:Card) RETURN n",
        "GRANT ROLE admin TO neo4j",
        "MATCH (n) RETURN n; MATCH (m) DETACH DELETE m",
        "MATCH (n) RETURN n; MATCH (m) RETURN m",
        "EXPLAIN MATCH (n) RETURN n",
        "PROFILE MATCH (n) RETURN n",
        "CYPHER runtime=slotted MATCH (n) RETURN n",
        "MATCH (c:Card) /* harmless */ DETACH /* still */ DELETE c",
        "MATCH (c:Card) // a comment\nSET c.x = 1 RETURN c",
        "MATCH (c:Card {card_id: $card}) RETURN c",
        "MATCH (`c`:Card) RETURN c",
        "MATCH (c:`Card`) RETURN c.`name`",
        "MATCH (c:Card) RETURN c /* unterminated",
        "MATCH (c:Card) RETURN 'unterminated",
        "MATCH (n) WITH n",
        "",
        "   ;  ",
    ],
)
def test_validator_rejects_writes_admin_and_malformed(cypher: str) -> None:
    with pytest.raises(CypherValidationError):
        check(cypher)


@pytest.mark.parametrize(
    "cypher",
    [
        "MATCH (a)-[*]->(b) RETURN b",
        "MATCH (a)-[:PART_OF*]->(b) RETURN b",
        "MATCH (a)-[r:PART_OF *]->(b) RETURN b",
        "MATCH (a)-[:PART_OF*2..]->(b) RETURN b",
        "MATCH (a)-[:PART_OF*1..9]->(b) RETURN b",
        "MATCH (a)-[:PART_OF*..5]->(b) RETURN b",
        "MATCH (a)-[r*5]->(b) RETURN b",
        "MATCH (a)<-[:PART_OF* {x: 1}]-(b) RETURN b",
        "MATCH p = shortestPath((a:Card)-[*]-(b:Clause)) RETURN p",
        "MATCH ((a)-[:PART_OF]->(b)){1,10} RETURN a",
        "MATCH ((a)-[:PART_OF]->(b)){2} RETURN a",
        "MATCH (a)-[:PART_OF]->+(b) RETURN b",
        "MATCH (a)-[:PART_OF]->*(b) RETURN b",
        "MATCH (a)-[:PART_OF]->{2,}(b) RETURN b",
        "MATCH (a)-->{1,3}(b) RETURN b",
        "MATCH p = ((a)--(b))+ RETURN p",
        "MATCH p = ((a)--(b))* WHERE a.key = 'x' RETURN p",
    ],
)
def test_validator_rejects_unbounded_and_deep_paths(cypher: str) -> None:
    with pytest.raises(CypherValidationError, match=r"variable-length|quantified|deeper"):
        check(cypher)


@pytest.mark.parametrize(
    "cypher",
    [
        "MATCH (a:Clause)-[:PART_OF*1..3]->(b) RETURN a.key AS k",
        "MATCH (a:Clause)-[:PART_OF*..2]->(b) RETURN a.key AS k",
        "MATCH (a:Clause)-[r:PART_OF*4]->(b) RETURN a.key AS k",
        "MATCH (a:Clause)-[:PART_OF*1..4 {x: [1, 2]}]->(b) RETURN a.key AS k",
        "MATCH (c:Card) RETURN count(*) AS n",
        "RETURN 2 * 3 AS x",
        "MATCH (c:Card) RETURN size([x IN [1, 2] | x * 2]) AS n",
        "MATCH (c:Clause) WHERE c.change_in_2025 = 'removed' RETURN c.key",
        "MATCH (c:Clause) WHERE c.text CONTAINS 'DELETE; CREATE (x) SET' RETURN c.key",
        'MATCH (c:Clause) WHERE c.text CONTAINS "it\\"s // not a comment" RETURN c.key',
        "MATCH (c:Card) // never CREATE anything\nRETURN c.card_id",
        "MATCH (c:Card) /* SET x */ RETURN c.card_id",
        "MATCH (c:Card) WHERE exists { (c)-[:OFFERS]->(:Benefit) } RETURN c.card_id",
        "MATCH (c:Card) RETURN c.card_id, COUNT { (c)-[:HAS_FEE]->() } AS fees",
        "MATCH (c:Card);",
    ][:-1],
)
def test_validator_accepts_reads_including_tricky_strings_and_comments(cypher: str) -> None:
    out = check(cypher)
    assert out.rstrip().endswith("LIMIT 50")


def test_strings_and_comments_are_masked_to_the_same_length() -> None:
    text = "MATCH (c) WHERE c.x = 'DELETE' // SET\nRETURN c /* DROP */"
    masked = mask_cypher(text)
    assert len(masked) == len(text)
    assert "DELETE" not in masked
    assert "SET" not in masked
    assert "DROP" not in masked
    assert masked.startswith("MATCH (c) WHERE c.x = '")


def test_limit_is_injected_kept_or_capped() -> None:
    assert check("MATCH (c:Card) RETURN c.card_id") == "MATCH (c:Card) RETURN c.card_id\nLIMIT 50"
    kept = validate_cypher("MATCH (c:Card) RETURN c LIMIT 10", row_cap=50, max_depth=4)
    assert kept.cypher == "MATCH (c:Card) RETURN c LIMIT 10"
    assert not kept.limit_capped
    capped = validate_cypher("MATCH (c:Card) RETURN c LIMIT 500", row_cap=50, max_depth=4)
    assert capped.cypher == "MATCH (c:Card) RETURN c LIMIT 50"
    assert capped.limit_capped
    assert check("MATCH (c:Card) RETURN c ORDER BY c.name SKIP 2 LIMIT 10 + 90").endswith(
        "SKIP 2 LIMIT 50"
    )
    # A LIMIT before the final RETURN does not bound the result: one is appended.
    assert check("MATCH (c:Card) WITH c LIMIT 5 RETURN c").endswith("RETURN c\nLIMIT 50")
    assert check("MATCH (c:Card) RETURN c LIMIT 5;") == "MATCH (c:Card) RETURN c LIMIT 5"


def test_limit_is_capped_in_every_union_branch() -> None:
    out = check("MATCH (a:Card) RETURN a.card_id AS x UNION ALL MATCH (b:Clause) RETURN b.key AS x")
    assert out.count("LIMIT 50") == 2
    assert out.index("LIMIT 50") < out.index("UNION ALL")
    out = check("MATCH (a:Card) RETURN a.card_id AS x LIMIT 900 UNION MATCH (b) RETURN b.key AS x")
    assert out == (
        "MATCH (a:Card) RETURN a.card_id AS x LIMIT 50 UNION MATCH (b) RETURN b.key AS x\nLIMIT 50"
    )


# --- templates --------------------------------------------------------------------------------


def test_template_catalogue_is_well_formed() -> None:
    ids = [t.id for t in TEMPLATES]
    assert len(ids) == len(set(ids))
    assert 15 <= len(ids) <= 25
    assert {t.qtype for t in TEMPLATES} == {"T2", "T4", "T5"}
    for t in TEMPLATES:
        names = [p.name for p in t.params]
        assert len(names) == len(set(names)), t.id
        assert set(names) <= set(PARAM_JSON_TYPES), t.id
        used = set(re.findall(r"\$(\w+)", t.cypher))
        assert used <= {*names, *t.fixed, "row_cap"}, (t.id, used)
        assert {*names} <= used, (t.id, "declared but unused")
        assert t.cypher.rstrip().endswith("LIMIT $row_cap"), t.id
        # Every template is itself a bounded pure read by the Text2Cypher rules.
        validate_cypher(re.sub(r"\$\w+", "null", t.cypher), row_cap=50, max_depth=4)
    catalogue = render_catalogue()
    assert all(f"### {t.id} " in catalogue for t in TEMPLATES)


def test_params_schema_is_flat_with_a_none_option() -> None:
    schema = params_json_schema()
    assert schema["properties"]["template_id"]["enum"][-1] == NO_TEMPLATE
    props = schema["properties"]["params"]["properties"]
    assert props["max_value"] == {"type": ["number", "null"]}
    assert props["card"] == {"type": ["string", "null"]}
    assert set(props) == {p.name for t in TEMPLATES for p in t.params}


def test_params_are_validated_and_normalised() -> None:
    values = validate_params(
        get_template("card_reward_for_category"),
        {"card": "axis bank ace credit card", "category": "Food Delivery", "topic": "ignored"},
        VOCAB,
        as_of=AS_OF,
    )
    assert values == {"card": "axis-ace", "category": "food_delivery"}
    values = validate_params(
        get_template("clauses_for_charge_in_force"),
        {"fee_kind": "late_payment_fee"},
        VOCAB,
        as_of=AS_OF,
    )
    assert values == {"fee_kind": "late_payment_fee", "date": "2026-11-21", "role": "primary"}
    values = validate_params(
        get_template("cards_rewarding_merchant"), {"merchant": "cult fit"}, VOCAB, as_of=AS_OF
    )
    assert values == {"merchant": "Cult.fit", "card": None}
    values = validate_params(
        get_template("clause_versions"), {"clause": f"{D25}#23(5)@2027-04-01"}, VOCAB, as_of=AS_OF
    )
    assert values == {"clause": f"{D25}#23(5)"}  # a version resolves to its base clause
    values = validate_params(
        get_template("cards_by_fee_max"),
        {"fee_kind": "forex_markup", "max_value": "2"},
        VOCAB,
        as_of=AS_OF,
    )
    assert values == {"fee_kind": "forex_markup", "max_value": 2}
    values = validate_params(
        get_template("cards_by_network"), {"network": "rupay"}, VOCAB, as_of=AS_OF
    )
    assert values == {"network": "RuPay"}


@pytest.mark.parametrize(
    ("template_id", "params", "message"),
    [
        (
            "card_fee",
            {"card": "hdfc-milenia", "fee_kind": "annual_fee"},
            "did you mean 'hdfc-millennia'",
        ),
        ("card_fee", {"fee_kind": "annual_fee"}, "card: required"),
        (
            "cards_by_fee_max",
            {"fee_kind": "late_payment_fee", "max_value": 1},
            "fee kind with one amount",
        ),
        ("cards_by_fee_max", {"fee_kind": "forex_markup", "max_value": -1}, "non-negative"),
        ("cards_by_fee_max", {"fee_kind": "forex_markup", "max_value": "two"}, "expected a number"),
        ("cards_by_fee_max", {"fee_kind": "forex_markup", "max_value": True}, "expected a number"),
        ("clauses_on_topic_in_force", {"topic": "closure", "date": "1 April 2027"}, "ISO date"),
        (
            "clauses_on_topic_in_force",
            {"topic": "closure", "date": "2027-02-30"},
            "not a valid date",
        ),
        ("clauses_on_topic_in_force", {"topic": "refunds"}, "not a known topic"),
        (
            "compare_cards_fee",
            {"card": "axis-ace", "card_b": "axis-ace", "fee_kind": "annual_fee"},
            "differ",
        ),
        ("cards_rewarding_merchant", {"merchant": "Zepto"}, "not a known merchant"),
        ("clause_versions", {"clause": f"{D25}#99(9)"}, "not a clause key"),
        ("clauses_for_charge_in_force", {"fee_kind": "forex_markup"}, "governing clauses"),
        (
            "clauses_for_charge_in_force",
            {"fee_kind": "annual_fee", "role": "main"},
            "not a known role",
        ),
    ],
)
def test_bad_params_are_rejected_with_a_readable_reason(
    template_id: str, params: dict[str, Any], message: str
) -> None:
    with pytest.raises(TemplateParamError, match=re.escape(message)):
        validate_params(get_template(template_id), params, VOCAB, as_of=AS_OF)


# --- evidence ids and JSON-safe rows ----------------------------------------------------------


def test_rows_are_json_safe_and_name_their_evidence() -> None:
    graph = Graph()
    card = Node(graph, "e1", 1, ["Card"], {"card_id": "axis-ace", "name": "ACE"})
    clause = Node(
        graph, "e2", 2, ["Clause"], {"key": f"{D25}#23(5)", "effective_from": Date(2025, 11, 28)}
    )
    keys = ["card", "clause", "fact_id", "other", "when", "nested", "text"]
    records = [
        [
            card,
            clause,
            "axis-ace:annual_fee_inr:abc",
            "rbi-kyc-master-direction",
            Date(2027, 4, 1),
            {"rules": ["axis-ace:reward_rule:def", f"{MD22}#8(a)"], "m": "m0001"},
            "x" * 200,
        ]
    ]
    rows, evidence = rows_and_evidence(keys, records, VOCAB, max_chars=100)
    json.dumps(rows)  # serialisable
    row = rows[0]
    assert row["card"] == {"_labels": ["Card"], "card_id": "axis-ace", "name": "ACE"}
    assert row["clause"]["effective_from"] == "2025-11-28"
    assert row["when"] == "2027-04-01"
    assert len(row["text"]) == 100
    assert row["text"].endswith("…")
    assert evidence == [
        "kg:Card:axis-ace",
        f"kg:Clause:{D25}#23(5)",
        "kg:Fee:axis-ace:annual_fee_inr:abc",
        "kg:Regulation:rbi-kyc-master-direction",
        "kg:RewardRule:axis-ace:reward_rule:def",
        f"kg:Clause:{MD22}#8(a)",
        "kg:Merchant:m0001",
        f"chunk:{D25}:structural:0028",
        f"chunk:{MD22}:structural:0013",
    ]


def test_bare_chunk_ids_in_results_become_chunk_evidence() -> None:
    _, evidence = rows_and_evidence(
        ["chunks"], [[[f"{D25}:structural:0007", "not-a-chunk"]]], VOCAB, max_chars=100
    )
    assert evidence == [f"chunk:{D25}:structural:0007"]


# --- the retriever (fake executor, fake CLI) --------------------------------------------------


@dataclass
class FakeExecutor:
    """Answers every run with canned rows; records what ran. Raises queued errors first."""

    keys: list[str] = field(default_factory=lambda: ["card_id", "fee_value"])
    records: list[list[Any]] = field(default_factory=lambda: [["axis-ace", 3.5]])
    query_type: str = "r"
    warnings: tuple[str, ...] = ()
    run_errors: list[Exception] = field(default_factory=list)
    runs: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    explains: list[str] = field(default_factory=list)

    def explain(self, cypher: str, *, timeout_s: float) -> Explained:
        self.explains.append(cypher)
        return Explained(self.query_type, self.warnings)

    def run(
        self, cypher: str, params: Mapping[str, Any], *, timeout_s: float, max_rows: int
    ) -> RawResult:
        self.runs.append((cypher, dict(params)))
        if self.run_errors:
            raise self.run_errors.pop(0)
        return RawResult(self.keys, self.records[:max_rows], len(self.records) > max_rows, 1.5)

    def query(self, cypher: str) -> list[dict[str, Any]]:  # pragma: no cover - vocab is given
        raise AssertionError("not used")


@dataclass
class Span:
    kind: str
    id: str
    text: str
    method: str = "exact"
    score: float = 1.0
    meta: dict[str, Any] = field(default_factory=dict)

    def model_dump(self) -> dict[str, Any]:
        return {"kind": self.kind, "id": self.id, "text": self.text}


class FakeLinker:
    def __init__(self, spans: Sequence[Span] = ()) -> None:
        self.spans = list(spans)

    def link(self, text: str, *, use_embedding: bool = True) -> Sequence[Any]:
        return self.spans


def pick(
    template_id: str, params: dict[str, Any], reason: str = "fits"
) -> tuple[int, dict[str, Any]]:
    payload = {"template_id": template_id, "params": params, "reason": reason}
    return 0, cli_payload(
        model="claude-opus-5-5", result=json.dumps(payload), structured_output=payload, num_turns=2
    )


def cypher_out(cypher: str, explanation: str = "x") -> tuple[int, dict[str, Any]]:
    payload = {"cypher": cypher, "explanation": explanation}
    return 0, cli_payload(
        model="claude-opus-5-5", result=json.dumps(payload), structured_output=payload, num_turns=2
    )


@pytest.fixture
def settings(llm_settings: LLMSettings) -> LLMSettings:
    roles = {**llm_settings.roles, "query_gen": ModelRole(model="claude-opus-5-5", effort="medium")}
    return llm_settings.model_copy(update={"roles": roles})


def make(
    settings: LLMSettings,
    runner: FakeRunner,
    executor: FakeExecutor | None = None,
    spans: Sequence[Span] = (),
    **graph: Any,
) -> tuple[GraphRetriever, FakeExecutor]:
    executor = executor or FakeExecutor()
    retriever = GraphRetriever(
        make_client(settings, runner),
        settings=GraphSettings(**graph),
        executor=executor,
        vocabulary=VOCAB,
        linker=FakeLinker(spans),
        schema_card="### Node labels\n- (schema card for tests)",
    )
    return retriever, executor


def system_of(call: dict[str, Any]) -> str:
    command: list[str] = call["command"]
    return command[command.index("--system-prompt") + 1]


def schema_of(call: dict[str, Any]) -> dict[str, Any]:
    command: list[str] = call["command"]
    loaded: dict[str, Any] = json.loads(command[command.index("--json-schema") + 1])
    return loaded


def test_template_path_selects_validates_and_runs(settings: LLMSettings) -> None:
    runner = FakeRunner([pick("cards_by_fee_max", {"fee_kind": "forex_markup", "max_value": 2})])
    spans = [Span("fee", "forex_markup", "forex markup")]
    retriever, executor = make(settings, runner, spans=spans)
    result = retriever.ask("Cards with forex markup of 2% or less?", mode="templates")
    assert result.ok
    assert result.path == "template"
    assert result.template_id == "cards_by_fee_max"
    assert result.params == {"fee_kind": "forex_markup", "max_value": 2}
    cypher, params = executor.runs[0]
    assert cypher == get_template("cards_by_fee_max").cypher
    assert params == {"fee_kind": "forex_markup", "max_value": 2, "row_cap": 50}
    assert result.rows == [{"card_id": "axis-ace", "fee_value": 3.5}]
    assert result.evidence_ids == ["kg:Card:axis-ace"]
    assert (result.llm_calls, result.retried, result.fell_back) == (1, False, False)
    assert result.tokens == {"in": 12, "out": 3, "cache_read": 6000, "cache_write": 0}
    assert result.notional_usd == pytest.approx(0.0012)
    assert result.db_ms == 1.5
    call = runner.calls[0]
    assert "### cards_by_fee_max (T2)" in system_of(call)
    assert "axis-ace: Axis Bank ACE Credit Card" in system_of(call)
    assert call["input"] == (
        "Today's date: 2026-11-21\n\nLinked entities:\n"
        '- fee: forex_markup ("forex markup", exact 1.00)\n\n'
        "Question: Cards with forex markup of 2% or less?"
    )
    assert schema_of(call) == params_json_schema()
    assert "claude-opus-5-5" in call["command"]


def test_static_context_is_identical_across_questions(settings: LLMSettings) -> None:
    runner = FakeRunner(
        [
            pick("card_fee", {"card": "axis-ace", "fee_kind": "annual_fee"}),
            pick("card_fee", {"card": "hdfc-millennia", "fee_kind": "annual_fee"}),
            cypher_out("MATCH (c:Card) RETURN c.card_id"),
            cypher_out("MATCH (c:Card) RETURN c.name"),
        ]
    )
    retriever, _ = make(settings, runner)
    retriever.ask("ACE annual fee?", mode="templates")
    retriever.ask("Millennia annual fee?", mode="templates", as_of=date(2027, 1, 1))
    retriever.ask("q3", mode="text2cypher")
    retriever.ask("q4", mode="text2cypher")
    systems = [system_of(c) for c in runner.calls]
    assert systems[0] == systems[1]
    assert systems[2] == systems[3]
    assert systems[0] != systems[2]
    assert "Today's date: 2027-01-01" in runner.calls[1]["input"]
    assert "(schema card for tests)" in systems[2]
    assert schema_of(runner.calls[2]) == TEXT2CYPHER_SCHEMA


def test_bad_params_trigger_one_retry_with_the_error(settings: LLMSettings) -> None:
    runner = FakeRunner(
        [
            pick("card_fee", {"card": "hdfc-milenia", "fee_kind": "annual_fee"}),
            pick("card_fee", {"card": "hdfc-millennia", "fee_kind": "annual_fee"}),
        ]
    )
    retriever, executor = make(settings, runner)
    result = retriever.ask("Millenia annual fee?", mode="templates")
    assert result.ok
    assert result.retried
    assert result.llm_calls == 2
    assert [a.stage for a in result.attempts] == ["validation", "ok"]
    retry = runner.calls[1]["input"]
    assert "did you mean 'hdfc-millennia'" in retry
    assert '"card": "hdfc-milenia"' in retry
    assert len(executor.runs) == 1


def test_template_path_gives_up_after_one_retry(settings: LLMSettings) -> None:
    runner = FakeRunner([pick("card_fee", {"fee_kind": "annual_fee"})] * 2)
    retriever, executor = make(settings, runner)
    result = retriever.ask("annual fee?", mode="templates")
    assert not result.ok
    assert result.path is None
    assert "card: required" in (result.error or "")
    assert result.llm_calls == 2
    assert not executor.runs


def test_execution_error_on_a_template_is_retried(settings: LLMSettings) -> None:
    runner = FakeRunner([pick("card_benefits", {"card": "axis-ace"})] * 2)
    executor = FakeExecutor(run_errors=[CypherExecutionError("timed out")])
    retriever, _ = make(settings, runner, executor)
    result = retriever.ask("ACE perks?", mode="templates")
    assert result.ok
    assert result.retried
    assert "execution: timed out" in runner.calls[1]["input"]


def test_no_template_is_a_valid_answer_and_both_falls_back(settings: LLMSettings) -> None:
    runner = FakeRunner([pick(NO_TEMPLATE, {}, "needs the user's statements")])
    retriever, executor = make(settings, runner)
    declined = retriever.ask("How much did I spend?", mode="templates")
    assert declined.path is None
    assert "no template fits" in (declined.error or "")
    assert declined.attempts[0].stage == "declined"
    assert not executor.runs

    runner = FakeRunner(
        [
            pick(NO_TEMPLATE, {}, "long tail"),
            cypher_out("MATCH (c:Card) RETURN c.card_id AS card_id"),
        ]
    )
    retriever, executor = make(settings, runner)
    result = retriever.ask("Something unusual?", mode="both")
    assert result.ok
    assert result.path == "text2cypher"
    assert result.fell_back
    assert result.llm_calls == 2
    assert [a.path for a in result.attempts] == ["template", "text2cypher"]
    assert executor.runs[0][0].endswith("LIMIT 50")


def test_both_uses_only_the_template_when_it_works(settings: LLMSettings) -> None:
    runner = FakeRunner([pick("card_benefits", {"card": "axis-ace"})])
    retriever, _ = make(settings, runner)
    result = retriever.ask("ACE perks?", mode="both")
    assert result.path == "template"
    assert not result.fell_back
    assert result.llm_calls == 1


def test_text2cypher_validates_explains_and_runs(settings: LLMSettings) -> None:
    runner = FakeRunner([cypher_out("MATCH (c:Card) RETURN c.card_id AS card_id")])
    retriever, executor = make(settings, runner)
    result = retriever.ask("All cards?", mode="text2cypher")
    assert result.ok
    assert result.path == "text2cypher"
    assert result.cypher == "MATCH (c:Card) RETURN c.card_id AS card_id\nLIMIT 50"
    assert executor.explains == [result.cypher]
    assert executor.runs == [(result.cypher, {})]


def test_text2cypher_write_is_rejected_then_retried(settings: LLMSettings) -> None:
    runner = FakeRunner(
        [
            cypher_out("MATCH (c:Card) SET c.seen = true RETURN c"),
            cypher_out("MATCH (c:Card) RETURN c"),
        ]
    )
    retriever, executor = make(settings, runner)
    result = retriever.ask("cards?", mode="text2cypher")
    assert result.ok
    assert result.retried
    assert result.attempts[0].stage == "validation"
    assert "SET is not allowed" in runner.calls[1]["input"]
    assert len(executor.explains) == 1  # the write never reached Neo4j


def test_neo4j_read_only_check_and_unknown_names_are_enforced(settings: LLMSettings) -> None:
    runner = FakeRunner([cypher_out("MATCH (c:Card) RETURN c")] * 2)
    retriever, executor = make(settings, runner, FakeExecutor(query_type="rw"))
    result = retriever.ask("cards?", mode="text2cypher")
    assert not result.ok
    assert "not read-only" in (result.error or "")
    assert not executor.runs

    runner = FakeRunner([cypher_out("MATCH (c:Card) RETURN c.nope")] * 2)
    executor = FakeExecutor(warnings=("The property `nope` does not exist",))
    retriever, _ = make(settings, runner, executor)
    result = retriever.ask("card names?", mode="text2cypher")  # not the cached question
    assert not result.ok
    assert "nope" in (result.error or "")
    assert not executor.runs
    assert "The property `nope` does not exist" in runner.calls[1]["input"]


def test_text2cypher_can_decline(settings: LLMSettings) -> None:
    runner = FakeRunner([cypher_out("", "needs transactions")])
    retriever, _ = make(settings, runner)
    result = retriever.ask("my spend?", mode="text2cypher")
    assert result.path is None
    assert "not answerable from the graph" in (result.error or "")
    assert result.llm_calls == 1


def test_run_template_needs_no_llm(settings: LLMSettings) -> None:
    executor = FakeExecutor()
    retriever = GraphRetriever(None, settings=GraphSettings(), executor=executor, vocabulary=VOCAB)
    values, raw = retriever.run_template("card_benefits", {"card": "axis-ace"})
    assert values == {"card": "axis-ace"}
    assert raw.keys == ["card_id", "fee_value"]
    with pytest.raises(RuntimeError, match="no LLM client"):
        retriever.ask("x", mode="templates")


def test_entities_render_one_line_each() -> None:
    assert render_entities([]) == "(none found)"
    text = render_entities(
        [Span("date", "2027-04-01", "1 April 2027", "pattern", 1.0, {"relation": "from"})]
    )
    assert text == '- date: 2027-04-01 ("1 April 2027", pattern 1.00, from)'


def test_result_context_and_serialisation(settings: LLMSettings) -> None:
    runner = FakeRunner([pick("card_benefits", {"card": "axis-ace"})])
    retriever, _ = make(settings, runner)
    result = retriever.ask("ACE perks?", mode="templates")
    context = result.as_context()
    assert context.startswith('Template card_benefits {"card": "axis-ace"}')
    assert '"card_id": "axis-ace"' in context
    dumped = result.model_dump(mode="json")
    assert dumped["as_of"] == "2026-11-21"
    assert dumped["mode"] == "templates"


def test_query_generation_role_is_configurable(settings: LLMSettings) -> None:
    """E5 swaps the Cypher-generation model tier: the retriever's ``role`` picks the model."""
    roles = {**settings.roles, "mid": ModelRole(model="claude-sonnet-5-5", effort="medium")}
    tiered = settings.model_copy(update={"roles": roles})
    payload = {"template_id": "card_benefits", "params": {"card": "axis-ace"}, "reason": "x"}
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
    retriever, _ = make(tiered, runner)
    assert retriever.role == "query_gen"
    retriever = GraphRetriever(
        make_client(tiered, runner),
        settings=GraphSettings(),
        executor=FakeExecutor(),
        vocabulary=VOCAB,
        linker=FakeLinker(),
        schema_card="card",
        role="mid",
    )
    assert retriever.ask("ACE perks?", mode="templates").ok
    command = runner.calls[0]["command"]
    assert command[command.index("--model") + 1] == "claude-sonnet-5-5"
    with pytest.raises(KeyError, match="unknown LLM role"):
        GraphRetriever(
            make_client(tiered, runner),
            settings=GraphSettings(),
            executor=FakeExecutor(),
            vocabulary=VOCAB,
            role="nope",
        )


def test_lazy_prompts_and_linker_are_built_once_across_threads(
    settings: LLMSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One retriever serves the runner's threads: each lazy piece is built exactly once."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from cardpilot.kg import link
    from cardpilot.retrieval import graph as graph_module

    builds = {"card": 0, "linker": 0}
    start = threading.Barrier(8)

    def slow_card(run: Any, vocab: Any) -> str:
        builds["card"] += 1
        time.sleep(0.05)  # widen the race window
        return "### schema card"

    class SlowLinker:
        @classmethod
        def from_project(cls, **kwargs: Any) -> FakeLinker:
            builds["linker"] += 1
            time.sleep(0.05)
            return FakeLinker()

    monkeypatch.setattr(graph_module, "build_schema_card", slow_card)
    monkeypatch.setattr(link, "EntityLinker", SlowLinker)
    retriever = GraphRetriever(
        make_client(settings, FakeRunner()),
        settings=GraphSettings(),
        executor=FakeExecutor(),
        vocabulary=VOCAB,
    )

    def touch(_: int) -> tuple[str, str, Any]:
        start.wait()
        return retriever.cypher_system_prompt, retriever.template_system_prompt, retriever.linker

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(touch, range(8)))
    assert builds == {"card": 1, "linker": 1}
    assert len({id(r[2]) for r in results}) == 1
    assert len({r[0] for r in results}) == len({r[1] for r in results}) == 1
    retriever.prepare()  # idempotent
    assert builds["card"] == 1
