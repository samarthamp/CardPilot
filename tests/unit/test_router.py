"""Routers for A5-A8: the decision contract, the LLM router (FakeRunner), the learned router on
a toy set (fake encoder), the keyword-rules router (small real linker) and the oracle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from cardpilot.config import LLMSettings, ModelRole
from cardpilot.evaluation.schema import GoldenItem
from cardpilot.kg.link import EntityLinker, build_dictionary
from cardpilot.router.base import RouteDecision, Router, complete_ranking
from cardpilot.router.learned import (
    LABELS,
    LearnedRouter,
    LearnedRouterNotTrainedError,
    label_matrix,
)
from cardpilot.router.llm import LLMRouter, parse_decision, router_json_schema
from cardpilot.router.oracle import OracleMissError, OracleRouter
from cardpilot.router.rules import KeywordRouter
from fixtures.fake_stores import OPUS, TOY, USER, KeywordEncoder
from helpers import FakeRunner, cli_payload, make_client

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
AS_OF_YEAR = 2026


# --- the decision -----------------------------------------------------------------------------


def test_route_decision_normalises_and_validates() -> None:
    d = RouteDecision(
        stores=["graph", "graph", "vector"],
        sub_questions={"graph": "  fee of card X ", "sql": "unused", "vector": "  "},
        ranking=["sql"],
    )
    assert d.stores == ["graph", "vector"]
    assert d.sub_questions == {"graph": "fee of card X"}  # chosen stores only, blanks dropped
    assert d.ranking == ["graph", "vector", "sql"]
    assert d.question_for("graph", "full") == "fee of card X"
    assert d.question_for("vector", "full") == "full"

    oos = RouteDecision(stores=["vector"], out_of_scope=True, sub_questions={"vector": "x"})
    assert oos.stores == []
    assert oos.sub_questions == {}
    with pytest.raises(ValidationError, match="at least one store"):
        RouteDecision(stores=[])
    assert complete_ranking(["sql"]) == ["sql", "vector", "graph"]


# --- oracle (A8) ------------------------------------------------------------------------------


def golden(qid: str, question: str, stores: list[str], user: str | None = None) -> GoldenItem:
    abstain = not stores
    return GoldenItem.model_validate(
        {
            "qid": qid,
            "type": "T6" if abstain else "T2",
            "question": question,
            "gold": {
                "answer": "x",
                "value": None,
                "value_type": "none" if abstain else "text",
                "stores": stores,
                "abstain": abstain,
            },
            "meta": {"user_id": user} if user else {},
        }
    )


def test_oracle_maps_questions_to_gold_stores_and_t6_to_out_of_scope() -> None:
    router = OracleRouter.from_golden(FIXTURES / "golden_routed.jsonl")
    assert isinstance(router, Router)
    sql = router.route("How much did I spend on food delivery in August 2026?", user_id="u0366")
    assert sql.stores == ["sql"]
    assert not sql.out_of_scope
    temporal = router.route("  What changes in the late-payment charge rules from 1 April 2027? ")
    assert temporal.stores == ["graph", "vector"]
    assert router.route("How much is one Bitcoin in rupees today?").out_of_scope
    with pytest.raises(OracleMissError, match="not in the oracle golden set"):
        router.route("A question nobody wrote?")


def test_oracle_matches_the_redacted_question_and_disambiguates_by_user() -> None:
    items = [
        golden("q1", "My PAN is ABCPE1234F. Which card suits me?", ["graph"]),
        golden("q2", "How much did I spend?", ["sql"], user="u0001"),
        golden("q3", "How much did I spend?", ["sql", "graph"], user="u0002"),
    ]
    router = OracleRouter(items)
    assert router.route("My PAN is [PAN]. Which card suits me?").stores == ["graph"]
    assert router.route("How much did I spend?", user_id="u0002").stores == ["sql", "graph"]
    with pytest.raises(OracleMissError, match="different gold stores"):
        router.route("How much did I spend?", user_id="u0009")
    with pytest.raises(FileNotFoundError):
        OracleRouter.from_golden(FIXTURES / "nope.jsonl")


# --- LLM router (A5) --------------------------------------------------------------------------


@pytest.fixture
def settings(llm_settings: LLMSettings) -> LLMSettings:
    roles = {**llm_settings.roles, "router": ModelRole(model=OPUS, effort="medium")}
    return llm_settings.model_copy(update={"roles": roles})


def routed(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    return 0, cli_payload(
        model=OPUS, result=json.dumps(payload), structured_output=payload, num_turns=2
    )


def llm_router(settings: LLMSettings, runner: FakeRunner) -> LLMRouter:
    return LLMRouter(
        make_client(settings, runner),
        as_of=__import__("datetime").date(2026, 11, 21),
        cards="- HDFC Bank Millennia Credit Card (hdfc-millennia, issuer hdfc)",
        documents="- RBI Directions 2025 (regulation)",
    )


def test_llm_router_routes_with_one_structured_call_and_reports_its_cost(
    settings: LLMSettings,
) -> None:
    runner = FakeRunner(
        [
            routed(
                {
                    "rationale": "own spend plus card rules",
                    "out_of_scope": False,
                    "stores": ["sql", "graph"],
                    "ranking": ["sql", "graph", "vector"],
                    "sub_questions": {"vector": "", "graph": "Reward rate of my cards", "sql": ""},
                }
            )
        ]
    )
    router = llm_router(settings, runner)
    d = router.route("Which of my cards earns most on my dining spend?", user_id=USER)
    assert d.stores == ["sql", "graph"]
    assert d.sub_questions == {"graph": "Reward rate of my cards"}
    assert d.ranking == ["sql", "graph", "vector"]
    assert (d.llm_calls, d.notional_usd) == (1, pytest.approx(0.0012))
    assert d.tokens.cache_read == 6000

    call = runner.calls[0]
    command = call["command"]
    system = command[command.index("--system-prompt") + 1]
    assert "HDFC Bank Millennia Credit Card" in system
    assert "{{" not in system
    assert "Cardholder selected: yes" in call["input"]
    assert "Which of my cards" in call["input"]
    assert json.loads(command[command.index("--json-schema") + 1]) == router_json_schema()
    assert command[command.index("--model") + 1] == OPUS


def test_llm_router_postprocessing() -> None:
    d, notes = parse_decision(
        {"out_of_scope": False, "stores": ["sql"], "ranking": ["sql", "graph"]}, user_id=None
    )
    assert d.stores == ["graph"]
    assert "sql dropped" in notes[0]
    d, _ = parse_decision({"out_of_scope": True, "stores": ["vector"]}, user_id=USER)
    assert d.out_of_scope
    assert d.stores == []
    d, notes = parse_decision("garbage", user_id=None)
    assert d.stores == ["vector", "graph"]
    assert "invalid" in notes[0]
    d, notes = parse_decision({"out_of_scope": False, "stores": ["nope"]}, user_id=USER)
    assert d.stores == ["vector", "graph", "sql"]
    assert "no store chosen" in notes[0]


def test_llm_router_fails_fast_on_an_unknown_role(settings: LLMSettings) -> None:
    from datetime import date

    with pytest.raises(KeyError):
        LLMRouter(
            make_client(settings, FakeRunner()),
            as_of=date(2026, 1, 1),
            cards="",
            documents="",
            role="nope",
        )


# --- learned router (A6) ----------------------------------------------------------------------


def test_label_matrix_adds_the_none_label() -> None:
    m = label_matrix([["sql"], [], ["graph", "vector"]])
    assert LABELS == ("vector", "graph", "sql", "none")
    assert m.tolist() == [[0, 0, 1, 0], [0, 0, 0, 1], [1, 1, 0, 0]]
    with pytest.raises(ValueError, match="unknown"):
        label_matrix([["web"]])


def test_learned_router_fits_predicts_and_round_trips(tmp_path: Path) -> None:
    encoder = KeywordEncoder()
    router = LearnedRouter(encoder).fit(*TOY)
    assert router.trained["n"] == len(TOY[0])
    assert router.trained["label_counts"]["none"] == 4

    def stores(q: str, user: str | None = USER) -> list[str]:
        return list(router.route(q, user_id=user).stores)

    assert stores("How much did I spend on my card this month?")[0] == "sql"
    assert stores("Which cards have the best cashback rewards?")[0] == "graph"
    assert stores("What do RBI rules say the bank must do?")[0] == "vector"
    assert router.route("What is the bitcoin price?").out_of_scope
    no_user = router.route("How much did I spend this month?", user_id=None)
    assert "sql" not in no_user.stores
    assert no_user.stores
    d = router.route("Which card has the lowest fee?", user_id=USER)
    assert d.scores is not None
    assert set(d.scores) == {"vector", "graph", "sql"}
    assert d.llm_calls == 0

    path = router.save(tmp_path / "m" / "router.joblib")
    loaded = LearnedRouter.load(path, encoder)
    qs = ["Compare card fees", "Was I charged interest?", "Who won the cricket?"]
    np.testing.assert_allclose(loaded.predict_proba(qs), router.predict_proba(qs))
    assert loaded.trained == router.trained
    assert LearnedRouter.load(path, encoder, threshold=0.9).threshold == 0.9

    other = KeywordEncoder()
    other.name = "bge-base"
    with pytest.raises(ValueError, match="trained with embedder"):
        LearnedRouter.load(path, other)


def test_learned_router_without_a_model_says_so(tmp_path: Path) -> None:
    router = LearnedRouter(KeywordEncoder())
    assert not router.is_trained
    with pytest.raises(LearnedRouterNotTrainedError):
        router.route("anything")
    with pytest.raises(LearnedRouterNotTrainedError):
        router.save(tmp_path / "x.joblib")
    with pytest.raises(LearnedRouterNotTrainedError, match="router-train split"):
        LearnedRouter.load(tmp_path / "missing.joblib", KeywordEncoder())
    with pytest.raises(ValueError, match="threshold"):
        LearnedRouter(KeywordEncoder(), threshold=1.5)


# --- keyword rules (A7) -----------------------------------------------------------------------

CARDS = [
    {"card_id": "hdfc-millennia", "name": "HDFC Bank Millennia Credit Card"},
    {"card_id": "axis-ace", "name": "Axis Bank ACE Credit Card"},
    {"card_id": "sbi-cashback", "name": "Cashback SBI Card"},
]
MERCHANTS = [
    {"merchant_id": "m1", "name": "Swiggy", "category": "food_delivery"},
    {"merchant_id": "m3", "name": "Zomato", "category": "food_delivery"},
]


@pytest.fixture(scope="module")
def rules() -> KeywordRouter:
    from datetime import date

    dictionary = build_dictionary(
        cards=CARDS,
        merchants=MERCHANTS,
        clause_keys=["rbi-cc-dc-directions-2025#23", "rbi-cc-dc-directions-2025#23(5)"],
    )
    return KeywordRouter(EntityLinker(dictionary, encoder_factory=None), as_of=date(2026, 11, 21))


@pytest.mark.parametrize(
    ("question", "user", "expected"),
    [
        ("How much did I spend on Swiggy in March 2026?", USER, ["sql"]),
        ("What was my statement balance last month?", USER, ["sql"]),
        ("Which cards give domestic lounge access?", None, ["graph"]),
        ("Compare the annual fee of HDFC Millennia and Axis ACE", None, ["graph"]),
        ("Which card gives the best rewards on Zomato?", None, ["graph"]),
        ("What does RBI say about closing a credit card?", None, ["vector"]),
        ("Can the bank charge a late fee two days after the due date?", None, ["vector"]),
        ("What changes in late-payment rules from 1 April 2027?", None, ["graph", "vector"]),
        ("Which version of para 23(5) was in force in 2025?", None, ["graph", "vector"]),
        (
            "Was the late fee on my August statement correct under my card's fee schedule "
            "and RBI rules?",
            USER,
            ["sql", "graph", "vector"],
        ),
        ("Which of my cards should I have used for my Swiggy orders?", USER, ["sql", "graph"]),
        ("Tell me something nice", None, ["vector"]),  # nothing matched
    ],
)
def test_keyword_rules(
    rules: KeywordRouter, question: str, user: str | None, expected: list[str]
) -> None:
    d = rules.route(question, user_id=user)
    assert d.stores == expected, d.rationale
    assert not d.out_of_scope
    assert d.llm_calls == 0


def test_keyword_rules_skip_sql_without_a_cardholder(rules: KeywordRouter) -> None:
    d = rules.route("How much did I spend on Swiggy in March 2026?", user_id=None)
    assert "sql" not in d.stores
    assert d.stores == ["vector"]  # the merchant is a spend question, not a card attribute
