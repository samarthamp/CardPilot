"""Fake retrievers and routers for the arm, workflow and router tests (no stores, no models).

Importable as ``fixtures.fake_stores`` (pytest puts ``tests/`` on ``sys.path``).
"""

from __future__ import annotations

import json
import threading
from datetime import date
from typing import Any

from cardpilot.agent.state import Store
from cardpilot.evaluation.schema import Tokens
from cardpilot.retrieval.graph import GraphAttempt, GraphResult
from cardpilot.retrieval.sql import SQLAttempt, SQLResult, evidence_ids_for
from cardpilot.retrieval.vector import VectorConfig, VectorHit, VectorResult
from cardpilot.router.base import RouteDecision

OPUS = "claude-opus-5-5"
AS_OF = date(2026, 11, 21)
USER = "u0001"


def structured(answer: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """A FakeRunner outcome: a structured-output reply."""
    from helpers import cli_payload

    return 0, cli_payload(
        model=OPUS, result=json.dumps(answer), structured_output=answer, num_turns=2
    )


def reply(citations: list[str], value: Any = None, abstained: bool = False) -> dict[str, Any]:
    return {"answer": "canned", "value": value, "citations": citations, "abstained": abstained}


# --- vector ----------------------------------------------------------------------------------


def hit(chunk_id: str, text: str, rank: int = 1, score: float | None = None) -> VectorHit:
    return VectorHit(
        chunk_id=chunk_id,
        rank=rank,
        score=0.9 / rank if score is None else score,
        retrieval_score=0.03,
        text=text,
        payload={
            "chunk_id": chunk_id,
            "source_id": chunk_id.split(":", 1)[0],
            "kind": "rbi_direction",
            "page_start": 12,
            "page_end": 12,
            "text": text,
        },
    )


HITS = [
    hit("rbi-cc-dc-directions-2025:structural:0042", "Late fee only after 3 days past due."),
    hit("hdfc-mitc:structural:0007", "Late payment charges per slab.", rank=2),
]


class FakeVector:
    def __init__(self, hits: list[VectorHit] | None = None, *, rerank: bool = True) -> None:
        self.hits = HITS if hits is None else hits
        self.rerank = rerank
        self.queries: list[str] = []
        self._lock = threading.Lock()

    @property
    def config(self) -> VectorConfig:
        return VectorConfig(rerank=self.rerank, k=5)

    def search(self, query: str) -> VectorResult:
        with self._lock:
            self.queries.append(query)
        return VectorResult(
            query=query,
            config=self.config,
            hits=self.hits,
            encode_ms=5.0,
            search_ms=10.0,
            rerank_ms=20.0,
        )


# --- graph -----------------------------------------------------------------------------------

FEE_COLUMNS = ["card_id", "card_name", "fee_kind", "amount_inr", "fact_id"]
FEE_ROWS = [
    {
        "card_id": "hdfc-millennia",
        "card_name": "HDFC Bank Millennia Credit Card",
        "fee_kind": "annual_fee",
        "amount_inr": 1000,
        "fact_id": "hdfc-millennia:annual_fee",
    },
    {
        "card_id": "axis-ace",
        "card_name": "Axis Bank ACE Credit Card",
        "fee_kind": "annual_fee",
        "amount_inr": 499,
        "fact_id": "axis-ace:annual_fee",
    },
]
FEE_IDS = [
    "kg:Card:hdfc-millennia",
    "kg:Fee:hdfc-millennia:annual_fee",
    "kg:Card:axis-ace",
    "kg:Fee:axis-ace:annual_fee",
]

CLAUSE_COLUMNS = ["clause_key", "para", "text", "chunk_ids"]
CLAUSE_ROWS = [
    {
        "clause_key": "rbi-cc-dc-directions-2025#23(5)",
        "para": "23(5)",
        "text": "Late payment charges only when past due for more than three days.",
        "chunk_ids": ["rbi-cc-dc-directions-2025:structural:0042"],
    }
]
CLAUSE_IDS = [
    "kg:Clause:rbi-cc-dc-directions-2025#23(5)",
    "chunk:rbi-cc-dc-directions-2025:structural:0042",
]


def graph_result(
    columns: list[str],
    rows: list[dict[str, Any]],
    evidence_ids: list[str],
    *,
    path: str = "template",
    template_id: str | None = "compare_cards_fee",
    params: dict[str, Any] | None = None,
    cypher: str = "MATCH (c:Card) RETURN c",
    error: str | None = None,
    stage: str = "ok",
    llm_calls: int = 1,
) -> GraphResult:
    attempt = GraphAttempt(
        path=path,  # type: ignore[arg-type]
        template_id=template_id if path == "template" else None,
        params=params if path == "template" else None,
        cypher=cypher,
        explanation="Compares fees.",
        stage=stage,  # type: ignore[arg-type]
        error=error,
    )
    ok = error is None
    return GraphResult(
        question="q",
        as_of=AS_OF,
        mode="both",
        path=path if ok else None,  # type: ignore[arg-type]
        template_id=template_id if path == "template" else None,
        params=(params if params is not None else {"cards": ["hdfc-millennia", "axis-ace"]})
        if path == "template"
        else None,
        cypher=cypher,
        explanation="Compares fees.",
        columns=columns if ok else [],
        rows=rows if ok else [],
        row_count=len(rows) if ok else 0,
        truncated=False,
        evidence_ids=evidence_ids if ok else [],
        linked_entities=[],
        fell_back=False,
        retried=llm_calls > 1,
        attempts=[attempt],
        error=error,
        llm_calls=llm_calls,
        cache_hits=0,
        tokens={"in": 50, "out": 20, "cache_read": 3000, "cache_write": 500},
        notional_usd=0.02,
        llm_ms=1500.0,
        db_ms=8.0,
    )


FEES = graph_result(FEE_COLUMNS, FEE_ROWS, FEE_IDS)
CLAUSES = graph_result(CLAUSE_COLUMNS, CLAUSE_ROWS, CLAUSE_IDS, template_id="clause_versions")
GRAPH_EMPTY = graph_result(FEE_COLUMNS, [], [])
GRAPH_DECLINED = graph_result([], [], [], error="no template fits: x", stage="declined")
GRAPH_FAILED = graph_result([], [], [], error="execution: boom", stage="execution", llm_calls=2)


class FakeGraph:
    def __init__(self, result: GraphResult | list[GraphResult] = FEES) -> None:
        self.results = result if isinstance(result, list) else [result]
        self.questions: list[str] = []
        self.modes: list[Any] = []
        self._lock = threading.Lock()

    def ask(self, question: str, *, mode: Any = None) -> GraphResult:
        with self._lock:
            self.questions.append(question)
            self.modes.append(mode)
            index = min(len(self.questions), len(self.results)) - 1
        return self.results[index]


# --- sql -------------------------------------------------------------------------------------


def sql_result(
    columns: list[str],
    rows: list[dict[str, Any]],
    *,
    sql: str = "SELECT 1",
    error: str | None = None,
    stage: str = "ok",
    llm_calls: int = 1,
    user_id: str = USER,
) -> SQLResult:
    attempt = SQLAttempt(sql=sql, explanation="Sums things.", stage=stage, error=error)  # type: ignore[arg-type]
    ok = error is None
    return SQLResult(
        question="q",
        user_id=user_id,
        sql=sql,
        executed_sql="WITH ... " + sql,
        explanation="Sums things.",
        columns=columns if ok else [],
        rows=rows if ok else [],
        row_count=len(rows) if ok else 0,
        truncated=False,
        evidence_ids=evidence_ids_for(columns, rows, sql, user_id) if ok else [],
        retried=llm_calls > 1,
        attempts=[attempt],
        error=error,
        llm_calls=llm_calls,
        cache_hits=0,
        tokens={"in": 100, "out": 50, "cache_read": 4000, "cache_write": 1000},
        notional_usd=0.05,
        llm_ms=2000.0,
        exec_ms=15.0,
    )


AGG = sql_result(
    ["category", "spend_inr"],
    [{"category": "dining", "spend_inr": 4250.5}],
    sql="SELECT category, SUM(amount_inr) AS spend_inr FROM transactions GROUP BY 1",
)
SQL_EMPTY = sql_result(["spend_inr"], [], sql="SELECT SUM(amount_inr) AS spend_inr WHERE 1=0")
SQL_FAILED = sql_result([], [], error="execution: Binder Error", stage="execution", llm_calls=2)


class FakeSQL:
    def __init__(self, result: SQLResult | list[SQLResult] = AGG) -> None:
        self.results = result if isinstance(result, list) else [result]
        self.questions: list[str] = []
        self.users: list[str] = []
        self._lock = threading.Lock()

    def for_user(self, user_id: str) -> FakeSQL:
        with self._lock:
            self.users.append(user_id)
        return self

    def ask(self, question: str) -> SQLResult:
        with self._lock:
            self.questions.append(question)
            index = min(len(self.questions), len(self.results)) - 1
        return self.results[index]


# --- routers ---------------------------------------------------------------------------------


class FakeRouter:
    """Returns a fixed decision (or one per question text) and records what it was asked."""

    name = "fake"

    def __init__(
        self,
        decision: RouteDecision | None = None,
        by_question: dict[str, RouteDecision] | None = None,
    ) -> None:
        self.decision = decision or RouteDecision(stores=["vector"])
        self.by_question = by_question or {}
        self.calls: list[tuple[str, str | None]] = []
        self._lock = threading.Lock()

    def route(self, question: str, *, user_id: str | None = None) -> RouteDecision:
        with self._lock:
            self.calls.append((question, user_id))
        return self.by_question.get(question, self.decision)


def decision(
    stores: list[Store],
    *,
    ranking: list[Store] | None = None,
    sub_questions: dict[Store, str] | None = None,
    llm_calls: int = 0,
) -> RouteDecision:
    extra: dict[str, Any] = {}
    if llm_calls:
        extra = {
            "llm_calls": llm_calls,
            "tokens": Tokens.model_validate(
                {"in": 7, "out": 9, "cache_read": 2000, "cache_write": 0}
            ),
            "notional_usd": 0.01,
            "llm_ms": 900.0,
        }
    return RouteDecision(
        stores=stores, ranking=ranking or [], sub_questions=sub_questions or {}, **extra
    )


# --- learned router --------------------------------------------------------------------------


class KeywordEncoder:
    """Deterministic 'embeddings': normalised keyword-group indicators (no model)."""

    GROUPS = (
        ("i", "my", "me", "spend", "spent", "statement", "charged", "paid", "month"),
        ("card", "cards", "fee", "reward", "rewards", "cashback", "lounge", "compare"),
        ("rbi", "rule", "rules", "bank", "must", "allowed", "days", "complaint"),
        ("bitcoin", "weather", "cricket", "stock", "recipe", "movie"),
        ("2027", "change", "changes", "amended", "from"),
    )

    def __init__(self) -> None:
        self.name = "keyword-toy"
        self.calls = 0

    def encode_queries(self, texts: Any) -> Any:
        import numpy as np

        self.calls += 1
        rows = []
        for text in texts:
            words = text.lower().replace("?", " ").replace(",", " ").split()
            v = np.array([float(sum(w in g for w in words)) for g in self.GROUPS]) + 0.01
            rows.append(v / np.linalg.norm(v))
        return np.stack(rows)


TOY: tuple[list[str], list[list[str]]] = (
    [
        "How much did I spend last month?",
        "What was my statement balance?",
        "Was I charged a late fee this month?",
        "How much have I paid on my statement?",
        "Which card has the lowest annual fee?",
        "Compare the cashback of these cards",
        "Which cards give lounge access?",
        "Best reward card for dining?",
        "Can the bank charge a fee under RBI rules?",
        "How many days must the bank take to resolve a complaint?",
        "Is the bank allowed to call me at night under RBI rules?",
        "What must the bank do before closing my account?",
        "What is the price of bitcoin?",
        "What's the weather tomorrow?",
        "Who won the cricket match?",
        "Give me a recipe for biryani",
        "What changes in late fee rules from 2027?",
        "Which rules are amended from April 2027?",
    ],
    [
        ["sql"],
        ["sql"],
        ["sql"],
        ["sql"],
        ["graph"],
        ["graph"],
        ["graph"],
        ["graph"],
        ["vector"],
        ["vector"],
        ["vector"],
        ["vector"],
        [],
        [],
        [],
        [],
        ["graph", "vector"],
        ["graph", "vector"],
    ],
)
