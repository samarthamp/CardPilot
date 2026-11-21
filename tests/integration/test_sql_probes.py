"""LIVE probe of text-to-SQL: user-specific questions against the real warehouse.

Each probe carries its own gold SQL, written by hand and run directly on the warehouse (not
through the retriever), so the gold follows a regenerated warehouse. A probe is answered
correctly when every gold value appears among the result cells: numbers within ±0.5%, text as
a case-insensitive substring. Where a question has two defensible readings (e.g. "interest"
with or without its GST) the gold lists both alternatives.

None of these questions is in the few-shot bank (``src/cardpilot/retrieval/sql_examples.yaml``).

Run once, on purpose (it spends subscription quota; ~8-10 Opus calls, cached afterwards)::

    uv run pytest -m live -s tests/integration/test_sql_probes.py
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import duckdb
import pytest

from cardpilot.config import get_settings, resolve_path
from cardpilot.llm.client import LLMClient
from cardpilot.retrieval.sql import SQLResult, SQLRetriever, Warehouse

pytestmark = pytest.mark.live

TOLERANCE = 0.005


@dataclass(frozen=True)
class Probe:
    user_id: str
    question: str
    # Gold SQL with one ? for the user id; its single row holds the gold values. Each gold
    # value is a tuple of acceptable alternatives (columns named <name>__alt<n> are alternatives
    # to <name>).
    gold_sql: str


PROBES: tuple[Probe, ...] = (
    Probe(
        "u0365",
        "How much did I spend on food delivery in Q2 2026 (Apr–Jun) compared with Q1 (Jan–Mar)?",
        """SELECT
             SUM(t.amount_inr) FILTER (WHERE t.txn_at >= '2026-01-01' AND t.txn_at < '2026-04-01')
               AS q1,
             SUM(t.amount_inr) FILTER (WHERE t.txn_at >= '2026-04-01' AND t.txn_at < '2026-07-01')
               AS q2
           FROM transactions t JOIN merchants m USING (merchant_id)
           JOIN user_cards uc USING (user_card_id)
           WHERE uc.user_id = ? AND m.category = 'food_delivery'""",
    ),
    Probe(
        "u0365",
        "Which of my cards had the highest interest charges, and how much were they?",
        """SELECT c.name AS card, c.card_id AS card__alt1, SUM(s.interest_inr) AS interest,
             SUM(s.interest_inr) + COALESCE(SUM(g.gst), 0) AS interest__alt1
           FROM statements s JOIN user_cards uc USING (user_card_id) JOIN cards c USING (card_id)
           LEFT JOIN (
             SELECT l.statement_id, SUM(x.amount_inr) AS gst FROM statement_lines l
             JOIN statement_lines x ON x.related_line_id = l.line_id AND x.line_type = 'gst'
             WHERE l.line_type = 'finance_charge' GROUP BY 1
           ) g USING (statement_id)
           WHERE uc.user_id = ? GROUP BY 1, 2 ORDER BY 3 DESC LIMIT 1""",
    ),
    Probe(
        "u0365",
        "How much have I paid in late fees in total, including the GST on them?",
        """SELECT SUM(l.amount_inr) + SUM(g.amount_inr) AS total
           FROM statement_lines l JOIN statements s USING (statement_id)
           JOIN user_cards uc USING (user_card_id)
           LEFT JOIN statement_lines g ON g.related_line_id = l.line_id AND g.line_type = 'gst'
           WHERE uc.user_id = ? AND l.line_type = 'late_fee'""",
    ),
    Probe(
        "u0365",
        "How many reward points have I earned this year?",
        """SELECT SUM(s.reward_points) AS points
           FROM statements s JOIN user_cards uc USING (user_card_id)
           WHERE uc.user_id = ? AND s.statement_date >= DATE '2026-01-01'""",
    ),
    Probe(
        "u0001",
        "Did I pay a late fee on any statement? If so, how much and on which card?",
        """SELECT c.name AS card, c.card_id AS card__alt1, l.amount_inr AS fee,
             l.amount_inr + g.amount_inr AS fee__alt1
           FROM statement_lines l JOIN statements s USING (statement_id)
           JOIN user_cards uc USING (user_card_id) JOIN cards c USING (card_id)
           LEFT JOIN statement_lines g ON g.related_line_id = l.line_id AND g.line_type = 'gst'
           WHERE uc.user_id = ? AND l.line_type = 'late_fee'""",
    ),
    Probe(
        "u0001",
        "What was my single biggest purchase, and where did I make it?",
        """SELECT m.name AS merchant, t.amount_inr AS amount
           FROM transactions t JOIN merchants m USING (merchant_id)
           JOIN user_cards uc USING (user_card_id)
           WHERE uc.user_id = ? ORDER BY t.amount_inr DESC LIMIT 1""",
    ),
    Probe(
        "u0244",
        "How many times did I order from Swiggy, Instamart included, in December 2025, "
        "and what did it cost me in total?",
        """SELECT COUNT(*) FILTER (WHERE t.amount_inr > 0) AS orders, SUM(t.amount_inr) AS spend
           FROM transactions t JOIN merchants m USING (merchant_id)
           JOIN user_cards uc USING (user_card_id)
           WHERE uc.user_id = ? AND split_part(m.name, ' - ', 1) = 'Swiggy'
             AND t.txn_at >= '2025-12-01' AND t.txn_at < '2026-01-01'""",
    ),
    Probe(
        "u0244",
        "How much did I pay towards my card bills by autopay in the first quarter of 2026?",
        """SELECT SUM(p.amount_inr) AS paid
           FROM payments p JOIN user_cards uc USING (user_card_id)
           WHERE uc.user_id = ? AND p.method = 'autopay'
             AND p.paid_on BETWEEN DATE '2026-01-01' AND DATE '2026-03-31'""",
    ),
)


def gold_values(con: duckdb.DuckDBPyConnection, probe: Probe) -> list[tuple[Any, ...]]:
    cursor = con.execute(probe.gold_sql, [probe.user_id])
    columns = [d[0] for d in cursor.description or []]
    row = cursor.fetchone()
    assert row is not None, probe.question
    groups: dict[str, list[Any]] = {}
    for column, value in zip(columns, row, strict=True):
        groups.setdefault(column.split("__alt")[0], []).append(value)
    return [tuple(v) for v in groups.values()]


def _matches(gold: Any, cell: Any) -> bool:
    if isinstance(gold, str):
        return isinstance(cell, str) and gold.lower() in cell.lower()
    if isinstance(cell, bool) or not isinstance(cell, int | float):
        return False
    g = float(gold)
    return abs(float(cell) - g) <= (abs(g) * TOLERANCE if g else 1e-9)


def is_correct(result: SQLResult, gold: list[tuple[Any, ...]]) -> bool:
    cells = [value for row in result.rows for value in row.values()]
    return result.ok and all(any(_matches(g, c) for g in alts for c in cells) for alts in gold)


def _fmt(alts: tuple[Any, ...]) -> str:
    return " | ".join(f"{float(a):,.2f}" if not isinstance(a, str) else a for a in alts)


def test_sql_probe_questions() -> None:
    settings = get_settings()
    client = LLMClient(settings.llm, run_id=f"sql-probe-{time.strftime('%Y%m%d-%H%M%S')}")
    warehouse = Warehouse(resolve_path(settings.sql.warehouse_path))
    gold_con = warehouse.con  # DuckDB allows one configuration per file per process
    retrievers: dict[str, SQLRetriever] = {}
    rows: list[tuple[str, ...]] = []
    correct = valid = retried = 0
    for probe in PROBES:
        retriever = retrievers.get(probe.user_id) or SQLRetriever(
            client, probe.user_id, settings=settings.sql, warehouse=warehouse
        )
        retrievers[probe.user_id] = retriever
        gold = gold_values(gold_con, probe)
        result = retriever.ask(probe.question)
        ok = is_correct(result, gold)
        correct += ok
        valid += result.ok
        retried += result.retried
        shown = "; ".join(
            ", ".join(f"{k}={v}" for k, v in row.items()) for row in result.rows[:3]
        ) or (result.error or "")
        rows.append(
            (
                probe.user_id,
                probe.question,
                " / ".join(_fmt(a) for a in gold),
                shown[:160],
                "yes" if ok else "NO",
                "yes" if result.retried else "no",
                result.sql,
            )
        )
    print("\n| user | question | gold | generated | correct | retried |")
    print("|---|---|---|---|---|---|")
    for row in rows:
        print("| " + " | ".join(row[:6]) + " |")
    print("\nSQL:")
    for row in rows:
        print(f"- {row[1]}\n  {row[6]}")
    n = len(PROBES)
    print(f"\nexecution accuracy {correct}/{n}, valid {valid}/{n}, retried {retried}/{n}")
    print(f"ledger: {client.ledger.path}")
    assert correct >= n - 2
