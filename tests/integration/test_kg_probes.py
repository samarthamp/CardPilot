"""Probe queries against the live Neo4j graph (needs `make services` and `make kg`).

Each probe's expected answer is computed independently of Neo4j: from ``cards.yaml`` (product
facts), from the regulation structure, or from the extracted links in ``data/kg/links.jsonl``.
So the probes check that the graph answers relational (T2), temporal (T4) and compositional (T5)
questions exactly as the sources say, and they follow a regenerated catalog automatically.

Run ``uv run pytest -m integration -s tests/integration/test_kg_probes.py`` to see the answers.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import date
from typing import Any

import pytest
from neo4j import Driver

from cardpilot.catalog.build import load_catalog
from cardpilot.kg.build import kg_dir, regulation_inputs
from cardpilot.kg.product import build_product_graph, load_merchants, rule_matches_brand
from cardpilot.kg.schema import (
    AMENDMENT_2026,
    CARD_REGULATIONS,
    DIRECTIONS_2025,
    MASTER_DIRECTION_2022,
)
from cardpilot.stores.neo4j import driver_session, graph_counts, run_read

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def driver() -> Iterator[Driver]:
    with driver_session() as d:
        yield d


@pytest.fixture(scope="module")
def links() -> list[dict[str, Any]]:
    path = kg_dir() / "links.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def q(driver: Driver, cypher: str, **params: Any) -> list[dict[str, Any]]:
    return run_read(driver, cypher, params, timeout_s=10)


# --- T2: relational over the product subgraph -------------------------------------------------


@pytest.mark.parametrize("max_markup", [0.0, 2.0, 3.5])
def test_cards_with_low_forex_markup_and_domestic_lounge_access(
    driver: Driver, max_markup: float
) -> None:
    """ "Which cards with (zero) forex markup also give domestic lounge access?" """
    rows = q(
        driver,
        "MATCH (c:Card)-[:HAS_FEE]->(f:Fee {kind: 'forex_markup'}) WHERE f.pct <= $max "
        "MATCH (c)-[:OFFERS]->(b:Benefit {kind: 'domestic_lounge_access'}) WHERE b.visits > 0 "
        "RETURN DISTINCT c.card_id AS card ORDER BY card",
        max=max_markup,
    )
    expected = sorted(
        card["card_id"]
        for card in load_catalog()
        if any(
            f["field"] == "forex_markup_pct" and float(f["value"]) <= max_markup
            for f in card["facts"]
        )
        and any(
            f["field"] == "domestic_lounge_access" and (f["value"].get("visits") or 0) > 0
            for f in card["facts"]
        )
    )
    print(f"forex markup <= {max_markup}% with domestic lounges: {expected}")
    assert [r["card"] for r in rows] == expected


def test_cards_rewarding_a_merchant_brand(driver: Driver) -> None:
    """ "Which cards have a reward rule naming Swiggy, and at what rate?" (merchant -> rule)."""
    rows = q(
        driver,
        "MATCH (m:Merchant {brand: 'Swiggy'})<-[:FOR_MERCHANT]-(r:RewardRule)"
        "<-[:HAS_REWARD_RULE]-(c:Card) "
        "RETURN DISTINCT c.card_id AS card, r.rate AS rate, r.earn_type AS earn ORDER BY card",
    )
    expected = sorted(
        {
            card["card_id"]
            for card in load_catalog()
            for f in card["facts"]
            if f["field"] == "reward_rule"
            and any(rule_matches_brand(str(n), "Swiggy") for n in f["value"].get("merchants") or [])
        }
    )
    print("Swiggy reward rules:", rows)
    assert sorted({r["card"] for r in rows}) == expected
    assert expected  # the draft catalog has Swiggy rules (hdfc-swiggy, axis-ace, ...)


def test_product_subgraph_matches_the_catalog(driver: Driver) -> None:
    product = build_product_graph(load_catalog(), load_merchants())
    nodes, rels = graph_counts(driver)
    assert nodes["Card"] == len(product.cards)
    assert nodes["Fee"] == len(product.fees)
    assert nodes["Benefit"] == len(product.benefits)
    assert nodes["RewardRule"] == len(product.reward_rules)
    assert nodes["Term"] == len(product.terms)
    assert nodes["Category"] == 21
    assert rels["EXCLUDES"] == len(product.exclusions)
    assert rels["ON_NETWORK"] == len(product.on_network)
    # Every fact-derived node keeps its provenance.
    missing = q(
        driver,
        "MATCH (n) WHERE (n:Fee OR n:Benefit OR n:RewardRule OR n:Term) "
        "AND (n.fact_id IS NULL OR n.source_id IS NULL OR n.quote IS NULL OR n.verified IS NULL) "
        "RETURN count(n) AS n",
    )
    assert missing[0]["n"] == 0


# --- T4: temporal over the regulation subgraph ------------------------------------------------

LATE_FEE_CLAUSE_ON = (
    "MATCH (:Fee {kind: 'late_payment_fee'})-[:GOVERNED_BY {role: 'primary'}]->(c:Clause) "
    "WHERE c.source_id IN $regs AND c.effective_from <= date($on) "
    "AND (c.effective_to IS NULL OR c.effective_to >= date($on)) "
    "RETURN DISTINCT c.key AS key ORDER BY key"
)


@pytest.mark.parametrize(
    ("on", "expected"),
    [
        ("2026-06-01", [f"{DIRECTIONS_2025}#23(5)"]),
        ("2027-06-01", [f"{DIRECTIONS_2025}#23(5)@2027-04-01"]),
        ("2024-01-01", [f"{MASTER_DIRECTION_2022}#9(b)@2022-07-01"]),
    ],
)
def test_which_clause_governs_late_fees_on_a_date(
    driver: Driver, on: str, expected: list[str]
) -> None:
    """ "Which rule governs the late fee on my card on <date>?" (Fee -> clause version)."""
    rows = q(driver, LATE_FEE_CLAUSE_ON, regs=list(CARD_REGULATIONS), on=on)
    print(f"late fee on {on}: {rows}")
    assert [r["key"] for r in rows] == expected


def test_what_changes_from_april_2027(driver: Driver) -> None:
    """ "What changes in late-payment rules from 1 April 2027?" """
    rows = q(
        driver,
        "MATCH (r:Regulation {id: $amendment})-[:INTRODUCES]->(new:Clause)"
        "<-[a:AMENDED_BY]-(old:Clause) "
        "RETURN old.key AS old, old.effective_to AS old_to, new.key AS new, "
        "a.effective_from AS starts, a.note AS note",
        amendment=AMENDMENT_2026,
    )
    print(rows)
    (row,) = rows
    assert row["old"] == f"{DIRECTIONS_2025}#23(5)"
    assert row["new"] == f"{DIRECTIONS_2025}#23(5)@2027-04-01"
    assert row["starts"].to_native() == date(2027, 4, 1)
    assert row["old_to"].to_native() == date(2027, 3, 31)
    assert "2026" in row["note"]


def test_closure_rule_before_and_after_the_2024_amendment(driver: Driver) -> None:
    """The 2022 Master Direction's ¶8(a) penalty: "per day" until 6 March 2024, then "per
    calendar day" (an earlier clause version from the 2024 amendment)."""
    text_on = (
        "MATCH (c:Clause {source_id: $md, para: '8(a)'}) WHERE c.effective_from <= date($on) "
        "AND (c.effective_to IS NULL OR c.effective_to >= date($on)) RETURN c.key AS key, "
        "c.text AS text"
    )
    (before,) = q(driver, text_on, md=MASTER_DIRECTION_2022, on="2023-01-01")
    (after,) = q(driver, text_on, md=MASTER_DIRECTION_2022, on="2024-06-01")
    assert before["key"].endswith("@2022-07-01")
    assert "per day" in before["text"]
    assert "calendar day" not in before["text"]
    assert "per calendar day" in after["text"]
    assert q(driver, text_on, md=MASTER_DIRECTION_2022, on="2026-01-01") == []  # superseded


def test_what_changed_in_closure_rules_2022_to_2025(
    driver: Driver, links: list[dict[str, Any]]
) -> None:
    """ "What changed in the closure rules between the 2022 and 2025 directions?" """
    rows = q(
        driver,
        "MATCH (o:Clause {source_id: $md})-[:ABOUT]->(:Topic {name: 'closure'}) "
        "WHERE o.version_of IS NULL "
        "MATCH (o)-[s:SUCCEEDED_BY]->(n:Clause) "
        "RETURN o.key AS old, n.key AS new, s.change AS change, s.note AS note ORDER BY old, new",
        md=MASTER_DIRECTION_2022,
    )
    closure = {lk["src"] for lk in links if lk["rel"] == "ABOUT" and lk["dst"] == "closure"}
    expected = sorted(
        (lk["src"], lk["dst"], lk["props"]["change"])
        for lk in links
        if lk["rel"] == "SUCCEEDED_BY" and lk["src"] in closure
    )
    for row in rows:
        print(f"{row['old']} -> {row['new']} [{row['change']}] {row['note']}")
    assert sorted((r["old"], r["new"], r["change"]) for r in rows) == expected
    assert f"{MASTER_DIRECTION_2022}#8(a)" in {r["old"] for r in rows}


# --- integrity: citations and the audit contract ----------------------------------------------


def test_clauses_cite_existing_chunks_and_audit_clause_ids_resolve(driver: Driver) -> None:
    inputs = regulation_inputs()
    chunk_ids = {c.chunk_id for chunks in inputs.chunks.values() for c in chunks}
    rows = q(driver, "MATCH (c:Clause) RETURN c.key AS key, c.chunk_ids AS chunks")
    assert rows
    assert all(set(r["chunks"]) <= chunk_ids and r["chunks"] for r in rows)
    keys = {r["key"] for r in rows}
    # The statement-audit engine cites these clause ids in audit_findings.clause_id.
    assert {f"{DIRECTIONS_2025}#23(5)", f"{DIRECTIONS_2025}#23(6)"} <= keys
    # The 2025 Directions parse covers all 97 paragraphs.
    paras = {r["key"].split("#")[1] for r in rows if r["key"].startswith(DIRECTIONS_2025 + "#")}
    assert {str(n) for n in range(1, 98)} <= paras


def test_card_fee_to_current_regulation_path(driver: Driver) -> None:
    """T5 building block: a card's late-fee slabs and the clause in force today, with its
    chunk ids for citation."""
    rows = q(
        driver,
        "MATCH (c:Card {card_id: 'hdfc-millennia'})-[:HAS_FEE]->(f:Fee {kind: 'late_payment_fee'})"
        "-[:GOVERNED_BY {role: 'primary'}]->(k:Clause {source_id: $reg}) "
        "WHERE k.effective_from <= date('2026-11-22') "
        "AND (k.effective_to IS NULL OR k.effective_to >= date('2026-11-22')) "
        "RETURN f.slabs AS slabs, f.quote AS quote, k.key AS clause, k.chunk_ids AS chunks",
        reg=DIRECTIONS_2025,
    )
    assert rows
    assert {r["clause"] for r in rows} == {f"{DIRECTIONS_2025}#23(5)"}
    assert all(json.loads(r["slabs"]) for r in rows)
    assert all(r["chunks"] for r in rows)
