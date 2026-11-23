"""Graph retrieval against the live Neo4j graph (needs `make services` and `make kg`).

**Integration** (``-m integration``, no LLM): every Cypher template is run through
:meth:`GraphRetriever.run_template` and its rows are compared with an answer computed without
Neo4j: from ``data/catalog/cards.yaml`` (product facts, read with plain Python), the warehouse
merchants, and the regulation structure plus ``data/kg/links.jsonl`` (clause versions, dates,
topics, correspondences and charge links). Parameters are picked from the data at test time,
never hard-coded catalog values, so the checks follow a regenerated catalog.

**Live probe** (``-m live``, spends quota): ten cardholder questions (six T2, four T4), each
answered in ``templates`` and in ``text2cypher`` mode (about 20-26 Opus calls the first time,
cached afterwards)::

    uv run pytest -m live -s tests/integration/test_graph_probes.py
"""

from __future__ import annotations

import json
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

import pytest

from cardpilot.catalog.build import load_catalog
from cardpilot.catalog.schema import CATEGORIES
from cardpilot.config import get_settings
from cardpilot.ingest.manifest import load_manifest
from cardpilot.kg.build import apply_amendments_2024, kg_dir, new_since_2022, regulation_inputs
from cardpilot.kg.extract import Link
from cardpilot.kg.product import load_merchants, merchant_brand, rule_matches_brand
from cardpilot.kg.regulation import ClauseRecord, RegulationGraph
from cardpilot.kg.schema import (
    BENEFIT_FIELDS,
    CARD_REGULATIONS,
    DIRECTIONS_2025,
    FEE_FIELD_KIND,
    MASTER_DIRECTION_2022,
    MD_2022_AMENDMENT_2024,
    TERM_FIELD_KIND,
)
from cardpilot.retrieval.graph import (
    GraphMode,
    GraphResult,
    GraphRetriever,
    Neo4jExecutor,
    rows_and_evidence,
)
from cardpilot.stores.neo4j import driver_session

AS_OF = date(2026, 11, 21)
DATES = (date(2023, 1, 1), date(2024, 6, 1), AS_OF, date(2027, 6, 1))


# --- fixtures -----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def retriever() -> Iterator[GraphRetriever]:
    settings = get_settings()
    with driver_session(settings.kg) as driver:
        yield GraphRetriever(
            None, settings=settings.graph, executor=Neo4jExecutor(driver, settings.kg)
        )


@pytest.fixture(scope="module")
def catalog() -> list[dict[str, Any]]:
    return load_catalog()


@pytest.fixture(scope="module")
def merchants() -> list[dict[str, Any]]:
    return load_merchants()


@dataclass
class Regulations:
    graph: RegulationGraph
    links: list[Link]

    def clause(self, key: str) -> ClauseRecord:
        return self.graph.clauses[key]

    def versions(self, base: str) -> list[str]:
        return [base, *(c.key for c in self.graph.clauses.values() if c.version_of == base)]

    def in_force(self, key: str, on: date) -> bool:
        c = self.graph.clauses[key]
        return (
            c.source_id in CARD_REGULATIONS
            and c.effective_from is not None
            and c.effective_from <= on
            and (c.effective_to is None or c.effective_to >= on)
        )

    def about(self, topic: str) -> set[str]:
        """Clause keys about a topic, versions included (they inherit their base's topics)."""
        bases = {lk.src for lk in self.links if lk.rel == "ABOUT" and lk.dst == topic}
        return {v for b in bases if b in self.graph.clauses for v in self.versions(b)}

    def governing(self, kind: str, role: str = "primary") -> set[str]:
        bases = {
            lk.dst
            for lk in self.links
            if lk.rel == "GOVERNED_BY" and lk.src == kind and lk.props.get("role") == role
        }
        return {v for b in bases if b and b in self.graph.clauses for v in self.versions(b)}


@pytest.fixture(scope="module")
def regs() -> Regulations:
    inputs = regulation_inputs()
    path = kg_dir() / "links.jsonl"
    links = [Link(**json.loads(line)) for line in path.read_text("utf-8").splitlines() if line]
    apply_amendments_2024(inputs.graph, links)
    return Regulations(inputs.graph, links)


def run(retriever: GraphRetriever, template_id: str, **params: Any) -> list[dict[str, Any]]:
    _, raw = retriever.run_template(template_id, params, as_of=AS_OF)
    assert not raw.truncated, f"{template_id} hit the row cap"
    rows, _ = rows_and_evidence(raw.keys, raw.records, retriever.vocab, 10**6)
    return rows


# --- catalog reference (plain Python over cards.yaml) -------------------------------------------


def facts(card: Mapping[str, Any], field: str) -> list[Any]:
    return [f["value"] for f in card["facts"] if f["field"] == field]


def num(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(str(value).replace(",", ""))
    except ValueError:
        return None


FEE_FIELDS = {"forex_markup": "forex_markup_pct", "annual_fee": "annual_fee_inr"}


def fee_values(card: Mapping[str, Any], kind: str) -> list[float]:
    values = (num(v) for v in facts(card, FEE_FIELDS[kind]))
    return [v for v in values if v is not None]


def offered(value: Any) -> bool:
    visits = value.get("visits") if isinstance(value, dict) else None
    return visits is None or num(visits) is None or float(visits) > 0


def point_value(card: Mapping[str, Any]) -> float | None:
    values = [num(v) for v in facts(card, "reward_point_value_inr")]
    return next((v for v in values if v is not None), None)


def effective_pct(rule: Mapping[str, Any], pv: float | None) -> float | None:
    rate, per = num(rule.get("rate")), num(rule.get("per_inr"))
    if rate is None:
        return None
    if rule.get("earn_type") == "cashback" and per is None:
        return rate
    if per and pv is not None:
        return round(100.0 * rate * pv / per, 4)
    return None


def excluded(card: Mapping[str, Any]) -> set[str]:
    out = set()
    for value in facts(card, "reward_exclusion"):
        category = value if isinstance(value, str) else (value or {}).get("category")
        if category in CATEGORIES:
            out.add(category)
    return out


def rules(card: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [v for v in facts(card, "reward_rule") if (v or {}).get("category") in CATEGORIES]


Pick = tuple[str, str, float | None]  # card_id, scope, rate
# card_id, scope, rate, merchants the row covers, category_wide_pct
CategoryRow = tuple[str, str, float | None, tuple[str, ...], float | None]


def named_merchants(rule: Mapping[str, Any]) -> list[str]:
    return [str(n) for n in rule.get("merchants") or [] if n]


def brand_categories(merchants: list[dict[str, Any]]) -> dict[str, set[str]]:
    """Merchant brand (name before " - ") -> the categories its outlets sit in."""
    out: dict[str, set[str]] = defaultdict(set)
    for m in merchants:
        out[merchant_brand(str(m["name"]))].add(str(m["category"]))
    return out


def scoped_brands(
    rule: Mapping[str, Any], category: str, brands: Mapping[str, set[str]]
) -> list[str]:
    """Brands a named-merchant rule matches that have an outlet in ``category``."""
    named = named_merchants(rule)
    return sorted(
        b
        for b, cats in brands.items()
        if category in cats and any(rule_matches_brand(n, b) for n in named)
    )


def category_rows(
    catalog: list[dict[str, Any]],
    brands: Mapping[str, set[str]],
    category: str,
    card_id: str | None,
) -> Counter[CategoryRow]:
    """What a card earns in a category, from cards.yaml and the warehouse merchants alone.

    Category-wide rules; named-merchant rules filed under the category or matching a brand with
    an outlet in it (even where the card excludes the category); the all_other base rate when
    there is no category-wide rule and no exclusion; an 'excluded' marker. With every card, a
    card that excludes the category is listed only when it has named-merchant rules there.
    """
    rows: Counter[CategoryRow] = Counter()
    for card in catalog:
        cid = card["card_id"]
        if card_id is not None and cid != card_id:
            continue
        is_excluded = category in excluded(card)
        pv = point_value(card)
        wide = [r for r in rules(card) if r["category"] == category and not named_merchants(r)]
        scoped: list[tuple[dict[str, Any], tuple[str, ...]]] = []
        for r in rules(card):
            if not named_merchants(r):
                continue
            if r["category"] == category:
                scoped.append((r, tuple(named_merchants(r))))
            elif in_cat := scoped_brands(r, category, brands):
                scoped.append((r, tuple(in_cat)))
        if is_excluded and card_id is None and not scoped:
            continue
        base = []
        if not is_excluded and category != "all_other" and not wide:
            base = [
                r for r in rules(card) if r["category"] == "all_other" and not named_merchants(r)
            ]
        pcts = [p for r in [*wide, *base] if (p := effective_pct(r, pv)) is not None]
        best_wide = max(pcts) if pcts else None
        for r in wide:
            rows[(cid, "category", num(r["rate"]), (), best_wide)] += 1
        for r, names in scoped:
            rows[(cid, "merchants", num(r["rate"]), names, best_wide)] += 1
        for r in base:
            rows[(cid, "base_rate", num(r["rate"]), (), best_wide)] += 1
        if is_excluded:
            rows[(cid, "excluded", None, (), best_wide)] += 1
    return rows


def category_rows_of(rows: list[dict[str, Any]]) -> Counter[CategoryRow]:
    return Counter(
        (
            r["card_id"],
            r["scope"],
            num(r["rate"]),
            tuple(r["merchants"] or ()),
            num(r["category_wide_pct"]),
        )
        for r in rows
    )


def merchant_reference(
    catalog: list[dict[str, Any]],
    merchants: list[dict[str, Any]],
    brand: str,
    card_id: str | None,
    ranking: list[tuple[float, str]] | None = None,
) -> Counter[Pick]:
    cats = {m["category"] for m in merchants if merchant_brand(str(m["name"])) == brand}
    picks: Counter[Pick] = Counter()
    for card in catalog:
        cid = card["card_id"]
        if card_id is not None and cid != card_id:
            continue
        excl = excluded(card)
        hits: list[tuple[str, dict[str, Any]]] = []
        for r in rules(card):
            named = [str(n) for n in r.get("merchants") or []]
            if any(rule_matches_brand(n, brand) for n in named):
                hits.append(("merchants", r))
            elif (
                not named
                and r["category"] != "all_other"
                and r["category"] in cats
                and r["category"] not in excl
            ):
                hits.append(("category", r))
        brand_excluded = bool(cats & excl)
        if not hits and not brand_excluded:
            hits = [
                ("base_rate", r)
                for r in rules(card)
                if r["category"] == "all_other" and not r.get("merchants")
            ]
        for scope, r in hits:
            picks[(cid, scope, num(r["rate"]))] += 1
            if ranking is not None:
                ranking.append((effective_pct(r, point_value(card)) or -1.0, cid))
        if not hits and brand_excluded and card_id is not None:
            picks[(cid, "excluded", None)] += 1
    return picks


def picks_of(rows: list[dict[str, Any]]) -> Counter[Pick]:
    return Counter((r["card_id"], r["scope"], num(r["rate"])) for r in rows)


def assert_ranked(rows: list[dict[str, Any]]) -> None:
    ranks = [r["effective_pct"] if r["effective_pct"] is not None else -1.0 for r in rows]
    assert ranks == sorted(ranks, reverse=True)


# --- T2 templates -------------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["forex_markup", "annual_fee"])
def test_cards_by_fee_max(
    retriever: GraphRetriever, catalog: list[dict[str, Any]], kind: str
) -> None:
    values = sorted({v for card in catalog for v in fee_values(card, kind)})
    assert values
    for threshold in (values[0], statistics.median(values), values[-1]):
        rows = run(retriever, "cards_by_fee_max", fee_kind=kind, max_value=threshold)
        expected = sorted(
            (card["card_id"], v)
            for card in catalog
            for v in fee_values(card, kind)
            if v <= threshold
        )
        assert sorted((r["card_id"], float(r["fee_value"])) for r in rows) == expected
        assert [float(r["fee_value"]) for r in rows] == sorted(float(r["fee_value"]) for r in rows)


@pytest.mark.integration
@pytest.mark.parametrize("benefit", ["domestic_lounge_access", "international_lounge_access"])
def test_cards_by_fee_max_with_benefit(
    retriever: GraphRetriever, catalog: list[dict[str, Any]], benefit: str
) -> None:
    values = sorted({v for card in catalog for v in fee_values(card, "forex_markup")})
    for threshold in (values[0], values[-1]):
        rows = run(
            retriever,
            "cards_by_fee_max_with_benefit",
            fee_kind="forex_markup",
            max_value=threshold,
            benefit_kind=benefit,
        )
        expected = sorted(
            card["card_id"]
            for card in catalog
            if any(v <= threshold for v in fee_values(card, "forex_markup"))
            and any(offered(v) for v in facts(card, benefit))
        )
        assert sorted(r["card_id"] for r in rows) == expected
        for r in rows:
            card = next(c for c in catalog if c["card_id"] == r["card_id"])
            assert len(r["benefits"]) == sum(offered(v) for v in facts(card, benefit))


@pytest.mark.integration
@pytest.mark.parametrize("benefit", sorted(BENEFIT_FIELDS))
def test_cards_with_benefit(
    retriever: GraphRetriever, catalog: list[dict[str, Any]], benefit: str
) -> None:
    if benefit not in retriever.vocab.benefit_kinds:
        pytest.skip(f"no {benefit} facts in the catalog")
    rows = run(retriever, "cards_with_benefit", benefit_kind=benefit)
    expected = Counter(
        card["card_id"] for card in catalog for v in facts(card, benefit) if offered(v)
    )
    assert Counter(r["card_id"] for r in rows) == expected


@pytest.mark.integration
def test_card_fee_and_compare(retriever: GraphRetriever, catalog: list[dict[str, Any]]) -> None:
    for card in catalog:
        rows = run(retriever, "card_fee", card=card["card_id"], fee_kind="annual_fee")
        assert sorted(float(r["amount_inr"]) for r in rows) == sorted(
            fee_values(card, "annual_fee")
        )
        slabs = run(retriever, "card_fee", card=card["card_id"], fee_kind="late_payment_fee")
        assert sorted(json.dumps(json.loads(r["slabs"]), sort_keys=True) for r in slabs) == sorted(
            json.dumps(v, sort_keys=True) for v in facts(card, "late_payment_fee_slabs")
        )
    a, b = sorted(c["card_id"] for c in catalog)[:2]
    rows = run(retriever, "compare_cards_fee", card=a, card_b=b, fee_kind="joining_fee")
    expected = sorted(
        (c["card_id"], float(v))
        for c in catalog
        if c["card_id"] in (a, b)
        for v in facts(c, "joining_fee_inr")
    )
    assert sorted((r["card_id"], float(r["amount_inr"])) for r in rows) == expected


@pytest.mark.integration
def test_card_schedule_benefits_and_rules(
    retriever: GraphRetriever, catalog: list[dict[str, Any]], merchants: list[dict[str, Any]]
) -> None:
    kinds = {**FEE_FIELD_KIND, **TERM_FIELD_KIND}
    for card in catalog:
        cid = card["card_id"]
        expected = Counter(kinds[f["field"]] for f in card["facts"] if f["field"] in kinds)
        waivers, annual = facts(card, "annual_fee_waiver"), facts(card, "annual_fee_inr")
        if len(waivers) == 1 and annual:  # a single waiver is folded into the annual fee node
            expected["annual_fee"] -= 1
        rows = run(retriever, "card_fee_schedule", card=cid)
        assert Counter(r["fee_kind"] for r in rows) == +expected, cid
        benefits = run(retriever, "card_benefits", card=cid)
        assert Counter(r["benefit_kind"] for r in benefits) == Counter(
            f["field"] for f in card["facts"] if f["field"] in BENEFIT_FIELDS
        ), cid
        reward_rows = run(retriever, "card_reward_rules", card=cid)
        got = Counter(
            (r["category"], num(r["rate"]), r["cap_group"]) for r in reward_rows if r["fact_id"]
        )
        want = Counter((r["category"], num(r["rate"]), r.get("cap_group")) for r in rules(card))
        assert got == want, cid
        assert {x for r in reward_rows for x in r["excluded_categories"]} == excluded(card), cid
        # Named-merchant rules list the spend categories their merchants sit in.
        brands = brand_categories(merchants)
        got_cats = Counter(
            (r["category"], num(r["rate"]), json.dumps(r["merchant_categories"], sort_keys=True))
            for r in reward_rows
            if r["fact_id"]
        )
        want_cats = Counter(
            (
                r["category"],
                num(r["rate"]),
                json.dumps(
                    [
                        {"brands": names, "category": k}
                        for k in sorted({k for cs in brands.values() for k in cs})
                        if (names := scoped_brands(r, k, brands))
                    ],
                    sort_keys=True,
                ),
            )
            for r in rules(card)
        )
        assert got_cats == want_cats, cid


@pytest.mark.integration
@pytest.mark.parametrize("category", CATEGORIES)
def test_category_rules(
    retriever: GraphRetriever,
    catalog: list[dict[str, Any]],
    merchants: list[dict[str, Any]],
    category: str,
) -> None:
    brands = brand_categories(merchants)
    rows = run(retriever, "best_cards_for_category", category=category)
    assert category_rows_of(rows) == category_rows(catalog, brands, category, None)
    assert_ranked(rows)
    for card in catalog:
        rows = run(retriever, "card_reward_for_category", card=card["card_id"], category=category)
        assert category_rows_of(rows) == category_rows(catalog, brands, category, card["card_id"])


@pytest.mark.integration
def test_partner_merchant_rule_counts_for_a_category_question(
    retriever: GraphRetriever, catalog: list[dict[str, Any]], merchants: list[dict[str, Any]]
) -> None:
    """The live A5 failure (u0439): "which of my cards earns the most on my August food delivery?"

    u0439 holds axis-atlas and hdfc-millennia. Millennia's 5% partner_merchant rule names Swiggy
    and Zomato, both food_delivery brands in the warehouse, so it must show up for food_delivery
    (scope merchants, merchants [Swiggy, Zomato]) next to its base rate, and beat Atlas there.
    """
    brands = brand_categories(merchants)
    by_id = {c["card_id"]: c for c in catalog}
    expected_best: dict[str, float] = {}
    for cid in ("hdfc-millennia", "axis-atlas"):
        rows = run(retriever, "card_reward_for_category", card=cid, category="food_delivery")
        assert category_rows_of(rows) == category_rows(catalog, brands, "food_delivery", cid)
        pv = point_value(by_id[cid])
        expected_best[cid] = max(
            p
            for r in rules(by_id[cid])
            if (
                r["category"] == "food_delivery"
                or (not named_merchants(r) and r["category"] == "all_other")
                or scoped_brands(r, "food_delivery", brands)
            )
            and (p := effective_pct(r, pv)) is not None
        )
        assert max(num(r["effective_pct"]) or -1.0 for r in rows) == expected_best[cid]
    millennia = run(
        retriever, "card_reward_for_category", card="hdfc-millennia", category="food_delivery"
    )
    scoped = [r for r in millennia if r["scope"] == "merchants"]
    partner = [
        r
        for r in rules(by_id["hdfc-millennia"])
        if r["category"] == "partner_merchant" and scoped_brands(r, "food_delivery", brands)
    ]
    assert partner, "Millennia's partner rule no longer names a food_delivery brand"
    assert sorted((num(r["rate"]), tuple(r["merchants"])) for r in scoped) == sorted(
        (num(r["rate"]), tuple(scoped_brands(r, "food_delivery", brands))) for r in partner
    )
    assert {"Swiggy", "Zomato"} <= {m for r in scoped for m in r["merchants"]}
    assert all(r["rule_category"] == "partner_merchant" for r in scoped)
    base = [r for r in millennia if r["scope"] == "base_rate"]
    assert base
    assert all(r["category_wide_pct"] == base[0]["effective_pct"] for r in millennia)
    assert expected_best["hdfc-millennia"] > expected_best["axis-atlas"]

    # u0439's August 2026 food-delivery spend on Millennia is all at brands the rule covers.
    import duckdb

    path = get_settings().sql.warehouse_path
    con = duckdb.connect(str(path), read_only=True)
    try:
        spent = con.execute(
            "SELECT uc.card_id, m.name FROM transactions t "
            "JOIN user_cards uc USING (user_card_id) JOIN merchants m USING (merchant_id) "
            "WHERE uc.user_id = 'u0439' AND m.category = 'food_delivery' "
            "AND t.txn_at >= TIMESTAMP '2026-08-01' AND t.txn_at < TIMESTAMP '2026-09-01'"
        ).fetchall()
    finally:
        con.close()
    if not spent:
        pytest.skip("u0439 has no August 2026 food-delivery spend in this warehouse")
    covered = {m for r in scoped for m in r["merchants"]}
    assert {merchant_brand(str(n)) for cid, n in spent if cid == "hdfc-millennia"} <= covered

    # Ranking over all cards: the merchant-scoped row keeps its scope and the base rate next to it.
    ranked = run(retriever, "best_cards_for_category", category="food_delivery")
    top = next(r for r in ranked if r["card_id"] == "hdfc-millennia")
    assert top["scope"] == "merchants"
    assert any(r["card_id"] == "hdfc-millennia" and r["scope"] == "base_rate" for r in ranked)


@pytest.mark.integration
def test_merchant_rules(retriever: GraphRetriever, catalog: list[dict[str, Any]]) -> None:
    merchants = load_merchants()
    brands = sorted({merchant_brand(str(m["name"])) for m in merchants})
    named = [
        b
        for b in brands
        if any(
            rule_matches_brand(str(n), b)
            for c in catalog
            for r in rules(c)
            for n in r.get("merchants") or []
        )
    ]
    assert named
    for brand in [*named, *brands[:8]]:
        rows = run(retriever, "cards_rewarding_merchant", merchant=brand)
        assert picks_of(rows) == merchant_reference(catalog, merchants, brand, None), brand
        assert_ranked(rows)
    for card in catalog:
        for brand in named[:6]:
            rows = run(retriever, "card_reward_for_merchant", card=card["card_id"], merchant=brand)
            expected = merchant_reference(catalog, merchants, brand, card["card_id"])
            assert picks_of(rows) == expected, (card["card_id"], brand)


@pytest.mark.integration
def test_networks_issuers_exclusions(
    retriever: GraphRetriever, catalog: list[dict[str, Any]], merchants: list[dict[str, Any]]
) -> None:
    brands = brand_categories(merchants)
    by_network: dict[str, set[str]] = defaultdict(set)
    for card in catalog:
        for value in facts(card, "network"):
            for net in value if isinstance(value, list) else [value]:
                if net:
                    by_network[str(net).strip()].add(card["card_id"])
    assert set(by_network) == set(retriever.vocab.networks)
    for net, cards in by_network.items():
        assert {r["card_id"] for r in run(retriever, "cards_by_network", network=net)} == cards
    for issuer in {c["issuer"] for c in catalog}:
        rows = run(retriever, "cards_by_issuer", issuer=issuer)
        assert [r["card_id"] for r in rows] == sorted(
            c["card_id"] for c in catalog if c["issuer"] == issuer
        )
    for category in CATEGORIES:
        rows = run(retriever, "cards_excluding_category", category=category)
        expected = sorted(
            c["card_id"]
            for c in catalog
            for v in facts(c, "reward_exclusion")
            if (v if isinstance(v, str) else (v or {}).get("category")) == category
        )
        assert sorted(r["card_id"] for r in rows) == expected
        for r in rows:  # named-merchant rules that still earn in the excluded category
            card = next(c for c in catalog if c["card_id"] == r["card_id"])
            want = sorted(
                num(x["rate"])
                for x in rules(card)
                if named_merchants(x)
                and (x["category"] == category or scoped_brands(x, category, brands))
            )
            assert sorted(num(e["rate"]) for e in r["merchant_exceptions"]) == want, r["card_id"]


# --- T4 templates -------------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.parametrize("topic", ["late_fee", "closure", "billing_statement", "interest"])
def test_clauses_on_topic_in_force(
    retriever: GraphRetriever, regs: Regulations, topic: str
) -> None:
    for on in DATES:
        rows = run(retriever, "clauses_on_topic_in_force", topic=topic, date=on.isoformat())
        expected = sorted(k for k in regs.about(topic) if regs.in_force(k, on))
        assert sorted(r["clause_key"] for r in rows) == expected, on
        for r in rows:
            assert tuple(r["chunk_ids"]) == retriever.vocab.clauses[r["clause_key"]].chunk_ids
    rows = run(
        retriever,
        "clauses_on_topic_in_force",
        topic=topic,
        regulation=MASTER_DIRECTION_2022,
        date="2023-01-01",
    )
    assert {r["regulation"] for r in rows} <= {MASTER_DIRECTION_2022}


@pytest.mark.integration
def test_clauses_for_charge_in_force(retriever: GraphRetriever, regs: Regulations) -> None:
    kinds = retriever.vocab.governed_kinds
    assert "late_payment_fee" in kinds
    for kind in kinds:
        for on in DATES:
            for role in ("primary", "related"):
                rows = run(
                    retriever,
                    "clauses_for_charge_in_force",
                    fee_kind=kind,
                    date=on.isoformat(),
                    role=role,
                )
                expected = sorted(k for k in regs.governing(kind, role) if regs.in_force(k, on))
                assert sorted(r["clause_key"] for r in rows) == expected, (kind, on, role)


@pytest.mark.integration
@pytest.mark.parametrize("topic", ["closure", "late_fee", "eligibility_to_issue", "co_branding"])
def test_topic_changes_2022_to_2025(
    retriever: GraphRetriever, regs: Regulations, topic: str
) -> None:
    rows = run(retriever, "topic_changes_2022_to_2025", topic=topic)
    bases = {lk.src for lk in regs.links if lk.rel == "ABOUT" and lk.dst == topic}
    old = sorted(
        k
        for k in bases
        if k in regs.graph.clauses
        and regs.clause(k).source_id == MASTER_DIRECTION_2022
        and regs.clause(k).version_of is None
    )
    removed = {lk.src for lk in regs.links if lk.rel == "REMOVED"}
    expected: list[tuple[str | None, str | None, str]] = []
    for key in old:
        successors = [
            (lk.dst, lk.props["change"])
            for lk in regs.links
            if lk.rel == "SUCCEEDED_BY" and lk.src == key
        ]
        if successors:
            expected += [(key, dst, change) for dst, change in successors]
        else:
            expected.append((key, None, "removed" if key in removed else "no successor linked"))
    new = new_since_2022(regs.graph, regs.links)
    expected += [
        (None, k, "new")
        for k in bases
        if k in regs.graph.clauses and regs.clause(k).source_id == DIRECTIONS_2025 and new.get(k)
    ]
    got = sorted(((r["old_clause"], r["new_clause"], r["change"]) for r in rows), key=str)
    assert got == sorted(expected, key=str)


@pytest.mark.integration
def test_amendments_versions_and_correspondence(
    retriever: GraphRetriever, regs: Regulations
) -> None:
    versions = regs.graph.versions
    window = [v for v in versions if date(2024, 1, 1) <= v.effective_from <= date(2024, 12, 31)]
    rows = run(retriever, "amendments_taking_effect", date="2024-01-01", date_b="2024-12-31")
    assert sorted((r["old_clause"], r["new_clause"]) for r in rows) == sorted(
        (v.old_key, v.new_key) for v in window
    )
    assert all(v.source_id == MD_2022_AMENDMENT_2024 for v in window)
    late = run(retriever, "amendments_taking_effect", date="2027-04-01", topic="late_fee")
    about = regs.about("late_fee")
    expected = sorted(
        v.new_key
        for v in versions
        if v.effective_from >= date(2027, 4, 1) and (v.new_key in about or v.old_key in about)
    )
    assert expected
    assert sorted(r["new_clause"] for r in late) == expected
    assert run(retriever, "amendments_taking_effect") == run(
        retriever, "amendments_taking_effect", date=AS_OF.isoformat()
    )

    for v in versions:
        base = regs.clause(v.new_key).version_of or v.new_key
        base = regs.clause(v.old_key).version_of or base
        rows = run(retriever, "clause_versions", clause=base)
        assert sorted(r["clause_key"] for r in rows) == sorted(regs.versions(base))
        for on in DATES:
            in_force = run(retriever, "clause_in_force_on_date", clause=base, date=on.isoformat())
            assert sorted(r["clause_key"] for r in in_force) == sorted(
                k for k in regs.versions(base) if regs.in_force(k, on)
            ), (base, on)

    for key in sorted({lk.src for lk in regs.links if lk.rel == "SUCCEEDED_BY"})[:10]:
        rows = run(retriever, "clause_correspondence", clause=key)
        expected_pairs = sorted(
            (lk.src, lk.dst)
            for lk in regs.links
            if lk.rel == "SUCCEEDED_BY" and key in (lk.src, lk.dst)
        )
        assert sorted((r["old_clause"], r["new_clause"]) for r in rows) == expected_pairs


@pytest.mark.integration
def test_regulation_timeline(retriever: GraphRetriever) -> None:
    sources = {s.id: s for s in load_manifest() if s.id in CARD_REGULATIONS}
    rows = run(retriever, "regulation_timeline")
    assert {r["regulation"] for r in rows} == set(sources)
    for r in rows:
        source = sources[r["regulation"]]
        assert r["effective_from"] == (
            source.effective_from.isoformat() if source.effective_from else None
        )
        assert sorted(r["supersedes"]) == sorted(s for s in source.supersedes if s in sources)
        assert sorted(r["amends"]) == sorted(s for s in source.amends if s in sources)


# --- T5 templates -------------------------------------------------------------------------------


@pytest.mark.integration
def test_card_fee_with_governing_clause(
    retriever: GraphRetriever, catalog: list[dict[str, Any]], regs: Regulations
) -> None:
    for on in DATES:
        expected_clauses = sorted(
            k for k in regs.governing("late_payment_fee") if regs.in_force(k, on)
        )
        for card in catalog:
            rows = run(
                retriever,
                "card_fee_with_governing_clause",
                card=card["card_id"],
                fee_kind="late_payment_fee",
                date=on.isoformat(),
            )
            assert sorted({r["clause_key"] for r in rows if r["clause_key"]}) == expected_clauses
            assert {json.dumps(json.loads(r["slabs"]), sort_keys=True) for r in rows} == {
                json.dumps(v, sort_keys=True) for v in facts(card, "late_payment_fee_slabs")
            }
    # A kind with no governing links still returns the fee, with no clause.
    card = next(c for c in catalog if facts(c, "forex_markup_pct"))
    rows = run(
        retriever, "card_fee_with_governing_clause", card=card["card_id"], fee_kind="forex_markup"
    )
    assert rows
    assert all(r["clause_key"] is None for r in rows)


@pytest.mark.integration
def test_evidence_ids_cite_clause_chunks(retriever: GraphRetriever, regs: Regulations) -> None:
    _, raw = retriever.run_template("clauses_on_topic_in_force", {"topic": "late_fee"}, as_of=AS_OF)
    rows, evidence = rows_and_evidence(raw.keys, raw.records, retriever.vocab, 1500)
    keys = [r["clause_key"] for r in rows]
    assert [e for e in evidence if e.startswith("kg:Clause:")] == [f"kg:Clause:{k}" for k in keys]
    chunks = {f"chunk:{c}" for r in rows for c in r["chunk_ids"]}
    assert {e for e in evidence if e.startswith("chunk:")} == chunks


@pytest.mark.integration
def test_graph_clause_chunks_match_the_current_chunk_files(
    retriever: GraphRetriever, regs: Regulations
) -> None:
    """Citations are only right if the graph was built from the current chunks: chunk ids are
    ordinals, so re-chunking shifts them. A failure here means `make kg` is due."""
    stale = sorted(
        key
        for key, info in retriever.vocab.clauses.items()
        if key in regs.graph.clauses and list(info.chunk_ids) != regs.clause(key).chunk_ids
    )
    assert not stale, f"{len(stale)} clauses cite outdated chunk ids, e.g. {stale[:3]}; run make kg"


# --- LIVE probe: templates vs Text2Cypher -------------------------------------------------------


Judge = Callable[[GraphResult], bool]


def _cards_in(
    result: GraphResult, catalog: list[dict[str, Any]], rows: list[dict[str, Any]] | None = None
) -> set[str]:
    names = {c["name"].lower(): c["card_id"] for c in catalog}
    ids = {c["card_id"] for c in catalog}
    found: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, str):
            if value in ids:
                found.add(value)
            elif value.lower() in names:
                found.add(names[value.lower()])
        elif isinstance(value, dict):
            for v in value.values():
                walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)

    walk(result.rows if rows is None else rows)
    return found


def _clauses_in(result: GraphResult) -> set[str]:
    return {e.split(":", 2)[2] for e in result.evidence_ids if e.startswith("kg:Clause:")}


def _numbers(row: Mapping[str, Any]) -> set[float]:
    out: set[float] = set()
    for key, value in row.items():
        if any(word in key.lower() for word in ("fee", "amount", "value", "inr")):
            n = num(value)
            if n is not None:
                out.add(n)
    return out


@dataclass(frozen=True)
class LiveProbe:
    qtype: str
    question: str
    expected: str  # human-readable expectation for the report
    judge: Judge


def live_probes(catalog: list[dict[str, Any]], regs: Regulations) -> list[LiveProbe]:
    by_id = {c["card_id"]: c for c in catalog}

    def forex(card: Mapping[str, Any]) -> list[float]:
        return fee_values(card, "forex_markup")

    low_forex = {c["card_id"] for c in catalog if any(v <= 2 for v in forex(c))}
    lounge = {
        c["card_id"]
        for c in catalog
        if any(v <= 3.5 for v in forex(c))
        and any(offered(v) for v in facts(c, "domestic_lounge_access"))
    }
    merchants = load_merchants()
    ranking: list[tuple[float, str]] = []
    merchant_reference(catalog, merchants, "Swiggy", None, ranking)
    best_swiggy = max(ranking)[1]
    amazon_fee = [float(v) for v in facts(by_id["icici-amazon-pay"], "annual_fee_inr")]
    rupay = {
        c["card_id"]
        for c in catalog
        for v in facts(c, "network")
        if "RuPay" in (v if isinstance(v, list) else [v])
    }
    joining = {
        cid: {float(v) for v in facts(by_id[cid], "joining_fee_inr")}
        for cid in ("sbi-cashback", "hdfc-millennia")
    }
    april = {
        v.new_key
        for v in regs.graph.versions
        if v.effective_from >= date(2027, 4, 1)
        and (v.new_key in regs.about("late_fee") or v.old_key in regs.about("late_fee"))
    }
    late_primary = regs.governing("late_payment_fee")
    late_now = {k for k in late_primary if regs.in_force(k, AS_OF)}
    closure = regs.about("closure")
    before_2024 = {
        v.old_key
        for v in regs.graph.versions
        if v.source_id == MD_2022_AMENDMENT_2024 and v.new_key in closure
    }
    closure_old = {
        k
        for k in closure
        if regs.clause(k).source_id == MASTER_DIRECTION_2022 and regs.clause(k).version_of is None
    }
    closure_pairs = {
        (lk.src, lk.dst) for lk in regs.links if lk.rel == "SUCCEEDED_BY" and lk.src in closure_old
    }

    def fee_ok(cid: str, amounts: set[float]) -> Judge:
        def judge(r: GraphResult) -> bool:
            rows = [row for row in r.rows if cid in _cards_in(r, catalog, [row])] or (
                r.rows if len(r.rows) == 1 else []
            )
            return any(_numbers(row) & amounts for row in rows)

        return judge

    return [
        LiveProbe(
            "T2",
            "Which cards charge a markup of 2% or less on foreign currency spends?",
            f"cards {sorted(low_forex)}",
            lambda r: _cards_in(r, catalog) == low_forex,
        ),
        LiveProbe(
            "T2",
            "I want a card with a forex markup of at most 3.5% that also gets me into domestic "
            "airport lounges. Which cards qualify?",
            f"cards {sorted(lounge)}",
            lambda r: _cards_in(r, catalog) == lounge,
        ),
        LiveProbe(
            "T2",
            "Which credit card earns me the most when I order food on Swiggy?",
            f"top card {best_swiggy}",
            lambda r: bool(r.rows) and best_swiggy in _cards_in(r, catalog, r.rows[:1]),
        ),
        LiveProbe(
            "T2",
            "Is there an annual fee on the Amazon Pay ICICI card?",
            f"annual fee {amazon_fee}",
            fee_ok("icici-amazon-pay", set(amazon_fee)),
        ),
        LiveProbe(
            "T2",
            "Which of these cards can I get on the RuPay network?",
            f"cards {sorted(rupay)}",
            lambda r: _cards_in(r, catalog) == rupay,
        ),
        LiveProbe(
            "T2",
            "Which has the lower joining fee, the SBI Cashback card or the HDFC Millennia?",
            f"joining fees {joining}",
            lambda r: all(fee_ok(cid, amounts)(r) for cid, amounts in joining.items()),
        ),
        LiveProbe(
            "T4",
            "What changes in the late payment rules from 1 April 2027?",
            f"new clause version(s) {sorted(april)}",
            lambda r: bool(april) and april <= _clauses_in(r),
        ),
        LiveProbe(
            "T4",
            "Which RBI rule currently governs the late fee my card can charge me?",
            f"clauses in force {sorted(late_now)}",
            lambda r: (
                late_now <= _clauses_in(r) and not ((_clauses_in(r) & late_primary) - late_now)
            ),
        ),
        LiveProbe(
            "T4",
            "Before the March 2024 amendment, what did the 2022 Master Direction say about the "
            "penalty when a bank delays closing my card?",
            f"one of {sorted(before_2024)}",
            lambda r: bool(before_2024 & _clauses_in(r)),
        ),
        LiveProbe(
            "T4",
            "How did the rules on closing a credit card change between the 2022 Master Direction "
            "and the 2025 Directions?",
            f"pairs {sorted(closure_pairs)}",
            lambda r: {k for pair in closure_pairs for k in pair} <= _clauses_in(r),
        ),
    ]


MODES: tuple[GraphMode, ...] = ("templates", "text2cypher")
PROBE_COLUMNS = [
    "#",
    "type",
    "question",
    "expected",
    "mode",
    "what ran",
    "ok",
    "correct",
    "retried",
    "calls",
    "tokens in/cache read/cache write/out",
    "$",
    "llm ms",
    "db ms",
]
SUMMARY_COLUMNS = [
    "mode",
    "correct",
    "executed",
    "retried",
    "calls",
    "live calls",
    "notional $",
    "$/question",
    "median llm ms (live)",
]


def _md_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _probe_cells(i: int, probe: LiveProbe, mode: str, r: GraphResult, correct: bool) -> list[str]:
    if r.path == "template":
        ran = f"{r.template_id} {json.dumps(r.params, sort_keys=True)}"
    elif r.path:
        ran = "`" + r.cypher.replace("\n", " ")[:220] + "`"
    else:
        ran = f"FAILED: {(r.error or '')[:120]}"
    t = r.tokens
    return [
        str(i),
        probe.qtype,
        probe.question[:70],
        probe.expected[:90],
        mode,
        ran,
        str(r.ok),
        str(correct),
        str(r.retried),
        str(r.llm_calls),
        f"{t['in']}/{t['cache_read']}/{t['cache_write']}/{t['out']}",
        f"{r.notional_usd:.4f}",
        f"{r.llm_ms:.0f}",
        f"{r.db_ms:.0f}",
    ]


def _summary_cells(mode: str, rows: list[tuple[LiveProbe, GraphResult, bool]]) -> list[str]:
    n = len(rows)
    usd = sum(r.notional_usd for _, r, _ in rows)
    live_ms = [r.llm_ms for _, r, _ in rows if r.cache_hits < r.llm_calls] or [0.0]
    return [
        mode,
        f"{sum(c for _, _, c in rows)}/{n}",
        f"{sum(r.ok for _, r, _ in rows)}/{n}",
        f"{sum(r.retried for _, r, _ in rows)}/{n}",
        str(sum(r.llm_calls for _, r, _ in rows)),
        str(sum(r.llm_calls - r.cache_hits for _, r, _ in rows)),
        f"{usd:.3f}",
        f"{usd / n:.4f}",
        f"{statistics.median(live_ms):.0f}",
    ]


@pytest.mark.live
def test_live_probe_templates_vs_text2cypher(
    catalog: list[dict[str, Any]], regs: Regulations
) -> None:
    from cardpilot.llm.client import LLMClient
    from cardpilot.retrieval.graph import open_retriever

    settings = get_settings()
    client = LLMClient(settings.llm, run_id=f"graph-probe-{time.strftime('%Y%m%d-%H%M%S')}")
    retriever, close = open_retriever(client)
    probes = live_probes(catalog, regs)
    results: dict[str, list[tuple[LiveProbe, GraphResult, bool]]] = {
        "templates": [],
        "text2cypher": [],
    }
    try:
        for probe in probes:
            for mode in MODES:
                result = retriever.ask(probe.question, mode=mode)
                results[mode].append((probe, result, result.ok and probe.judge(result)))
    finally:
        close()

    print("\n" + _md_row(PROBE_COLUMNS))
    print(_md_row(["---"] * len(PROBE_COLUMNS)))
    for i, probe in enumerate(probes, 1):
        for mode in MODES:
            print(_md_row(_probe_cells(i, probe, mode, *results[mode][i - 1][1:])))
    print("\n" + _md_row(SUMMARY_COLUMNS))
    print(_md_row(["---"] * len(SUMMARY_COLUMNS)))
    for mode, rows in results.items():
        print(_md_row(_summary_cells(mode, rows)))
    print(f"ledger: {client.ledger.path}")
    for mode, rows in results.items():
        for probe, r, correct in rows:
            if not correct:
                print(f"\n[{mode}] WRONG: {probe.question}\n  expected {probe.expected}")
                print(f"  error {r.error}\n  evidence {r.evidence_ids[:12]}")
                print(f"  rows {json.dumps(r.rows[:3])[:600]}")
    # The probe reports; it does not fail on wrong answers (E3 measures them).
    assert all(r.llm_calls >= 1 for rows in results.values() for _, r, _ in rows)
