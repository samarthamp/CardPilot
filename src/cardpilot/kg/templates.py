"""Parameterised, read-only Cypher templates over the knowledge graph.

Each :class:`Template` has an id, a description the ``query_gen`` model reads when it picks one,
typed parameters, and a fixed Cypher text. Parameters are validated against the live graph's
vocabulary (:class:`GraphVocabulary`) before anything runs: card ids, categories, topics, fee and
benefit kinds, networks, issuers, merchant brands, regulations and clause keys must exist, dates
must be ISO (``YYYY-MM-DD``) and numbers non-negative. Validated values are passed to Neo4j as
query parameters, never spliced into the text.

Every template is a pure read with fixed-length patterns (no variable-length traversal) and ends
in ``LIMIT $row_cap``. Templates return identifying keys (``card_id``, ``clause_key``,
``fact_id``) next to the values, so the retriever can turn any result into evidence ids.

Conventions the templates encode (and the Text2Cypher schema card states too):

* **In force on a date** ``d``: ``effective_from <= d AND (effective_to IS NULL OR effective_to
  >= d)``, over the card-direction family only (the 2022 Master Direction and its 2024
  amendment, the 2025 Directions and its 2026 amendment). The 2022 clauses end on 2025-11-27 for
  commercial banks only (``effective_to_scope``); rows carry that scope so an answer can say so.
* **Governing clause of a charge**: ``(Fee|Term)-[:GOVERNED_BY {role}]->(Clause)``, role
  ``primary`` by default. Every version of a governing clause is linked, so the date filter picks
  the version in force.
* **Reward rules**: a rule with named ``merchants`` applies only at those merchants (wherever
  they sit, even in a category the card excludes); a rule with none applies to its whole
  category; a card with no category-wide rule earns its ``all_other`` base rate unless it
  ``EXCLUDES`` the category. A named-merchant rule reaches a category either by being filed
  under it (``APPLIES_TO``) or through its merchants
  (``(RewardRule)-[:FOR_MERCHANT]->(Merchant)-[:IN_CATEGORY]->(Category)``: a ``partner_merchant``
  rule naming Swiggy covers part of ``food_delivery``). Rule rows carry a ``scope``:
  ``category`` (the whole category), ``merchants`` (only at the merchants listed in
  ``merchants``), ``base_rate`` or ``excluded``. ``effective_pct`` is the cashback rate, or
  ``100 * rate * point_value / per_inr`` for points and miles when the card has a
  ``reward_point_value`` term; otherwise null (not comparable).
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from cardpilot.kg.schema import CARD_REGULATIONS, DIRECTIONS_2025, MASTER_DIRECTION_2022

QType = Literal["T2", "T4", "T5"]
ParamKind = Literal[
    "card",
    "category",
    "topic",
    "numeric_fee",  # a Fee kind with a single amount or percentage (threshold comparisons)
    "card_charge",  # any Fee or Term kind a card can have
    "governed_charge",  # a Fee/Term kind with GOVERNED_BY links
    "benefit_kind",
    "network",
    "issuer",
    "merchant",
    "regulation",
    "clause",
    "date",
    "number",
    "role",
]
ROLES: tuple[str, ...] = ("primary", "related", "any")
AS_OF = "as_of"  # default marker: the question's as-of date

# JSON type of each parameter name in the structured-output schema. A name means the same thing
# (and has the same JSON type) in every template.
PARAM_JSON_TYPES: dict[str, str] = {
    "card": "string",
    "card_b": "string",
    "category": "string",
    "topic": "string",
    "fee_kind": "string",
    "benefit_kind": "string",
    "network": "string",
    "issuer": "string",
    "merchant": "string",
    "regulation": "string",
    "clause": "string",
    "date": "string",
    "date_b": "string",
    "max_value": "number",
    "min_visits": "number",
    "role": "string",
}


class TemplateParamError(ValueError):
    """Template parameters that do not fit the template or the graph's vocabulary."""


@dataclass(frozen=True)
class Param:
    name: str
    kind: ParamKind
    description: str
    required: bool = True
    default: str | float | None = None  # AS_OF for dates that default to the as-of date


@dataclass(frozen=True)
class Template:
    id: str
    qtype: QType
    description: str
    params: tuple[Param, ...]
    cypher: str
    example: str  # a question this template answers
    fixed: Mapping[str, Any] = field(default_factory=dict)  # internal parameters, not model-set

    @property
    def param_names(self) -> tuple[str, ...]:
        return tuple(p.name for p in self.params)


# ---------------------------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ClauseInfo:
    key: str
    version_of: str | None
    chunk_ids: tuple[str, ...]


@dataclass(frozen=True)
class GraphVocabulary:
    """What exists in the graph: the allowed parameter values and the evidence lookups."""

    cards: Mapping[str, str]  # card_id -> name
    issuers: Mapping[str, str]  # issuer_id -> name
    networks: tuple[str, ...]
    categories: tuple[str, ...]
    topics: Mapping[str, str]  # name -> description
    numeric_fee_kinds: tuple[str, ...]
    charge_kinds: tuple[str, ...]  # every Fee and Term kind
    governed_kinds: tuple[str, ...]
    benefit_kinds: tuple[str, ...]
    merchant_brands: tuple[str, ...]
    regulations: Mapping[
        str, tuple[str, str | None]
    ]  # card-direction id -> (title, effective_from)
    clauses: Mapping[str, ClauseInfo] = field(default_factory=dict)
    fact_labels: Mapping[str, str] = field(default_factory=dict)  # fact_id -> label
    merchant_ids: frozenset[str] = frozenset()
    all_regulations: frozenset[str] = frozenset()

    def brand(self, text: str) -> str | None:
        key = _brand_key(text)
        for brand in self.merchant_brands:
            if _brand_key(brand) == key:
                return brand
        return None


def _brand_key(text: str) -> str:
    return "".join(re.findall(r"[a-z0-9]+", text.lower()))


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    to_native = getattr(value, "to_native", None)
    native = to_native() if callable(to_native) else value
    return native.isoformat() if isinstance(native, date) else str(native)


Runner = Callable[[str], list[dict[str, Any]]]


def load_vocabulary(run: Runner) -> GraphVocabulary:
    """Read the vocabulary from the graph with a handful of small read queries."""

    def column(cypher: str, name: str = "v") -> tuple[str, ...]:
        return tuple(str(r[name]) for r in run(cypher) if r.get(name) is not None)

    cards = {
        str(r["id"]): str(r["name"])
        for r in run("MATCH (c:Card) RETURN c.card_id AS id, c.name AS name ORDER BY id")
    }
    issuers = {
        str(r["id"]): str(r["name"])
        for r in run("MATCH (i:Issuer) RETURN i.issuer_id AS id, i.name AS name ORDER BY id")
    }
    topics = {
        str(r["name"]): str(r["d"] or "")
        for r in run("MATCH (t:Topic) RETURN t.name AS name, t.description AS d ORDER BY name")
    }
    regulations = {
        str(r["id"]): (str(r["title"] or ""), _iso(r["f"]))
        for r in run(
            "MATCH (r:Regulation) RETURN r.id AS id, r.title AS title, r.effective_from AS f "
            "ORDER BY f, id"
        )
    }
    clauses = {
        str(r["key"]): ClauseInfo(
            str(r["key"]), r["v"] and str(r["v"]), tuple(str(c) for c in r["chunks"] or [])
        )
        for r in run(
            "MATCH (c:Clause) RETURN c.key AS key, c.version_of AS v, c.chunk_ids AS chunks "
            "ORDER BY key"
        )
    }
    facts = {
        str(r["id"]): str(r["label"])
        for r in run(
            "MATCH (n) WHERE n:Fee OR n:Term OR n:Benefit OR n:RewardRule "
            "RETURN n.fact_id AS id, [l IN labels(n) WHERE l IN "
            "['Fee', 'Term', 'Benefit', 'RewardRule']][0] AS label ORDER BY id"
        )
    }
    return GraphVocabulary(
        cards=cards,
        issuers=issuers,
        networks=column("MATCH (n:Network) RETURN n.name AS v ORDER BY v"),
        categories=column("MATCH (k:Category) RETURN k.name AS v ORDER BY v"),
        topics=topics,
        numeric_fee_kinds=column(
            "MATCH (f:Fee) WHERE f.pct IS NOT NULL OR f.amount_inr IS NOT NULL "
            "RETURN DISTINCT f.kind AS v ORDER BY v"
        ),
        charge_kinds=column(
            "MATCH (f) WHERE f:Fee OR f:Term RETURN DISTINCT f.kind AS v ORDER BY v"
        ),
        governed_kinds=column(
            "MATCH (f)-[:GOVERNED_BY]->(:Clause) WHERE f:Fee OR f:Term "
            "RETURN DISTINCT f.kind AS v ORDER BY v"
        ),
        benefit_kinds=column("MATCH (b:Benefit) RETURN DISTINCT b.kind AS v ORDER BY v"),
        merchant_brands=column("MATCH (m:Merchant) RETURN DISTINCT m.brand AS v ORDER BY v"),
        regulations={k: v for k, v in regulations.items() if k in CARD_REGULATIONS},
        clauses=clauses,
        fact_labels=facts,
        merchant_ids=frozenset(column("MATCH (m:Merchant) RETURN m.merchant_id AS v")),
        all_regulations=frozenset(regulations),
    )


# ---------------------------------------------------------------------------------------------
# Cypher building blocks
# ---------------------------------------------------------------------------------------------

_REGS = "[" + ", ".join(f"'{r}'" for r in CARD_REGULATIONS) + "]"


def _in_force(var: str, param: str = "$date") -> str:
    return (
        f"{var}.effective_from <= date({param}) "
        f"AND ({var}.effective_to IS NULL OR {var}.effective_to >= date({param}))"
    )


_POINT_VALUE = "head([(c)-[:HAS_TERM]->(t:Term {kind: 'reward_point_value'}) | t.value_inr])"


def _effective_pct(rule: str) -> str:
    """Cypher for a rule's effective reward percent (needs ``point_value`` in scope)."""
    return (
        f"CASE WHEN {rule} IS NULL THEN null "
        f"WHEN {rule}.earn_type = 'cashback' AND {rule}.per_inr IS NULL THEN toFloat({rule}.rate) "
        f"WHEN {rule}.per_inr IS NOT NULL AND {rule}.per_inr > 0 AND point_value IS NOT NULL "
        f"THEN round(100.0 * {rule}.rate * point_value / {rule}.per_inr, 4) ELSE null END"
    )


_EFFECTIVE_PCT = _effective_pct("r")


def _rule_columns(merchants: str = "r.merchants") -> str:
    return (
        "c.card_id AS card_id, c.name AS card_name, scope, r.category AS rule_category, "
        "r.earn_type AS earn_type, r.rate AS rate, r.per_inr AS per_inr, r.unit AS unit, "
        "point_value, effective_pct, r.cap AS cap, r.cap_unit AS cap_unit, "
        f"r.cap_period AS cap_period, r.cap_group AS cap_group, {merchants} AS merchants, "
        "r.conditions AS conditions, r.fact_id AS fact_id"
    )


_RULE_ORDER = "ORDER BY coalesce(effective_pct, -1.0) DESC, card_id, scope, fact_id"
_FEE_COLUMNS = (
    "f.kind AS fee_kind, f.amount_inr AS amount_inr, f.pct AS pct, f.pct_period AS pct_period, "
    "f.min_inr AS min_inr, f.slabs AS slabs, f.waiver_spend_inr AS waiver_spend_inr, "
    "f.waiver_period AS waiver_period, f.value AS value, f.unit AS unit, "
    "f.conditions AS conditions, f.quote AS quote, f.source_id AS source_id, f.page AS page, "
    "f.verified AS verified, f.fact_id AS fact_id"
)
_CLAUSE_COLUMNS = (
    "c.key AS clause_key, c.source_id AS regulation, c.para AS para, c.title AS title, "
    "c.effective_from AS effective_from, c.effective_to AS effective_to, "
    "c.effective_to_scope AS effective_to_scope, c.text AS text, c.chunk_ids AS chunk_ids"
)

# A rule limited to named merchants reaches a category in two ways: it is filed under it
# (APPLIES_TO), or some of its merchants sit in it ((RewardRule)-[:FOR_MERCHANT]->(Merchant)
# -[:IN_CATEGORY]->(Category), e.g. a partner_merchant rule naming Swiggy and Zomato covers part
# of food_delivery). Named-merchant rules apply even where the card excludes the category.
_SCOPED_TO_CATEGORY = (
    "size(m.merchants) > 0 "
    "AND (exists { (m)-[:APPLIES_TO]->(:Category {name: $category}) } "
    "OR exists { (m)-[:FOR_MERCHANT]->(:Merchant)-[:IN_CATEGORY]->(:Category {name: $category}) })"
)
# The named merchants a scoped rule covers in $category: its own list when it is filed under the
# category, else the brands of its merchants that sit in the category.
_SCOPED_MERCHANTS = (
    "CASE WHEN scope <> 'merchants' THEN r.merchants "
    "WHEN r.category = $category THEN r.merchants "
    "ELSE COLLECT { MATCH (r)-[:FOR_MERCHANT]->(x:Merchant)-[:IN_CATEGORY]->"
    "(:Category {name: $category}) RETURN DISTINCT x.brand AS brand ORDER BY brand } END"
)

# Reward rule(s) a card earns in a category ($card null = every card). One row per rule:
# scope 'category' (the whole category), 'merchants' (only at the named merchants in
# `merchants`), 'base_rate' (the all_other rate, which covers the category's other merchants
# when no category-wide rule exists) or 'excluded' (no rewards in the category outside named
# merchants). category_wide_pct is what the card earns across the rest of the category (best
# category or base rate), so a merchant-only rate is never mistaken for the category's rate.
# With $card null, a card that excludes the category is listed only for its named merchants.
_CATEGORY_RULES = f"""
MATCH (c:Card) WHERE $card IS NULL OR c.card_id = $card
WITH c, exists {{ (c)-[:EXCLUDES]->(:Category {{name: $category}}) }} AS excluded
OPTIONAL MATCH (c)-[:HAS_REWARD_RULE]->(r:RewardRule)-[:APPLIES_TO]->(:Category {{name: $category}})
WHERE size(r.merchants) = 0
WITH c, excluded, collect(r) AS wide
OPTIONAL MATCH (c)-[:HAS_REWARD_RULE]->(m:RewardRule)
WHERE {_SCOPED_TO_CATEGORY}
WITH c, excluded, wide, collect(m) AS scoped
WHERE $card IS NOT NULL OR NOT excluded OR size(scoped) > 0
OPTIONAL MATCH (c)-[:HAS_REWARD_RULE]->(b:RewardRule)
      -[:APPLIES_TO]->(:Category {{name: 'all_other'}})
WHERE NOT excluded AND $category <> 'all_other' AND size(b.merchants) = 0 AND size(wide) = 0
WITH c, excluded, wide, scoped, collect(b) AS base, {_POINT_VALUE} AS point_value
WITH c, point_value, [x IN wide | {{rule: x, scope: 'category'}}]
        + [y IN scoped | {{rule: y, scope: 'merchants'}}]
        + [z IN base | {{rule: z, scope: 'base_rate'}}]
        + CASE WHEN excluded THEN [{{rule: null, scope: 'excluded'}}] ELSE [] END AS picks
WITH c, point_value, [p IN picks | p {{.*, pct: {_effective_pct("p.rule")}}}] AS picks
WITH c, point_value, picks,
     reduce(best = null, v IN [p IN picks WHERE p.scope IN ['category', 'base_rate']
                                AND p.pct IS NOT NULL | p.pct] |
            CASE WHEN best IS NULL OR v > best THEN v ELSE best END) AS category_wide_pct
UNWIND picks AS p
WITH c, p.rule AS r, p.scope AS scope, p.pct AS effective_pct, point_value, category_wide_pct
RETURN {_rule_columns(_SCOPED_MERCHANTS)}, category_wide_pct
{_RULE_ORDER}
LIMIT $row_cap
"""

# Reward rule(s) a card earns at a merchant brand ($card null = every card). Scope 'merchants'
# (a rule naming the brand), 'category' (a category-wide rule of a category the brand sits in),
# 'base_rate' or 'excluded'.
_MERCHANT_RULES = f"""
MATCH (c:Card) WHERE $card IS NULL OR c.card_id = $card
OPTIONAL MATCH (c)-[:HAS_REWARD_RULE]->(r:RewardRule)
WHERE exists {{ (r)-[:FOR_MERCHANT]->(:Merchant {{brand: $merchant}}) }}
   OR (size(r.merchants) = 0 AND r.category <> 'all_other'
       AND exists {{ (r)-[:APPLIES_TO]->(:Category)
                     <-[:IN_CATEGORY]-(:Merchant {{brand: $merchant}}) }}
       AND NOT exists {{ (c)-[:EXCLUDES]->(:Category)<-[:APPLIES_TO]-(r) }})
WITH c, collect(r) AS hits
WITH c, hits,
     exists {{ (c)-[:EXCLUDES]->(:Category)<-[:IN_CATEGORY]-(:Merchant {{brand: $merchant}}) }}
       AS excluded
OPTIONAL MATCH (c)-[:HAS_REWARD_RULE]->(b:RewardRule)
      -[:APPLIES_TO]->(:Category {{name: 'all_other'}})
WHERE size(hits) = 0 AND NOT excluded AND size(b.merchants) = 0
WITH c, hits, excluded, collect(b) AS base
WITH c, [x IN hits | {{rule: x, scope: CASE WHEN size(x.merchants) > 0
           THEN 'merchants' ELSE 'category' END}}]
        + [y IN base | {{rule: y, scope: 'base_rate'}}]
        + CASE WHEN excluded AND size(hits) = 0 AND $card IS NOT NULL
               THEN [{{rule: null, scope: 'excluded'}}] ELSE [] END AS picks
UNWIND picks AS p
WITH c, p.rule AS r, p.scope AS scope, {_POINT_VALUE} AS point_value
WITH c, r, scope, point_value, {_EFFECTIVE_PCT} AS effective_pct
RETURN {_rule_columns()}
{_RULE_ORDER}
LIMIT $row_cap
"""


def _cypher(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.strip().splitlines())


# ---------------------------------------------------------------------------------------------
# Parameters used by several templates
# ---------------------------------------------------------------------------------------------

P_CARD = Param("card", "card", "card id, e.g. a value from the card list")
P_CARD_B = Param("card_b", "card", "the second card id to compare with")
P_CATEGORY = Param("category", "category", "spend category")
P_TOPIC = Param("topic", "topic", "regulation topic")
P_NUMERIC_FEE = Param(
    "fee_kind",
    "numeric_fee",
    "fee kind with one amount (INR) or percentage: joining/annual/add-on/redemption fees in INR; "
    "forex_markup, finance_charge (monthly), cash_advance_fee in percent",
)
P_CARD_CHARGE = Param("fee_kind", "card_charge", "fee or term kind of a card")
P_GOVERNED = Param("fee_kind", "governed_charge", "charge kind with governing RBI clauses")
P_BENEFIT = Param("benefit_kind", "benefit_kind", "benefit kind")
P_MERCHANT = Param("merchant", "merchant", "merchant brand, e.g. Swiggy, Amazon, IndiGo")
P_DATE = Param(
    "date", "date", "ISO date YYYY-MM-DD; defaults to today", required=False, default=AS_OF
)
P_ROLE = Param(
    "role",
    "role",
    "GOVERNED_BY role: primary (the clause that sets the rule, default), related, or any",
    required=False,
    default="primary",
)
P_CLAUSE = Param(
    "clause",
    "clause",
    "clause key <regulation_id>#<para>, e.g. rbi-cc-dc-directions-2025#23(5)",
)
P_REGULATION_OPT = Param(
    "regulation", "regulation", "restrict to one regulation id", required=False
)


# ---------------------------------------------------------------------------------------------
# The library
# ---------------------------------------------------------------------------------------------

TEMPLATES: tuple[Template, ...] = (
    # --- T2: relational over the product subgraph ---------------------------------------------
    Template(
        "cards_by_fee_max",
        "T2",
        "Cards whose fee of one kind is at most a threshold (INR for fees, percent for "
        "forex_markup / finance_charge / cash_advance_fee), cheapest first. A card with no fact "
        "for that fee is not listed (unknown, not zero). Lifetime-free: annual_fee <= 0.",
        (P_NUMERIC_FEE, Param("max_value", "number", "upper bound (inclusive)")),
        _cypher("""
MATCH (c:Card)-[:HAS_FEE]->(f:Fee {kind: $fee_kind})
WITH c, f, coalesce(f.pct, f.amount_inr) AS fee_value
WHERE fee_value IS NOT NULL AND fee_value <= $max_value
RETURN c.card_id AS card_id, c.name AS card_name, f.kind AS fee_kind, fee_value,
       f.unit AS unit, f.min_inr AS min_inr, f.waiver_spend_inr AS waiver_spend_inr,
       f.conditions AS conditions, f.fact_id AS fact_id
ORDER BY fee_value, card_id
LIMIT $row_cap"""),
        "Which cards have a forex markup of 2% or less?",
    ),
    Template(
        "cards_by_fee_max_with_benefit",
        "T2",
        "Cards whose fee of one kind is at most a threshold AND that offer a benefit (lounge "
        "benefits count only with at least one visit). Returns the fee value and every "
        "matching benefit fact with its visits, period and spend condition.",
        (
            P_NUMERIC_FEE,
            Param("max_value", "number", "upper bound for the fee (inclusive)"),
            P_BENEFIT,
        ),
        _cypher("""
MATCH (c:Card)-[:HAS_FEE]->(f:Fee {kind: $fee_kind})
WITH c, f, coalesce(f.pct, f.amount_inr) AS fee_value
WHERE fee_value IS NOT NULL AND fee_value <= $max_value
MATCH (c)-[:OFFERS]->(b:Benefit {kind: $benefit_kind})
WHERE b.visits IS NULL OR b.visits > 0
RETURN c.card_id AS card_id, c.name AS card_name, fee_value, f.unit AS fee_unit,
       f.fact_id AS fee_fact_id,
       collect({visits: b.visits, period: b.period, spend_condition_inr: b.spend_condition_inr,
                description: b.description, conditions: b.conditions, fact_id: b.fact_id})
         AS benefits
ORDER BY fee_value, card_id
LIMIT $row_cap"""),
        "Which cards with forex markup under 3.5% also give domestic lounge access?",
    ),
    Template(
        "cards_with_benefit",
        "T2",
        "Cards offering a benefit kind, one row per benefit fact (lounge tiers are separate "
        "facts), with visits, period, spend condition, percentages and caps. Optional minimum "
        "number of visits.",
        (
            P_BENEFIT,
            Param("min_visits", "number", "minimum visits per period", required=False),
        ),
        _cypher("""
MATCH (c:Card)-[:OFFERS]->(b:Benefit {kind: $benefit_kind})
WHERE (b.visits IS NULL OR b.visits > 0)
  AND ($min_visits IS NULL OR b.visits >= $min_visits)
RETURN c.card_id AS card_id, c.name AS card_name, b.kind AS benefit_kind, b.visits AS visits,
       b.period AS period, b.spend_condition_inr AS spend_condition_inr, b.pct AS pct,
       b.min_txn_inr AS min_txn_inr, b.max_txn_inr AS max_txn_inr, b.cap_inr AS cap_inr,
       b.cap_period AS cap_period, b.description AS description, b.conditions AS conditions,
       b.fact_id AS fact_id
ORDER BY card_id, visits, fact_id
LIMIT $row_cap"""),
        "Which cards give international lounge access?",
    ),
    Template(
        "card_fee",
        "T2",
        "One card's fee or term of one kind (amount, percentage, late-fee slabs as JSON, waiver "
        "threshold, minimum due, interest-free days), with its source quote.",
        (P_CARD, P_CARD_CHARGE),
        _cypher(f"""
MATCH (c:Card {{card_id: $card}})-[:HAS_FEE|HAS_TERM]->(f)
WHERE f.kind = $fee_kind
RETURN c.card_id AS card_id, c.name AS card_name, {_FEE_COLUMNS}
ORDER BY fact_id
LIMIT $row_cap"""),
        "What is the annual fee on the Axis ACE card and how do I get it waived?",
    ),
    Template(
        "compare_cards_fee",
        "T2",
        "Two cards side by side on one fee or term kind.",
        (P_CARD, P_CARD_B, P_CARD_CHARGE),
        _cypher(f"""
MATCH (c:Card)-[:HAS_FEE|HAS_TERM]->(f)
WHERE c.card_id IN [$card, $card_b] AND f.kind = $fee_kind
RETURN c.card_id AS card_id, c.name AS card_name, {_FEE_COLUMNS}
ORDER BY card_id, fact_id
LIMIT $row_cap"""),
        "Which has the lower joining fee, SBI Cashback or HDFC Millennia?",
    ),
    Template(
        "card_fee_schedule",
        "T2",
        "Every fee and term of one card (its full schedule of charges).",
        (P_CARD,),
        _cypher(f"""
MATCH (c:Card {{card_id: $card}})-[:HAS_FEE|HAS_TERM]->(f)
RETURN c.card_id AS card_id, c.name AS card_name, {_FEE_COLUMNS}
ORDER BY fee_kind, fact_id
LIMIT $row_cap"""),
        "What are all the charges on the ICICI Coral card?",
    ),
    Template(
        "card_benefits",
        "T2",
        "Every benefit of one card (lounges, fuel surcharge waiver, welcome and milestone "
        "benefits).",
        (P_CARD,),
        _cypher("""
MATCH (c:Card {card_id: $card})-[:OFFERS]->(b:Benefit)
RETURN c.card_id AS card_id, c.name AS card_name, b.kind AS benefit_kind, b.visits AS visits,
       b.period AS period, b.spend_condition_inr AS spend_condition_inr, b.pct AS pct,
       b.cap_inr AS cap_inr, b.cap_period AS cap_period, b.description AS description,
       b.conditions AS conditions, b.fact_id AS fact_id
ORDER BY benefit_kind, fact_id
LIMIT $row_cap"""),
        "What perks does the Axis Atlas card come with?",
    ),
    Template(
        "card_reward_rules",
        "T2",
        "Every reward rule of one card (category, earn type, rate, per-INR, caps, named "
        "merchants) and the categories it excludes from rewards. A rule with named merchants "
        "applies only at them; merchant_categories lists the spend categories those merchants "
        "sit in (a partner_merchant rule naming Swiggy and Zomato covers part of "
        "food_delivery).",
        (P_CARD,),
        _cypher("""
MATCH (c:Card {card_id: $card})
OPTIONAL MATCH (c)-[:HAS_REWARD_RULE]->(r:RewardRule)-[:APPLIES_TO]->(k:Category)
RETURN c.card_id AS card_id, c.name AS card_name, k.name AS category,
       CASE WHEN r IS NULL THEN null WHEN size(r.merchants) = 0 THEN 'category'
            ELSE 'merchants' END AS scope,
       r.earn_type AS earn_type, r.rate AS rate, r.per_inr AS per_inr, r.unit AS unit,
       r.cap AS cap, r.cap_unit AS cap_unit, r.cap_period AS cap_period,
       r.cap_group AS cap_group, r.merchants AS merchants,
       COLLECT { MATCH (r)-[:FOR_MERCHANT]->(m:Merchant)-[:IN_CATEGORY]->(mk:Category)
                 WITH mk.name AS spend_category, m.brand AS brand
                 ORDER BY spend_category, brand
                 WITH spend_category, collect(DISTINCT brand) AS brands
                 RETURN {category: spend_category, brands: brands} AS item
                 ORDER BY item.category } AS merchant_categories,
       r.conditions AS conditions, r.fact_id AS fact_id,
       [(c)-[:EXCLUDES]->(x:Category) | x.name] AS excluded_categories
ORDER BY category, fact_id
LIMIT $row_cap"""),
        "How does the SBI Cashback card earn rewards?",
    ),
    Template(
        "best_cards_for_category",
        "T2",
        "Rank cards for spending in a category by effective reward rate, one row per rule: "
        "scope category (the whole category), scope merchants (only at the named merchants in "
        "merchants, from rules filed under the category or partner/merchant rules whose "
        "merchants sit in it, e.g. 5% at Swiggy and Zomato for food_delivery), scope base_rate "
        "(the card's all_other rate, earned on the rest of the category when it has no "
        "category-wide rule), scope excluded. category_wide_pct is what the card earns across "
        "the rest of the category. A card that excludes the category is listed only for its "
        "named-merchant rules. effective_pct is null when points have no known rupee value.",
        (P_CATEGORY,),
        _cypher(_CATEGORY_RULES),
        "Which card gives the best rewards on dining?",
        fixed={"card": None},
    ),
    Template(
        "cards_rewarding_merchant",
        "T2",
        "Rank cards for spending at a merchant brand: rules naming the merchant (scope "
        "merchants), category-wide rules for the merchant's category (scope category), else "
        "the base rate (scope base_rate). A card that excludes the merchant's category gets no "
        "base rate.",
        (P_MERCHANT,),
        _cypher(_MERCHANT_RULES),
        "Which card should I use on Swiggy?",
        fixed={"card": None},
    ),
    Template(
        "cards_by_network",
        "T2",
        "Cards available on a card network (Visa, Mastercard, RuPay, American Express).",
        (Param("network", "network", "card network"),),
        _cypher("""
MATCH (c:Card)-[e:ON_NETWORK]->(n:Network {name: $network})
RETURN c.card_id AS card_id, c.name AS card_name, n.name AS network,
       collect(e.fact_id) AS fact_ids
ORDER BY card_id
LIMIT $row_cap"""),
        "Which cards are available on RuPay?",
    ),
    Template(
        "cards_by_issuer",
        "T2",
        "Cards from one issuer, with segment, joining and annual fee.",
        (Param("issuer", "issuer", "issuer id"),),
        _cypher("""
MATCH (i:Issuer {issuer_id: $issuer})-[:ISSUES]->(c:Card)
RETURN c.card_id AS card_id, c.name AS card_name, c.segment AS segment, i.name AS issuer,
       [(c)-[:HAS_FEE]->(f:Fee {kind: 'annual_fee'}) | f.amount_inr] AS annual_fee_inr,
       [(c)-[:HAS_FEE]->(f:Fee {kind: 'joining_fee'}) | f.amount_inr] AS joining_fee_inr
ORDER BY card_id
LIMIT $row_cap"""),
        "What cards does SBI Card offer?",
    ),
    Template(
        "cards_excluding_category",
        "T2",
        "Cards that exclude a spend category from rewards (no rewards on rent, fuel, wallet "
        "loads, ...). merchant_exceptions lists the card's rules for named merchants in that "
        "category, which still earn (e.g. a fuel co-brand card at its own fuel brand).",
        (P_CATEGORY,),
        _cypher("""
MATCH (c:Card)-[e:EXCLUDES]->(k:Category {name: $category})
RETURN c.card_id AS card_id, c.name AS card_name, k.name AS category,
       e.conditions AS conditions, e.fact_id AS fact_id,
       [(c)-[:HAS_REWARD_RULE]->(m:RewardRule)
         WHERE size(m.merchants) > 0
           AND (exists { (m)-[:APPLIES_TO]->(k) }
                OR exists { (m)-[:FOR_MERCHANT]->(:Merchant)-[:IN_CATEGORY]->(k) })
         | {merchants: m.merchants, earn_type: m.earn_type, rate: m.rate, per_inr: m.per_inr,
            fact_id: m.fact_id}] AS merchant_exceptions
ORDER BY card_id
LIMIT $row_cap"""),
        "Which cards give no rewards on rent payments?",
    ),
    # --- T4: temporal over the regulation subgraph --------------------------------------------
    Template(
        "clauses_on_topic_in_force",
        "T4",
        "RBI card-direction clauses about a topic that are in force on a date (default today), "
        "with their text and chunk ids. Optionally one regulation only.",
        (P_TOPIC, P_DATE, P_REGULATION_OPT),
        _cypher(f"""
MATCH (c:Clause)-[:ABOUT]->(:Topic {{name: $topic}})
WHERE c.source_id IN {_REGS} AND ($regulation IS NULL OR c.source_id = $regulation)
  AND {_in_force("c")}
RETURN {_CLAUSE_COLUMNS}
ORDER BY regulation, clause_key
LIMIT $row_cap"""),
        "What do the RBI rules say about closing a credit card right now?",
    ),
    Template(
        "clauses_for_charge_in_force",
        "T4",
        "The RBI clause version(s) governing a charge kind on a date (default today), by "
        "GOVERNED_BY role (default primary).",
        (P_GOVERNED, P_DATE, P_ROLE),
        _cypher(f"""
MATCH (f)-[g:GOVERNED_BY]->(c:Clause)
WHERE (f:Fee OR f:Term) AND f.kind = $fee_kind AND ($role = 'any' OR g.role = $role)
  AND {_in_force("c")}
WITH DISTINCT c, g.role AS role
RETURN {_CLAUSE_COLUMNS}, role
ORDER BY role, clause_key
LIMIT $row_cap"""),
        "Which RBI rule governs late payment charges in June 2027?",
    ),
    Template(
        "topic_changes_2022_to_2025",
        "T4",
        "What changed for a topic between the 2022 Master Direction and the 2025 Directions: "
        "each 2022 clause with its 2025 successor(s) and the change (same / reworded / changed), "
        "2022 clauses removed in 2025, and 2025 clauses with no 2022 predecessor (new).",
        (P_TOPIC,),
        _cypher(f"""
MATCH (o:Clause {{source_id: '{MASTER_DIRECTION_2022}'}})-[:ABOUT]->(:Topic {{name: $topic}})
WHERE o.version_of IS NULL
OPTIONAL MATCH (o)-[s:SUCCEEDED_BY]->(n:Clause)
RETURN o.key AS old_clause, n.key AS new_clause,
       coalesce(s.change, o.change_in_2025, 'no successor linked') AS change,
       coalesce(s.note, o.change_note) AS note, o.text AS old_text, n.text AS new_text,
       o.chunk_ids AS old_chunk_ids, n.chunk_ids AS new_chunk_ids
ORDER BY old_clause, new_clause
LIMIT $row_cap
UNION ALL
MATCH (n:Clause {{source_id: '{DIRECTIONS_2025}'}})-[:ABOUT]->(:Topic {{name: $topic}})
WHERE n.new_since_2022 = true AND n.version_of IS NULL
RETURN null AS old_clause, n.key AS new_clause, 'new' AS change, null AS note,
       null AS old_text, n.text AS new_text, null AS old_chunk_ids, n.chunk_ids AS new_chunk_ids
ORDER BY new_clause
LIMIT $row_cap"""),
        "How did the rules on card closure change from the 2022 Master Direction to 2025?",
    ),
    Template(
        "amendments_taking_effect",
        "T4",
        "Clause amendments (old version -> new version) taking effect on or after a date "
        "(default today), optionally up to an end date and for one topic, with what changed.",
        (
            Param("date", "date", "earliest effective date (ISO)", required=False, default=AS_OF),
            Param("date_b", "date", "latest effective date (ISO)", required=False),
            Param("topic", "topic", "restrict to one topic", required=False),
        ),
        _cypher("""
MATCH (o:Clause)-[a:AMENDED_BY]->(n:Clause)
WHERE a.effective_from >= date($date)
  AND ($date_b IS NULL OR a.effective_from <= date($date_b))
  AND ($topic IS NULL OR exists { (n)-[:ABOUT]->(:Topic {name: $topic}) }
       OR exists { (o)-[:ABOUT]->(:Topic {name: $topic}) })
RETURN o.key AS old_clause, n.key AS new_clause, a.effective_from AS effective_from,
       a.source_id AS amended_by, a.change AS change, a.note AS note,
       o.effective_to AS old_effective_to, o.text AS old_text, n.text AS new_text,
       o.chunk_ids AS old_chunk_ids, n.chunk_ids AS new_chunk_ids
ORDER BY effective_from, new_clause
LIMIT $row_cap"""),
        "What changes in the late payment rules from 1 April 2027?",
    ),
    Template(
        "clause_versions",
        "T4",
        "Every version of one clause, earliest first, with dates, text, and the amendment that "
        "replaced each version.",
        (P_CLAUSE,),
        _cypher("""
MATCH (c:Clause) WHERE c.key = $clause OR c.version_of = $clause
OPTIONAL MATCH (c)-[a:AMENDED_BY]->(nxt:Clause)
RETURN c.key AS clause_key, c.effective_from AS effective_from, c.effective_to AS effective_to,
       c.effective_to_scope AS effective_to_scope, c.text_source_id AS text_source_id,
       c.text_scope AS text_scope, c.text AS text, c.chunk_ids AS chunk_ids,
       nxt.key AS amended_into, a.effective_from AS amended_from, a.note AS amendment_note
ORDER BY effective_from, clause_key
LIMIT $row_cap"""),
        "How has paragraph 23(5) of the 2025 Directions changed over time?",
    ),
    Template(
        "clause_in_force_on_date",
        "T4",
        "The version of one clause that was (or will be) in force on a date.",
        (P_CLAUSE, P_DATE),
        _cypher(f"""
MATCH (c:Clause) WHERE (c.key = $clause OR c.version_of = $clause) AND {_in_force("c")}
RETURN {_CLAUSE_COLUMNS}, c.text_source_id AS text_source_id, c.text_scope AS text_scope
ORDER BY clause_key
LIMIT $row_cap"""),
        "What did paragraph 8(a) of the 2022 Master Direction say in January 2023?",
    ),
    Template(
        "clause_correspondence",
        "T4",
        "The 2025 successor(s) of a 2022 Master Direction clause, or the 2022 predecessor(s) of a "
        "2025 clause, with the kind of change and a note.",
        (P_CLAUSE,),
        _cypher("""
MATCH (o:Clause {key: $clause})-[s:SUCCEEDED_BY]->(n:Clause)
RETURN o.key AS old_clause, n.key AS new_clause, s.change AS change, s.note AS note,
       o.text AS old_text, n.text AS new_text, o.chunk_ids AS old_chunk_ids,
       n.chunk_ids AS new_chunk_ids
ORDER BY new_clause
LIMIT $row_cap
UNION ALL
MATCH (o:Clause)-[s:SUCCEEDED_BY]->(n:Clause {key: $clause})
RETURN o.key AS old_clause, n.key AS new_clause, s.change AS change, s.note AS note,
       o.text AS old_text, n.text AS new_text, o.chunk_ids AS old_chunk_ids,
       n.chunk_ids AS new_chunk_ids
ORDER BY old_clause
LIMIT $row_cap"""),
        "Which 2025 paragraph replaced paragraph 9(b) of the 2022 Master Direction?",
    ),
    Template(
        "regulation_timeline",
        "T4",
        "The RBI card directions with issue and effective dates, scope, and what each supersedes "
        "or amends (optionally one regulation).",
        (P_REGULATION_OPT,),
        _cypher(f"""
MATCH (r:Regulation)
WHERE r.id IN {_REGS} AND ($regulation IS NULL OR r.id = $regulation)
OPTIONAL MATCH (r)-[:SUPERSEDES]->(old:Regulation)
OPTIONAL MATCH (r)-[:AMENDS]->(base:Regulation)
RETURN r.id AS regulation, r.title AS title, r.version_date AS version_date,
       r.effective_from AS effective_from, r.applies_to AS applies_to,
       collect(DISTINCT old.id) AS supersedes, collect(DISTINCT base.id) AS amends
ORDER BY effective_from, regulation
LIMIT $row_cap"""),
        "When does the 2026 amendment to the credit card directions take effect?",
    ),
    # --- T5: the graph half of compositional questions ----------------------------------------
    Template(
        "card_fee_with_governing_clause",
        "T5",
        "A card's fee or term of one kind together with the RBI clause version(s) governing it "
        "on a date (default today), by role (default primary), with clause text and chunk ids.",
        (P_CARD, P_CARD_CHARGE, P_DATE, P_ROLE),
        _cypher(f"""
MATCH (c:Card {{card_id: $card}})-[:HAS_FEE|HAS_TERM]->(f)
WHERE f.kind = $fee_kind
OPTIONAL MATCH (f)-[g:GOVERNED_BY]->(k:Clause)
WHERE ($role = 'any' OR g.role = $role) AND {_in_force("k")}
RETURN c.card_id AS card_id, c.name AS card_name, {_FEE_COLUMNS},
       k.key AS clause_key, g.role AS role, k.effective_from AS clause_effective_from,
       k.effective_to AS clause_effective_to, k.text AS clause_text, k.chunk_ids AS chunk_ids
ORDER BY fact_id, role, clause_key
LIMIT $row_cap"""),
        "What late fee does my HDFC Millennia charge, and which RBI rule applies to it today?",
    ),
    Template(
        "card_reward_for_category",
        "T5",
        "What one card earns in a spend category, one row per rule: its category-wide rule(s) "
        "(scope category), rules for named merchants in the category (scope merchants, with "
        "the merchants they cover, including partner/merchant rules whose merchants sit in the "
        "category), else its base rate on the rest of the category (scope base_rate), or scope "
        "excluded if the card excludes the category from rewards. category_wide_pct is what it "
        "earns across the rest of the category.",
        (P_CARD, P_CATEGORY),
        _cypher(_CATEGORY_RULES),
        "What do I earn on fuel with my SBI BPCL card?",
    ),
    Template(
        "card_reward_for_merchant",
        "T5",
        "What one card earns at a merchant brand: rules naming the merchant (scope merchants), "
        "category rules for its category (scope category), else the base rate (scope "
        "base_rate), or scope excluded.",
        (P_CARD, P_MERCHANT),
        _cypher(_MERCHANT_RULES),
        "How much cashback does my Axis ACE give on Zomato orders?",
    ),
)

TEMPLATE_IDS: tuple[str, ...] = tuple(t.id for t in TEMPLATES)
NO_TEMPLATE = "none"


def get_template(template_id: str) -> Template:
    for template in TEMPLATES:
        if template.id == template_id:
            return template
    raise KeyError(f"unknown template {template_id!r}")


# ---------------------------------------------------------------------------------------------
# Parameter validation
# ---------------------------------------------------------------------------------------------

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _suggest(value: str, choices: Sequence[str]) -> str:
    close = difflib.get_close_matches(value, list(choices), n=3, cutoff=0.6)
    return f"; did you mean {', '.join(repr(c) for c in close)}?" if close else ""


def _choice(value: Any, choices: Sequence[str], what: str, *, normalise: bool = False) -> str:
    text = str(value).strip()
    if text in choices:
        return text
    if normalise:
        folded = text.lower().replace(" ", "_").replace("-", "_")
        for choice in choices:
            if choice.lower() == folded or choice.lower() == text.lower():
                return choice
    listed = ", ".join(choices) if len(choices) <= 40 else f"{len(choices)} values"
    raise TemplateParamError(f"{text!r} is not a known {what} ({listed}){_suggest(text, choices)}")


def _validate_one(param: Param, value: Any, vocab: GraphVocabulary) -> Any:
    kind = param.kind
    if kind == "number":
        if isinstance(value, bool):
            raise TemplateParamError(f"expected a number, got {value!r}")
        try:
            number = float(str(value).replace(",", "").strip())
        except ValueError as exc:
            raise TemplateParamError(f"expected a number, got {value!r}") from exc
        if number < 0 or number != number or number in (float("inf"), float("-inf")):
            raise TemplateParamError(f"expected a non-negative number, got {value!r}")
        return int(number) if number.is_integer() else number
    if not isinstance(value, str | int | float):
        raise TemplateParamError(f"expected a string, got {type(value).__name__}")
    text = str(value).strip()
    if kind == "date":
        if not _ISO_DATE.fullmatch(text):
            raise TemplateParamError(f"expected an ISO date YYYY-MM-DD, got {text!r}")
        try:
            return date.fromisoformat(text).isoformat()
        except ValueError as exc:
            raise TemplateParamError(f"{text!r} is not a valid date") from exc
    if kind == "card":
        if text in vocab.cards:
            return text
        for card_id, name in vocab.cards.items():
            if text.lower() in (card_id.lower(), name.lower()):
                return card_id
        return _choice(text, sorted(vocab.cards), "card id")
    if kind == "issuer":
        for issuer_id, name in vocab.issuers.items():
            if text.lower() in (issuer_id.lower(), name.lower()):
                return issuer_id
        return _choice(text, sorted(vocab.issuers), "issuer id")
    if kind == "network":
        return _choice(text, vocab.networks, "network", normalise=True)
    if kind == "category":
        return _choice(text, vocab.categories, "spend category", normalise=True)
    if kind == "topic":
        return _choice(text, sorted(vocab.topics), "topic", normalise=True)
    if kind == "numeric_fee":
        return _choice(text, vocab.numeric_fee_kinds, "fee kind with one amount", normalise=True)
    if kind == "card_charge":
        return _choice(text, vocab.charge_kinds, "fee or term kind", normalise=True)
    if kind == "governed_charge":
        return _choice(
            text, vocab.governed_kinds, "charge kind with governing clauses", normalise=True
        )
    if kind == "benefit_kind":
        return _choice(text, vocab.benefit_kinds, "benefit kind", normalise=True)
    if kind == "role":
        return _choice(text.lower(), ROLES, "role")
    if kind == "regulation":
        return _choice(text, sorted(vocab.regulations), "card regulation id")
    if kind == "merchant":
        brand = vocab.brand(text)
        if brand is None:
            raise TemplateParamError(
                f"{text!r} is not a known merchant brand{_suggest(text, vocab.merchant_brands)}"
            )
        return brand
    if kind == "clause":
        info = vocab.clauses.get(text)
        if info is None:
            raise TemplateParamError(
                f"{text!r} is not a clause key (<regulation_id>#<para>, e.g. "
                f"{DIRECTIONS_2025}#23(5)){_suggest(text, sorted(vocab.clauses))}"
            )
        return info.version_of or info.key  # versions resolve to the base clause
    raise TemplateParamError(f"unsupported parameter kind {kind!r}")  # pragma: no cover


def validate_params(
    template: Template,
    raw: Mapping[str, Any] | None,
    vocab: GraphVocabulary,
    *,
    as_of: date,
) -> dict[str, Any]:
    """Check and normalise model-filled parameters; raise TemplateParamError listing every issue.

    Parameters the template does not use are ignored. Optional parameters left out (or null)
    take their default (dates default to ``as_of``). The result also holds the template's fixed
    parameters, ready to pass to Neo4j (``row_cap`` is added by the caller).
    """
    raw = dict(raw or {})
    values: dict[str, Any] = dict(template.fixed)
    problems: list[str] = []
    for param in template.params:
        value = raw.get(param.name)
        if isinstance(value, str) and not value.strip():
            value = None
        if value is None:
            if param.required:
                problems.append(f"{param.name}: required ({param.description})")
                continue
            default = param.default
            values[param.name] = as_of.isoformat() if default == AS_OF else default
            continue
        try:
            values[param.name] = _validate_one(param, value, vocab)
        except TemplateParamError as exc:
            problems.append(f"{param.name}: {exc}")
    if not problems and template.id == "compare_cards_fee" and values["card"] == values["card_b"]:
        problems.append("card_b: must differ from card")
    if problems:
        raise TemplateParamError(f"template {template.id}: " + "; ".join(problems))
    return values


# ---------------------------------------------------------------------------------------------
# Rendering for the selection prompt
# ---------------------------------------------------------------------------------------------

_KIND_VALUES: dict[ParamKind, str] = {
    "card": "a card id from Cards",
    "category": "a value from Spend categories",
    "topic": "a value from Topics",
    "numeric_fee": "a value from Fee kinds with one amount",
    "card_charge": "a value from Fee and term kinds",
    "governed_charge": "a value from Charge kinds with governing clauses",
    "benefit_kind": "a value from Benefit kinds",
    "network": "a value from Networks",
    "issuer": "an issuer id from Issuers",
    "merchant": "a merchant brand (see the linked entities)",
    "regulation": "a regulation id from Regulations",
    "clause": "a clause key",
    "date": "ISO date YYYY-MM-DD",
    "number": "a number",
    "role": "primary | related | any",
}


def render_catalogue(templates: Sequence[Template] = TEMPLATES) -> str:
    """The template catalogue for the system prompt: id, type, description, parameters."""
    blocks = []
    for t in templates:
        lines = [f"### {t.id} ({t.qtype})", t.description, f"Example: {t.example}"]
        for p in t.params:
            need = "required" if p.required else "optional"
            if not p.required and p.default is not None:
                default = "today" if p.default == AS_OF else str(p.default)
                need += f", default {default}"
            lines.append(f"- {p.name} ({need}): {p.description} [{_KIND_VALUES[p.kind]}]")
        if not t.params:
            lines.append("- (no parameters)")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def render_vocabulary(vocab: GraphVocabulary) -> str:
    """Allowed parameter values, read from the graph (deterministic for a given graph)."""
    regs = [
        f"- {rid}: {title} (in force from {start or 'n/a'})"
        for rid, (title, start) in vocab.regulations.items()
    ]
    sections = [
        ("Cards", [f"- {cid}: {name}" for cid, name in sorted(vocab.cards.items())]),
        ("Issuers", [f"- {iid}: {name}" for iid, name in sorted(vocab.issuers.items())]),
        ("Networks", [", ".join(vocab.networks)]),
        ("Spend categories", [", ".join(vocab.categories)]),
        ("Fee kinds with one amount", [", ".join(vocab.numeric_fee_kinds)]),
        ("Fee and term kinds", [", ".join(vocab.charge_kinds)]),
        ("Charge kinds with governing clauses", [", ".join(vocab.governed_kinds)]),
        ("Benefit kinds", [", ".join(vocab.benefit_kinds)]),
        ("Topics", [f"- {name}: {desc}" for name, desc in sorted(vocab.topics.items())]),
        ("Regulations", regs),
        (
            "Merchant brands",
            [f"{len(vocab.merchant_brands)} brands, e.g. " + ", ".join(vocab.merchant_brands[:12])],
        ),
    ]
    return "\n\n".join(f"### {title}\n" + "\n".join(lines) for title, lines in sections)


def params_json_schema(templates: Sequence[Template] = TEMPLATES) -> dict[str, Any]:
    """Structured output for template selection: an id (or "none") and flat, typed params."""
    used = sorted({p.name for t in templates for p in t.params})
    return {
        "type": "object",
        "properties": {
            "template_id": {"type": "string", "enum": [*[t.id for t in templates], NO_TEMPLATE]},
            "params": {
                "type": "object",
                "properties": {name: {"type": [PARAM_JSON_TYPES[name], "null"]} for name in used},
                "additionalProperties": False,
            },
            "reason": {"type": "string"},
        },
        "required": ["template_id", "params", "reason"],
        "additionalProperties": False,
    }


__all__ = [
    "NO_TEMPLATE",
    "TEMPLATES",
    "TEMPLATE_IDS",
    "ClauseInfo",
    "GraphVocabulary",
    "Param",
    "Template",
    "TemplateParamError",
    "get_template",
    "load_vocabulary",
    "params_json_schema",
    "render_catalogue",
    "render_vocabulary",
    "validate_params",
]
