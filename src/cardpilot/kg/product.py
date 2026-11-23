"""The product subgraph from ``data/catalog/cards.yaml`` and the warehouse merchants (no LLM).

Every catalog fact becomes its own node or edge, keeping its provenance (``fact_id``,
``source_id``, ``page``, ``quote``, ``verified``, ``conditions``). Several facts for one field
(conditional reward rules, lounge tiers, two network facts) stay separate: the graph does not
resolve conflicts; queries see every fact with its conditions.

``fact_id`` is ``cardpilot.catalog.extract.fact_id`` of the fact: a content hash that equals the H1
review item id whenever the reviewer accepted the fact unedited (``cards.yaml`` does not carry the
item id). Identical duplicate facts get ``#2``, ``#3`` suffixes.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb

from cardpilot.catalog.extract import fact_id as catalog_fact_id
from cardpilot.catalog.schema import CATEGORIES, FIELDS, ExtractedFact
from cardpilot.config import get_settings, resolve_path
from cardpilot.kg.schema import (
    BENEFIT_FIELDS,
    FEE_FIELD_KIND,
    ISSUER_ENTITY_TYPES,
    ISSUER_NAMES,
    TERM_FIELD_KIND,
)

log = logging.getLogger(__name__)

# Where each catalog field lands in the graph (also checked by a unit test against FIELDS).
FIELD_MAPPING: dict[str, str] = {
    "network": "(Card)-[:ON_NETWORK {provenance}]->(Network), one edge per network per fact",
    "joining_fee_inr": "Fee {kind: joining_fee, amount_inr}",
    "annual_fee_inr": "Fee {kind: annual_fee, amount_inr}",
    "annual_fee_waiver": (
        "waiver_spend_inr / waiver_period (+ waiver_* provenance) on the card's annual_fee Fee "
        "node(s) when the card has exactly one waiver fact; otherwise its own "
        "Fee {kind: annual_fee, field: annual_fee_waiver}"
    ),
    "finance_charge_monthly_pct": "Fee {kind: finance_charge, pct, pct_period: month}",
    "late_payment_fee_slabs": "Fee {kind: late_payment_fee, slabs (JSON string)}",
    "min_amount_due": "Term {kind: minimum_amount_due, pct_of_outstanding, floor_inr, plus}",
    "interest_free_period_days": "Term {kind: interest_free_period, min_days, max_days}",
    "cash_advance_fee": "Fee {kind: cash_advance_fee, pct, min_inr}",
    "forex_markup_pct": "Fee {kind: forex_markup, pct}",
    "fuel_surcharge_waiver": "Benefit {kind: fuel_surcharge_waiver, pct, min/max_txn_inr, cap}",
    "reward_rule": "(Card)-[:HAS_REWARD_RULE]->(RewardRule)-[:APPLIES_TO]->(Category)",
    "reward_exclusion": "(Card)-[:EXCLUDES {provenance}]->(Category)",
    "reward_point_value_inr": "Term {kind: reward_point_value, value_inr}",
    "domestic_lounge_access": "Benefit {kind: domestic_lounge_access, visits, period, ...}",
    "international_lounge_access": "Benefit {kind: international_lounge_access, visits, ...}",
    "welcome_benefit": "Benefit {kind: welcome_benefit, description}",
    "milestone_benefit": "Benefit {kind: milestone_benefit, description}",
    "add_on_card_fee_inr": "Fee {kind: add_on_card_fee, amount_inr}",
    "reward_redemption_fee_inr": "Fee {kind: reward_redemption_fee, amount_inr}",
}

_GENERIC_MERCHANT_WORDS = frozenset(
    {"partner", "partners", "merchant", "merchants", "preferred", "portal", "brands", "select"}
)


def merchant_brand(name: str) -> str:
    """A merchant's brand: its name before " - " (``Swiggy - Instamart`` -> ``Swiggy``)."""
    return name.split(" - ")[0].strip()


def brand_key(name: str) -> str:
    return "".join(re.findall(r"[a-z0-9]+", name.lower()))


def rule_matches_brand(rule_merchant: str, brand: str) -> bool:
    """Same matching as the synthetic generator: whole name, or one of its words.

    An entry with a generic word names a group, not a merchant, and matches nothing (the
    generator drops it): "Amazon Pay partner merchants" earns at merchants that accept
    Amazon Pay, not at Amazon, where the card has its own rules."""
    lowered = rule_merchant.lower().replace("&", " ")
    words = set(re.findall(r"[a-z0-9]+", lowered))
    if words & _GENERIC_MERCHANT_WORDS:
        return False
    key = brand_key(brand)
    return bool(key) and (key == "".join(re.findall(r"[a-z0-9]+", lowered)) or key in words)


def _num(value: Any) -> int | float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        return int(value) if float(value).is_integer() else float(value)
    if isinstance(value, str):
        try:
            number = float(value.replace(",", "").strip())
        except ValueError:
            return None
        return int(number) if number.is_integer() else number
    return None


def _str(value: Any) -> str | None:
    return None if value is None else str(value)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _get(value: Any, key: str) -> Any:
    return value.get(key) if isinstance(value, Mapping) else None


@dataclass
class ProductGraph:
    issuers: list[dict[str, Any]] = field(default_factory=list)
    cards: list[dict[str, Any]] = field(default_factory=list)
    networks: list[dict[str, Any]] = field(default_factory=list)
    on_network: list[dict[str, Any]] = field(default_factory=list)
    categories: list[dict[str, Any]] = field(default_factory=list)
    reward_rules: list[dict[str, Any]] = field(default_factory=list)
    rule_merchants: list[dict[str, Any]] = field(default_factory=list)  # rule fact_id, merchant_id
    exclusions: list[dict[str, Any]] = field(default_factory=list)
    fees: list[dict[str, Any]] = field(default_factory=list)
    terms: list[dict[str, Any]] = field(default_factory=list)
    benefits: list[dict[str, Any]] = field(default_factory=list)
    merchants: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # facts that could not be mapped, and why


def _provenance(card_id: str, fact: Mapping[str, Any], fid: str) -> dict[str, Any]:
    source = fact.get("source") or {}
    return {
        "fact_id": fid,
        "card_id": card_id,
        "field": fact.get("field"),
        "source_id": _str(source.get("id")),
        "page": _num(source.get("page")),
        "quote": _str(source.get("quote")),
        "verified": bool(fact.get("verified", False)),
        "conditions": _str(fact.get("conditions")) or "",
        "unit": _str(fact.get("unit")) or "",
    }


def fact_ids(card_id: str, facts: Sequence[Mapping[str, Any]]) -> list[str]:
    """Content-hash ids (the H1 review item id for unedited facts), unique within the card."""
    ids: list[str] = []
    seen: Counter[str] = Counter()
    for fact in facts:
        source = fact.get("source") or {}
        try:
            extracted = ExtractedFact(
                field=str(fact.get("field")),
                value=fact.get("value"),
                unit=str(fact.get("unit") or ""),
                conditions=str(fact.get("conditions") or ""),
                quote=str(source.get("quote") or ""),
                source_id=str(source.get("id") or ""),
                page=int(source.get("page") or 0),
            )
            base = catalog_fact_id(card_id, extracted)
        except (TypeError, ValueError):
            base = f"{card_id}:{fact.get('field')}:{len(ids)}"
        seen[base] += 1
        ids.append(base if seen[base] == 1 else f"{base}#{seen[base]}")
    return ids


def build_product_graph(
    catalog: Iterable[Mapping[str, Any]], merchants: Sequence[Mapping[str, Any]] = ()
) -> ProductGraph:
    graph = ProductGraph()
    graph.categories = [{"name": c} for c in CATEGORIES]
    networks: set[str] = set()
    issuers: set[str] = set()
    for card in catalog:
        card_id = str(card["card_id"])
        issuer = str(card.get("issuer", ""))
        issuers.add(issuer)
        graph.cards.append(
            {
                "card_id": card_id,
                "name": str(card.get("name", card_id)),
                "segment": _str(card.get("segment")),
                "issuer_id": issuer,
            }
        )
        facts = list(card.get("facts") or [])
        ids = fact_ids(card_id, facts)
        waivers = [
            (f, i) for f, i in zip(facts, ids, strict=True) if f.get("field") == "annual_fee_waiver"
        ]
        annual = [f for f in facts if f.get("field") == "annual_fee_inr"]
        attach_waiver = len(waivers) == 1 and bool(annual)
        for fact, fid in zip(facts, ids, strict=True):
            name = str(fact.get("field"))
            prov = _provenance(card_id, fact, fid)
            value = fact.get("value")
            if name not in FIELDS:
                graph.skipped.append(f"{fid}: unknown field {name!r}")
            elif name == "network":
                values = value if isinstance(value, list) else [value]
                for net in (str(v).strip() for v in values if v):
                    networks.add(net)
                    graph.on_network.append({**prov, "network": net})
            elif name == "reward_rule":
                _reward_rule(graph, prov, value, merchants)
            elif name == "reward_exclusion":
                category = value if isinstance(value, str) else _get(value, "category")
                if category in CATEGORIES:
                    graph.exclusions.append({**prov, "category": category})
                else:
                    graph.skipped.append(f"{fid}: unknown category {category!r}")
            elif name == "annual_fee_waiver" and attach_waiver:
                continue  # attached to the annual_fee node(s) below
            elif name in FEE_FIELD_KIND:
                graph.fees.append(_fee(prov, name, value))
            elif name in TERM_FIELD_KIND:
                graph.terms.append(_term(prov, name, value))
            elif name in BENEFIT_FIELDS:
                graph.benefits.append(_benefit(prov, name, value))
            else:  # pragma: no cover - FIELD_MAPPING covers every field (unit-tested)
                graph.skipped.append(f"{fid}: no mapping for {name!r}")
        if attach_waiver:
            waiver, wid = waivers[0]
            wprov = _provenance(card_id, waiver, wid)
            for fee in graph.fees:
                if fee["card_id"] == card_id and fee["field"] == "annual_fee_inr":
                    fee.update(_waiver_props(waiver.get("value")))
                    fee.update({f"waiver_{k}": wprov[k] for k in _WAIVER_PROV})
    graph.issuers = [
        {"issuer_id": i, "name": ISSUER_NAMES.get(i, i), "entity_type": ISSUER_ENTITY_TYPES.get(i)}
        for i in sorted(issuers)
    ]
    graph.networks = [{"name": n} for n in sorted(networks)]
    graph.merchants = [
        {
            "merchant_id": str(m["merchant_id"]),
            "name": str(m["name"]),
            "brand": merchant_brand(str(m["name"])),
            "category": str(m["category"]),
            "mcc": _str(m.get("mcc")),
            "is_online": bool(m.get("is_online")),
            "city": _str(m.get("city")),
        }
        for m in merchants
    ]
    return graph


_WAIVER_PROV = ("fact_id", "source_id", "page", "quote", "verified", "conditions")


def _waiver_props(value: Any) -> dict[str, Any]:
    return {
        "waiver_spend_inr": _num(_get(value, "spend_inr")),
        "waiver_period": _str(_get(value, "period")),
    }


def _fee(prov: dict[str, Any], name: str, value: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        **prov,
        "kind": FEE_FIELD_KIND[name],
        "amount_inr": None,
        "pct": None,
        "pct_period": None,
        "min_inr": None,
        "waiver_spend_inr": None,
        "waiver_period": None,
        "slabs": None,
        "value": _json(value),
    }
    if name in (
        "joining_fee_inr",
        "annual_fee_inr",
        "add_on_card_fee_inr",
        "reward_redemption_fee_inr",
    ):
        row["amount_inr"] = _num(value)
    elif name == "annual_fee_waiver":
        row.update(_waiver_props(value))
    elif name == "finance_charge_monthly_pct":
        row["pct"], row["pct_period"] = _num(value), "month"
    elif name == "forex_markup_pct":
        row["pct"] = _num(value)
    elif name == "cash_advance_fee":
        row["pct"], row["min_inr"] = _num(_get(value, "pct")), _num(_get(value, "min_inr"))
    elif name == "late_payment_fee_slabs":
        row["slabs"] = _json(value)
    return row


def _term(prov: dict[str, Any], name: str, value: Any) -> dict[str, Any]:
    row: dict[str, Any] = {**prov, "kind": TERM_FIELD_KIND[name], "value": _json(value)}
    if name == "min_amount_due":
        row["pct_of_outstanding"] = _num(_get(value, "pct_of_outstanding"))
        row["floor_inr"] = _num(_get(value, "floor_inr"))
        row["plus"] = _str(_get(value, "plus"))
    elif name == "interest_free_period_days":
        row["min_days"], row["max_days"] = _num(_get(value, "min")), _num(_get(value, "max"))
    elif name == "reward_point_value_inr":
        row["value_inr"] = _num(value)
    return row


def _benefit(prov: dict[str, Any], name: str, value: Any) -> dict[str, Any]:
    row: dict[str, Any] = {**prov, "kind": name, "value": _json(value)}
    if name in ("domestic_lounge_access", "international_lounge_access"):
        row["visits"] = _num(_get(value, "visits"))
        row["period"] = _str(_get(value, "period"))
        row["spend_condition_inr"] = _num(_get(value, "spend_condition_inr"))
    elif name == "fuel_surcharge_waiver":
        for key in ("pct", "min_txn_inr", "max_txn_inr", "cap_inr"):
            row[key] = _num(_get(value, key))
        row["cap_period"] = _str(_get(value, "cap_period"))
    else:
        row["description"] = value if isinstance(value, str) else _json(value)
    return row


def _reward_rule(
    graph: ProductGraph,
    prov: dict[str, Any],
    value: Any,
    merchants: Sequence[Mapping[str, Any]],
) -> None:
    category = _get(value, "category")
    if category not in CATEGORIES:
        graph.skipped.append(f"{prov['fact_id']}: unknown reward category {category!r}")
        return
    named = [str(m) for m in (_get(value, "merchants") or []) if m]
    graph.reward_rules.append(
        {
            **prov,
            "category": category,
            "earn_type": _str(_get(value, "earn_type")),
            "rate": _num(_get(value, "rate")),
            "per_inr": _num(_get(value, "per_inr")),
            "cap": _num(_get(value, "cap")),
            "cap_unit": _str(_get(value, "cap_unit")),
            "cap_period": _str(_get(value, "cap_period")),
            "cap_group": _str(_get(value, "cap_group")),
            "merchants": named,
            "value": _json(value),
        }
    )
    matched: dict[str, None] = {}
    for merchant in merchants:
        brand = merchant_brand(str(merchant["name"]))
        if any(rule_matches_brand(n, brand) for n in named):
            matched[str(merchant["merchant_id"])] = None
    graph.rule_merchants.extend({"fact_id": prov["fact_id"], "merchant_id": mid} for mid in matched)


def counts(graph: ProductGraph) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for name in (
        "issuers",
        "cards",
        "networks",
        "on_network",
        "categories",
        "reward_rules",
        "rule_merchants",
        "exclusions",
        "fees",
        "terms",
        "benefits",
        "merchants",
    ):
        out[name] = len(getattr(graph, name))
    return dict(out)


def load_merchants(
    path: Path | None = None, *, attempts: int = 12, wait_s: float = 5.0
) -> list[dict[str, Any]]:
    """The warehouse merchants, read-only. The warehouse may be regenerating: wait and retry.

    If this process already holds the copilot's locked-down warehouse connection
    (:func:`cardpilot.retrieval.sql.get_warehouse`), DuckDB refuses a second one with another
    configuration, so the merchants are read through that shared connection instead (e.g. the
    demo API builds a routed arm after a SQL lookup opened the warehouse).
    """
    path = path or resolve_path(get_settings().sql.warehouse_path)
    keys = ("merchant_id", "name", "category", "mcc", "is_online", "city")
    query = f"SELECT {', '.join(keys)} FROM merchants ORDER BY merchant_id"
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            if not path.exists():
                raise FileNotFoundError(path)
            try:
                con = duckdb.connect(str(path), read_only=True)
            except duckdb.ConnectionException as exc:
                if "different configuration" not in str(exc):
                    raise
                from cardpilot.retrieval.sql import get_warehouse

                shared = get_warehouse(path).execute(query, timeout_s=60.0, max_rows=10_000_000)
                return [{k: row[k] for k in keys} for row in shared.rows]
            try:
                rows = con.execute(query).fetchall()
            finally:
                con.close()
            return [dict(zip(keys, row, strict=True)) for row in rows]
        except (FileNotFoundError, duckdb.Error) as exc:
            last = exc
            log.warning("warehouse not readable (%s); retry %d/%d", exc, attempt + 1, attempts)
            time.sleep(wait_s)
    raise RuntimeError(f"could not read merchants from {path}: {last}")
