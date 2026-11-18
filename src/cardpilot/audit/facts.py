"""The card facts the audit rules rely on, read from the catalog (``data/catalog/cards.yaml``).

Only two rules need card-specific facts: the late-fee slab check (``late_payment_fee_slabs``) and
the annual-fee waiver check (``annual_fee_waiver``). The other five rest on the RBI Directions,
GST law or the warehouse itself. When a fact is missing, duplicated with different values, or
not in the documented shape, the card is reported as *not checkable* for that rule: the engine
never borrows another card's value or a default.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from cardpilot.audit.model import ANOMALY_TYPES

# Words that name a spend category, looked for only in the sentences of a waiver fact's conditions
# that state an exclusion ("do not count", "excluded", ...). Exclusions without a category in the
# warehouse (cash withdrawal, balance transfer, gift cards, fees, interest) need no handling: they
# are never purchase lines. Reversals are handled by netting refunds against purchases.
_CATEGORY_WORDS: tuple[tuple[str, str], ...] = (
    (r"\b[Rr]ent\b", "rent"),
    (r"\b[Ww]allet", "wallet"),
    (r"\b[Gg]overnment\b", "government"),
    (r"\b[Ee]ducation\b", "education"),
    (r"\bEMI\b", "emi"),
    (r"\b[Ii]nsurance\b", "insurance"),
    (r"\b[Ff]uel\b", "fuel"),
    (r"\b[Jj]ewell?ery\b", "jewellery"),
    (r"\b[Uu]tilit(?:y|ies)\b", "utilities"),
)
_EXCLUSION_CUE = re.compile(
    r"not count|do not|does not|exclud|not eligible|not be considered|not included", re.IGNORECASE
)
# Waiver periods that all mean "the 12 months before the renewal (anniversary) date".
_YEAR_PERIOD = re.compile(r"anniversary|12 months|12 billing cycles|year|annum", re.IGNORECASE)


@dataclass(frozen=True)
class Slab:
    min_due_inr: Decimal
    max_due_inr: Decimal | None  # None: no upper bound
    fee_inr: Decimal


@dataclass(frozen=True)
class Waiver:
    spend_inr: Decimal
    period: str
    excluded_categories: frozenset[str]
    conditions: str


@dataclass(frozen=True)
class CardFacts:
    card_id: str
    late_fee_slabs: tuple[Slab, ...] | None
    late_fee_slabs_problem: str | None
    annual_fee_waiver: Waiver | None
    annual_fee_waiver_problem: str | None
    unverified_fields: frozenset[str]  # fields used here whose fact is not human-verified yet

    @property
    def late_fee_rule_id(self) -> str:
        return f"{self.card_id}:late_payment_fee_slabs"

    @property
    def waiver_rule_id(self) -> str:
        return f"{self.card_id}:annual_fee_waiver"

    def slab_fees(self, outstanding: Decimal) -> list[Decimal]:
        """Every fee a reasonable reading of the slab table gives for ``outstanding``.

        Slab tables print integer bounds that can leave gaps (``0-100``, ``101-500``: what about
        ₹100.50?) or overlap (``100-500``, ``500-1000``: what about ₹500?). An amount inside one
        slab gives one fee; an amount in a gap could belong to either neighbour, and an amount on
        an overlap to both, so all of those fees are returned (cardholder-favourable one first).
        """
        if self.late_fee_slabs is None:
            raise ValueError(f"{self.card_id}: no usable late_payment_fee_slabs")
        inside = [s.fee_inr for s in self.late_fee_slabs if _contains(s, outstanding)]
        if inside:
            return sorted(set(inside))
        below = [
            s
            for s in self.late_fee_slabs
            if s.max_due_inr is not None and s.max_due_inr < outstanding
        ]
        above = [s for s in self.late_fee_slabs if s.min_due_inr > outstanding]
        fees = {s.fee_inr for s in (below[-1:] + above[:1])}
        return sorted(fees)


def _contains(slab: Slab, amount: Decimal) -> bool:
    return slab.min_due_inr <= amount and (slab.max_due_inr is None or amount <= slab.max_due_inr)


def _decimal(value: Any) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"not a number: {value!r}")
    try:
        return Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"not a number: {value!r}") from exc


def parse_slabs(value: Any) -> tuple[Slab, ...]:
    """Validate a ``late_payment_fee_slabs`` value: ordered slabs, the last one open-ended."""
    if not isinstance(value, list) or not value:
        raise ValueError("expected a non-empty list of slabs")
    slabs: list[Slab] = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError(f"slab is not an object: {item!r}")
        max_raw = item.get("max_due_inr")
        slab = Slab(
            min_due_inr=_decimal(item.get("min_due_inr")),
            max_due_inr=None if max_raw is None else _decimal(max_raw),
            fee_inr=_decimal(item.get("fee_inr")),
        )
        if slab.max_due_inr is not None and slab.max_due_inr < slab.min_due_inr:
            raise ValueError(f"slab max below min: {item!r}")
        slabs.append(slab)
    for prev, cur in itertools.pairwise(slabs):
        if prev.max_due_inr is None or cur.min_due_inr < prev.min_due_inr:
            raise ValueError("slabs are not in ascending order or an open slab is not last")
    if slabs[-1].max_due_inr is not None:
        raise ValueError("the last slab has an upper bound: amounts above it are uncovered")
    return tuple(slabs)


def parse_waiver(value: Any, conditions: str) -> Waiver:
    if not isinstance(value, dict):
        raise ValueError(f"expected an object, got {value!r}")
    spend = _decimal(value.get("spend_inr"))
    if spend <= 0:
        raise ValueError(f"waiver spend must be positive, got {spend}")
    period = str(value.get("period") or "")
    if not _YEAR_PERIOD.search(period):
        raise ValueError(f"waiver period {period!r} is not a 12-month period the engine knows")
    return Waiver(spend, period, excluded_categories(conditions), conditions or "")


def excluded_categories(conditions: str) -> frozenset[str]:
    """Spend categories that a waiver fact's conditions exclude from the waiver spend."""
    sentences = re.split(r"(?<=[.;])\s+", conditions or "")
    return frozenset(
        category
        for sentence in sentences
        if _EXCLUSION_CUE.search(sentence)
        for pattern, category in _CATEGORY_WORDS
        if re.search(pattern, sentence)
    )


def _single_fact(
    facts: list[dict[str, Any]], field: str
) -> tuple[dict[str, Any] | None, str | None]:
    matches = [f for f in facts if f.get("field") == field]
    if not matches:
        return None, f"the catalog has no {field} fact for this card"
    values = {repr(m.get("value")) for m in matches}
    if len(values) > 1:
        return None, f"the catalog has {len(matches)} conflicting {field} facts for this card"
    return matches[0], None


def card_facts(entry: Mapping[str, Any]) -> CardFacts:
    card_id = str(entry["card_id"])
    facts: list[dict[str, Any]] = list(entry.get("facts") or [])
    unverified: set[str] = set()

    slabs: tuple[Slab, ...] | None = None
    slab_fact, slabs_problem = _single_fact(facts, "late_payment_fee_slabs")
    if slab_fact is not None:
        try:
            slabs = parse_slabs(slab_fact.get("value"))
        except ValueError as exc:
            slabs_problem = f"late_payment_fee_slabs is unusable: {exc}"
        if not slab_fact.get("verified", False):
            unverified.add("late_payment_fee_slabs")

    waiver: Waiver | None = None
    waiver_fact, waiver_problem = _single_fact(facts, "annual_fee_waiver")
    if waiver_fact is not None:
        try:
            waiver = parse_waiver(
                waiver_fact.get("value"), str(waiver_fact.get("conditions") or "")
            )
        except ValueError as exc:
            waiver_problem = f"annual_fee_waiver is unusable: {exc}"
        if not waiver_fact.get("verified", False):
            unverified.add("annual_fee_waiver")

    return CardFacts(card_id, slabs, slabs_problem, waiver, waiver_problem, frozenset(unverified))


def load_card_facts(catalog: Iterable[Mapping[str, Any]]) -> dict[str, CardFacts]:
    return {str(entry["card_id"]): card_facts(entry) for entry in catalog}


def coverage(facts: Mapping[str, CardFacts]) -> list[dict[str, Any]]:
    """Card × anomaly type: whether the engine can check it, and on which fact it relies."""
    rows: list[dict[str, Any]] = []
    for card_id, cf in sorted(facts.items()):
        for anomaly_type in ANOMALY_TYPES:
            checkable, reason, rule_id = True, "", "generic"
            if anomaly_type == "wrong_late_fee_slab":
                rule_id = cf.late_fee_rule_id
                if cf.late_fee_slabs is None:
                    checkable, reason = False, cf.late_fee_slabs_problem or ""
            elif anomaly_type == "annual_fee_despite_waiver":
                rule_id = cf.waiver_rule_id
                if cf.annual_fee_waiver is None:
                    checkable, reason = False, cf.annual_fee_waiver_problem or ""
            field = rule_id.split(":", 1)[1] if ":" in rule_id else ""
            rows.append(
                {
                    "card_id": card_id,
                    "anomaly_type": anomaly_type,
                    "checkable": checkable,
                    "rule_id": rule_id,
                    "fact_verified": bool(field)
                    and checkable
                    and field not in cf.unverified_fields,
                    "reason": reason,
                }
            )
    return rows
