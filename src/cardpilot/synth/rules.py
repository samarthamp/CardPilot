"""Billing semantics: the catalog facts read as typed card rules, plus the money arithmetic.

The generator (``statements.py``) and the rule checks (``checks.py``) share these definitions,
so "what the card's fee schedule says" has exactly one reading. Everything else (which lines a
statement carries, balances, cap usage) is computed separately on each side.

All money is integer paise. Rates are exact ``Fraction`` values parsed from the catalog.

Catalog values are LLM-extracted and may be malformed, missing or conflicting. Parsing never
raises: a fact that fails validation is skipped, conflicts are resolved deterministically, and
missing required facts fall back to the same issuer's value for another card, then to a
documented default. Every such decision becomes an ``Assumption``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Literal

from cardpilot.catalog.schema import CATEGORIES, TargetCard

# ---------------------------------------------------------------------------------------------
# Money

GST_PCT = Fraction(18)
FUEL_SURCHARGE_PCT = Fraction(1)
LATE_FEE_GRACE_DAYS = 3  # RBI 2025 Directions ¶23(5): no late fee if paid within 3 days of due


def round_half_up(value: Fraction) -> int:
    """Round to the nearest integer, halves away from zero (how every paise amount is rounded)."""
    magnitude, remainder = divmod(abs(value.numerator), value.denominator)
    if 2 * remainder >= value.denominator:
        magnitude += 1
    return magnitude if value >= 0 else -magnitude


def pct_of(amount_paise: int, pct: Fraction) -> int:
    return round_half_up(Fraction(amount_paise) * pct / 100)


def gst_on(fee_paise: int) -> int:
    """Rule 6: GST is exactly 18% of the fee, interest or markup line it belongs to."""
    return pct_of(fee_paise, GST_PCT)


def fuel_surcharge(amount_paise: int) -> int:
    """Rule 9: the 1% surcharge on a fuel purchase."""
    return pct_of(amount_paise, FUEL_SURCHARGE_PCT)


def paise(value: Fraction | int | float | Decimal) -> int:
    """Rupees to paise, rounded half up."""
    return round_half_up(Fraction(value) * 100)


def add_years(day: date, years: int) -> date:
    """Same calendar day ``years`` later; 29 Feb maps to 28 Feb in a non-leap year."""
    try:
        return day.replace(year=day.year + years)
    except ValueError:
        return day.replace(year=day.year + years, day=28)


def add_months(day: date, months: int) -> date:
    """The date ``months`` later on the same day of month (callers use days 1-28 only)."""
    index = day.year * 12 + day.month - 1 + months
    return date(index // 12, index % 12 + 1, day.day)


# ---------------------------------------------------------------------------------------------
# Statement line vocabulary (a shared contract with the warehouse schema)

LINE_TYPES: tuple[str, ...] = (
    "purchase",
    "refund",
    "payment",
    "joining_fee",
    "annual_fee",
    "late_fee",
    "finance_charge",
    "forex_markup",
    "fuel_surcharge",
    "fuel_surcharge_waiver",
    "cash_advance_fee",
    "gst",
    "cashback",
)
# statements.fees_inr sums these; interest_inr sums finance_charge; gst_inr sums gst.
FEE_LINE_TYPES = frozenset(
    {"joining_fee", "annual_fee", "late_fee", "forex_markup", "fuel_surcharge", "cash_advance_fee"}
)
# Lines that carry an 18% GST line (rule 6). The fuel surcharge is a pass-through levy: no GST.
GST_BEARING_LINE_TYPES = frozenset(
    {"joining_fee", "annual_fee", "late_fee", "finance_charge", "forex_markup", "cash_advance_fee"}
)
# statements.credits_inr sums these (as positive amounts); payments_inr sums payment lines.
CREDIT_LINE_TYPES = frozenset({"refund", "cashback", "fuel_surcharge_waiver"})
# Lines that move the interest-bearing principal (rule 5); everything else is a charge.
PRINCIPAL_DEBIT_TYPES = frozenset({"purchase"})
PRINCIPAL_CREDIT_TYPES = frozenset({"refund", "cashback", "payment"})

ANOMALY_TYPES: tuple[str, ...] = (
    "duplicate_charge",
    "late_fee_despite_on_time_payment",
    "wrong_late_fee_slab",
    "forex_markup_on_domestic",
    "annual_fee_despite_waiver",
    "interest_despite_full_payment",
    "wrong_gst_on_fee",
)

# ---------------------------------------------------------------------------------------------
# Assumptions


AssumptionKind = Literal[
    "fallback_issuer",  # a missing required fact copied from another card of the same issuer
    "default",  # a missing required fact filled with a documented default
    "conflict_choice",  # several facts for one field; which one was used and why
    "malformed_skipped",  # a fact that failed validation and was ignored
    "interpretation",  # how a free-text or ambiguous value was read
    "simplification",  # a generator-wide modelling simplification
]


@dataclass(frozen=True)
class Assumption:
    card_id: str  # "*" for generator-wide assumptions
    field: str
    kind: AssumptionKind
    value: str
    detail: str


# ---------------------------------------------------------------------------------------------
# Typed rules


@dataclass(frozen=True)
class LateFeeSlab:
    min_paise: int
    max_paise: int | None  # inclusive; None = no upper bound
    fee_paise: int


CapKind = Literal["spend", "earned"]
CapPeriod = Literal["cycle", "calendar_month", "quarter", "card_year"]


@dataclass(frozen=True)
class RewardRule:
    index: int  # position among the card's usable rules (stable, for cap bookkeeping)
    category: str
    merchants: tuple[str, ...]  # matchable merchant names from the fact (empty = category rule)
    earn_type: Literal["points", "cashback", "miles"]
    rate: Fraction  # percent for cashback, units per ``per_inr`` rupees for points and miles
    per_inr: int | None  # None for cashback
    cap_kind: CapKind | None
    cap_value: int  # paise of spend (spend caps), paise of cashback or reward units (earned caps)
    cap_period: CapPeriod
    # Rules of one card with the same cap_group share one cap (one running total per period);
    # None = the rule has its own cap. Parsing clears it when the group's caps disagree.
    cap_group: str | None = None
    _match_keys: tuple[tuple[str, frozenset[str]], ...] = field(default=(), repr=False)

    @property
    def is_cashback(self) -> bool:
        return self.earn_type == "cashback"

    def matches_brand(self, brand: str) -> bool:
        return any(brand == compact or brand in words for compact, words in self._match_keys)


@dataclass(frozen=True)
class FuelWaiver:
    pct: Fraction
    min_txn_paise: int | None
    max_txn_paise: int | None
    cap_paise: int | None  # per statement cycle


@dataclass(frozen=True)
class CardRules:
    card_id: str
    name: str
    issuer: str
    segment: str
    joining_fee_paise: int
    annual_fee_paise: int
    waiver_spend_paise: int | None  # None: no spend-based waiver
    waiver_excluded_categories: frozenset[str]
    finance_charge_monthly_pct: Fraction
    late_fee_slabs: tuple[LateFeeSlab, ...]
    mad_pct: Fraction
    mad_floor_paise: int
    interest_free_days_max: int
    forex_markup_pct: Fraction
    fuel_waiver: FuelWaiver | None
    reward_rules: tuple[RewardRule, ...]
    reward_exclusions: frozenset[str]

    # -- rule 1
    @property
    def payment_due_days(self) -> int:
        return min(25, max(15, self.interest_free_days_max - 30))

    # -- rule 3
    def minimum_due(self, total_due_paise: int, charges_paise: int) -> int:
        """MAD = the statement's own fees, interest and GST in full, plus ``mad_pct`` of the
        rest of the total due rounded up to the rupee; at least the floor, at most the total."""
        if total_due_paise <= 0:
            return 0
        rest = max(0, total_due_paise - charges_paise)
        share = math.ceil(Fraction(rest) * self.mad_pct / 100 / 100) * 100
        return min(total_due_paise, max(self.mad_floor_paise, charges_paise + share))

    # -- rule 4
    def late_fee_for(self, outstanding_paise: int) -> int:
        """The slab fee for an amount outstanding after the due date. Slabs are read in order of
        ``min_due_inr``; an amount belongs to the first slab whose ``max_due_inr`` (inclusive)
        is at least the amount, or that has no maximum."""
        if outstanding_paise <= 0:
            return 0
        for slab in self.late_fee_slabs:
            if slab.max_paise is None or outstanding_paise <= slab.max_paise:
                return slab.fee_paise
        return self.late_fee_slabs[-1].fee_paise

    # -- rule 5
    def finance_charge(self, sum_daily_principal_paise: int, days: int) -> int:
        """Average daily (interest-bearing) balance × the monthly rate."""
        if days <= 0 or sum_daily_principal_paise <= 0:
            return 0
        return round_half_up(
            Fraction(sum_daily_principal_paise) * self.finance_charge_monthly_pct / (100 * days)
        )

    # -- rule 7
    def waiver_met(self, spend_paise: int) -> bool:
        return self.waiver_spend_paise is not None and spend_paise >= self.waiver_spend_paise

    def counts_for_waiver(self, category: str) -> bool:
        return category not in self.waiver_excluded_categories

    # -- rule 8
    def forex_markup(self, amount_paise: int) -> int:
        return pct_of(amount_paise, self.forex_markup_pct)

    # -- rule 9
    def fuel_waiver_amount(self, amount_paise: int, surcharge_paise: int, used: int) -> int:
        """The waiver credit (positive paise) for one fuel purchase, given the cycle's waiver so
        far. Zero outside the card's transaction-size range or once the cycle cap is used up."""
        waiver = self.fuel_waiver
        if waiver is None:
            return 0
        if waiver.min_txn_paise is not None and amount_paise < waiver.min_txn_paise:
            return 0
        if waiver.max_txn_paise is not None and amount_paise > waiver.max_txn_paise:
            return 0
        amount = min(surcharge_paise, pct_of(amount_paise, waiver.pct))
        if waiver.cap_paise is not None:
            amount = min(amount, max(0, waiver.cap_paise - used))
        return max(0, amount)

    # -- rule 10
    def reward_rule_for(self, brand: str, category: str) -> RewardRule | None:
        """Which rule earns on a purchase: a rule naming the merchant (even over an exclusion),
        else nothing if the category is excluded, else the category's rule, else ``all_other``."""
        named = [r for r in self.reward_rules if r.merchants and r.matches_brand(brand)]
        if named:
            named.sort(key=lambda r: (r.category != category, r.rate, r.index))
            return named[0]
        if category in self.reward_exclusions:
            return None
        for wanted in (category, "all_other"):
            for rule in self.reward_rules:
                if not rule.merchants and rule.category == wanted:
                    return rule
        return None


def raw_earn(rule: RewardRule, amount_paise: int) -> int:
    """Cashback in paise (rounded down) or whole reward units, before any cap."""
    if amount_paise <= 0:
        return 0
    if rule.is_cashback:
        return math.floor(Fraction(amount_paise) * rule.rate / 100)
    per = (rule.per_inr or 100) * 100
    return math.floor((amount_paise // per) * rule.rate)


def apply_rule(rule: RewardRule, amount_paise: int, used: int) -> tuple[int, int]:
    """(earned, cap usage after) for one purchase, given the cap already used in its period
    (by the rule itself, or by every rule of its ``cap_group`` when it shares a cap)."""
    if rule.cap_kind == "spend":
        eligible = max(0, min(amount_paise, rule.cap_value - used))
        return raw_earn(rule, eligible), used + eligible
    earned = raw_earn(rule, amount_paise)
    if rule.cap_kind == "earned":
        earned = max(0, min(earned, rule.cap_value - used))
        return earned, used + earned
    return earned, used


def cap_period_key(
    rule: RewardRule, statement_index: int, txn_day: date, opened_on: date
) -> tuple[int, int]:
    """The cap bucket a purchase falls in. ``statement_index`` counts the card's statements
    from 0; quarters are blocks of three statements; card years start on ``opened_on``."""
    if rule.cap_period == "calendar_month":
        return (txn_day.year, txn_day.month)
    if rule.cap_period == "quarter":
        return (0, statement_index // 3)
    if rule.cap_period == "card_year":
        years = txn_day.year - opened_on.year
        if add_years(opened_on, years) > txn_day:
            years -= 1
        return (1, years)
    return (2, statement_index)


# ---------------------------------------------------------------------------------------------
# Parsing


class FactError(ValueError):
    """A fact value that does not fit its field's shape."""


_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def _num(value: Any, *, what: str = "value") -> Fraction:
    if isinstance(value, bool) or value is None:
        raise FactError(f"{what} is {value!r}, not a number")
    if isinstance(value, int | float):
        if isinstance(value, float) and not math.isfinite(value):
            raise FactError(f"{what} is not finite")
        return Fraction(Decimal(str(value)))
    if isinstance(value, str):
        cleaned = value.replace(",", "").replace("₹", "").replace("%", "").strip()
        match = _NUMBER.fullmatch(cleaned) or _NUMBER.search(cleaned)
        if match is None:
            raise FactError(f"{what} {value!r} has no number")
        try:
            return Fraction(Decimal(match.group(0)))
        except InvalidOperation as error:  # pragma: no cover - regex guarantees a number
            raise FactError(f"{what} {value!r}") from error
    raise FactError(f"{what} has type {type(value).__name__}")


def _opt_num(value: Any, *, what: str) -> Fraction | None:
    return None if value is None else _num(value, what=what)


def _mapping(value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise FactError(f"expected an object, got {type(value).__name__}")
    return value


def _nonneg(value: Fraction, what: str, upper: Fraction | None = None) -> Fraction:
    if value < 0 or (upper is not None and value > upper):
        raise FactError(f"{what} {value} out of range")
    return value


def _parse_fee(value: Any) -> int:
    return paise(_nonneg(_num(value), "fee"))


def _parse_pct(upper: int) -> Callable[[Any], Fraction]:
    def parse(value: Any) -> Fraction:
        return _nonneg(_num(value), "percent", Fraction(upper))

    return parse


def _parse_waiver(value: Any) -> int:
    spend = _num(_mapping(value).get("spend_inr"), what="spend_inr")
    if spend <= 0:
        raise FactError("spend_inr must be positive")
    return paise(spend)


def _parse_slabs(value: Any) -> tuple[LateFeeSlab, ...]:
    if not isinstance(value, list) or not value:
        raise FactError("expected a non-empty list of slabs")
    slabs = []
    for item in value:
        row = _mapping(item)
        low = _nonneg(_num(row.get("min_due_inr", 0) or 0, what="min_due_inr"), "min_due_inr")
        high = _opt_num(row.get("max_due_inr"), what="max_due_inr")
        fee = _nonneg(_num(row.get("fee_inr"), what="fee_inr"), "fee_inr")
        slabs.append(LateFeeSlab(paise(low), None if high is None else paise(high), paise(fee)))
    slabs.sort(key=lambda s: (s.min_paise, s.max_paise is None, s.max_paise or 0))
    return tuple(slabs)


def _parse_mad(value: Any) -> tuple[Fraction, int]:
    row = _mapping(value)
    pct = _opt_num(row.get("pct_of_outstanding"), what="pct_of_outstanding")
    floor = _opt_num(row.get("floor_inr"), what="floor_inr")
    if pct is None:
        raise FactError("pct_of_outstanding is missing")
    _nonneg(pct, "pct_of_outstanding", Fraction(100))
    return pct, paise(_nonneg(floor or Fraction(0), "floor_inr"))


def _parse_ifp(value: Any) -> int:
    top = (
        _num(_mapping(value).get("max"), what="max") if isinstance(value, Mapping) else _num(value)
    )
    if not 30 <= top <= 120:
        raise FactError(f"interest-free maximum {top} days is implausible")
    return int(top)


def _parse_fuel(value: Any) -> FuelWaiver:
    row = _mapping(value)
    pct = _nonneg(_num(row.get("pct", 1) if row.get("pct") is not None else 1), "pct", Fraction(5))
    low = _opt_num(row.get("min_txn_inr"), what="min_txn_inr")
    high = _opt_num(row.get("max_txn_inr"), what="max_txn_inr")
    cap = _opt_num(row.get("cap_inr"), what="cap_inr")
    return FuelWaiver(
        pct=pct,
        min_txn_paise=None if low is None else paise(low),
        max_txn_paise=None if high is None else paise(high),
        cap_paise=None if cap is None else paise(cap),
    )


def _parse_exclusion(value: Any) -> tuple[str, ...]:
    """One category per fact by contract; a list of categories is accepted too."""
    items = value if isinstance(value, list) else [value]
    out = []
    for item in items:
        name = item.get("category") if isinstance(item, Mapping) else item
        if not isinstance(name, str) or name.strip() not in CATEGORIES:
            raise FactError(f"{name!r} is not a known category")
        out.append(name.strip())
    if not out:
        raise FactError("no category")
    return tuple(out)


_GENERIC_MERCHANT_WORDS = frozenset(
    {"partner", "partners", "merchant", "merchants", "preferred", "portal", "brands", "select"}
)
_NEGATION = re.compile(
    r"do(?:es)? not count|don't count|not be (?:counted|considered)|exclud|not eligible", re.I
)
_WAIVER_KEYWORDS: tuple[tuple[str, str], ...] = (
    (r"\bemis?\b", "emi"),
    (r"\brent(?:al)?\b", "rent"),
    (r"\bgovernment\b", "government"),
    (r"\beducation(?:al)?\b", "education"),
    (r"\bwallet", "wallet"),
    (r"\bfuel\b", "fuel"),
    (r"\binsurance\b", "insurance"),
    (r"\butilit", "utilities"),
    (r"\bjewell?ery\b", "jewellery"),
    (r"\btelecom\b", "telecom"),
)


def merchant_match_key(name: str) -> tuple[str, frozenset[str]]:
    lowered = name.lower().replace("&", " ")
    words = frozenset(re.findall(r"[a-z0-9]+", lowered))
    return "".join(re.findall(r"[a-z0-9]+", lowered)), words


def brand_key(name: str) -> str:
    """How a merchant brand is written for reward matching (lowercase letters and digits)."""
    return "".join(re.findall(r"[a-z0-9]+", name.lower()))


def merchant_brand(merchant_name: str) -> str:
    """A merchant's reward-matching brand: the part of its name before " - " ("Swiggy -
    Instamart" is Swiggy), as a ``brand_key``. Computable from ``merchants.name`` alone.

    A reward rule naming merchants matches when the brand equals a named merchant's
    ``brand_key`` or is one of its words ("Amazon.in" names Amazon)."""
    return brand_key(merchant_name.split(" - ")[0])


@dataclass
class _Candidate:
    value: Any
    source_id: str
    conditions: str
    position: int


@dataclass
class _CardFacts:
    card: TargetCard
    by_field: dict[str, list[_Candidate]] = field(default_factory=dict)


_SCALAR_PARSERS: dict[str, Callable[[Any], Any]] = {
    "joining_fee_inr": _parse_fee,
    "annual_fee_inr": _parse_fee,
    "annual_fee_waiver": _parse_waiver,
    "finance_charge_monthly_pct": _parse_pct(10),
    "late_payment_fee_slabs": _parse_slabs,
    "min_amount_due": _parse_mad,
    "interest_free_period_days": _parse_ifp,
    "forex_markup_pct": _parse_pct(10),
    "fuel_surcharge_waiver": _parse_fuel,
    "reward_point_value_inr": lambda v: _nonneg(_num(v), "point value", Fraction(100)),
}

# Required facts: missing -> same issuer's value for another card -> this default.
_DEFAULT_SLABS = (
    LateFeeSlab(0, 50000, 0),
    LateFeeSlab(50100, 500000, 50000),
    LateFeeSlab(500100, 1000000, 75000),
    LateFeeSlab(1000100, None, 100000),
)
_REQUIRED_DEFAULTS: dict[str, tuple[Any, str]] = {
    "joining_fee_inr": (0, "0 (no joining fee)"),
    "annual_fee_inr": (0, "0 (no annual fee)"),
    "finance_charge_monthly_pct": (Fraction(375, 100), "3.75% a month, the common Indian rate"),
    "late_payment_fee_slabs": (
        _DEFAULT_SLABS,
        "0 up to ₹500, ₹500 to ₹5,000, ₹750 to ₹10,000, ₹1,000 above",
    ),
    "min_amount_due": ((Fraction(5), 0), "5% of the outstanding, no floor"),
    "interest_free_period_days": (50, "50 days maximum (payment due 20 days after statement)"),
    "forex_markup_pct": (Fraction(35, 10), "3.5%, the common Indian markup"),
    "fuel_surcharge_waiver": (None, "no waiver: the 1% surcharge always stands"),
}


def _describe(value: Any) -> str:
    if isinstance(value, Fraction):
        return str(Decimal(value.numerator) / Decimal(value.denominator))
    if isinstance(value, tuple) and value and isinstance(value[0], LateFeeSlab):
        return "; ".join(
            f"{s.min_paise / 100:g}-{'∞' if s.max_paise is None else f'{s.max_paise / 100:g}'}"
            f": {s.fee_paise / 100:g}"
            for s in value
        )
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], Fraction):
        return f"{_describe(value[0])}% floor ₹{value[1] / 100:g}"
    if isinstance(value, FuelWaiver):
        bounds = {
            "min_txn_inr": value.min_txn_paise,
            "max_txn_inr": value.max_txn_paise,
            "cap_inr": value.cap_paise,
        }
        text = ", ".join(
            f"{k}={'none' if v is None else f'{v / 100:g}'}" for k, v in bounds.items()
        )
        return f"pct={_describe(value.pct)}, {text}"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return str(value)


class _Recorder:
    def __init__(self) -> None:
        self.items: list[Assumption] = []

    def add(
        self, card_id: str, field_name: str, kind: AssumptionKind, value: Any, detail: str
    ) -> None:
        self.items.append(Assumption(card_id, field_name, kind, _describe(value), detail))


def _parsed_candidates(
    facts: _CardFacts, field_name: str, recorder: _Recorder
) -> list[tuple[Any, _Candidate]]:
    parser = _SCALAR_PARSERS[field_name]
    good = []
    for candidate in facts.by_field.get(field_name, []):
        try:
            good.append((parser(candidate.value), candidate))
        except FactError as error:
            recorder.add(
                facts.card.card_id,
                field_name,
                "malformed_skipped",
                repr(candidate.value)[:200],
                f"fact from {candidate.source_id} ignored: {error}",
            )
    return good


def _choose(
    facts: _CardFacts, field_name: str, recorder: _Recorder
) -> tuple[Any, _Candidate] | None:
    """One value per field. Disagreeing facts: prefer a card-specific source document (its id
    starts with the card id) over an issuer-wide one, then the first in catalog order."""
    good = _parsed_candidates(facts, field_name, recorder)
    if not good:
        return None
    distinct = {repr(value) for value, _ in good}
    if len(distinct) == 1:
        return good[0]
    card_id = facts.card.card_id
    ranked = sorted(good, key=lambda vc: (not vc[1].source_id.startswith(card_id), vc[1].position))
    chosen = ranked[0]
    others = ", ".join(f"{_describe(v)} ({c.source_id})" for v, c in good if c is not chosen[1])
    recorder.add(
        card_id,
        field_name,
        "conflict_choice",
        chosen[0],
        f"{len(good)} facts disagree; used the one from {chosen[1].source_id} "
        f"(card-specific source first, then catalog order); not used: {others}",
    )
    return chosen


def _parse_cap(
    card_id: str,
    raw: Mapping[str, Any],
    earn_type: str,
    point_value: Fraction | None,
    recorder: _Recorder,
) -> tuple[CapKind | None, int, CapPeriod]:
    cap = _opt_num(raw.get("cap"), what="cap")
    unit = str(raw.get("cap_unit") or "").lower()
    period_text = str(raw.get("cap_period") or "").lower()
    if cap is None or cap <= 0:
        return None, 0, "cycle"
    label = f"{raw.get('category')} {raw.get('merchants') or ''}".strip()
    if "quarter" in period_text:
        period: CapPeriod = "quarter"
    elif "calendar month" in period_text:
        period = "calendar_month"
    elif any(word in period_text for word in ("cycle", "statement", "billing")):
        period = "cycle"
    elif "month" in period_text:
        period = "calendar_month"
        recorder.add(
            card_id,
            "reward_rule",
            "interpretation",
            period_text,
            f"{label}: cap period 'month' read as a calendar month",
        )
    elif any(word in period_text for word in ("year", "annum", "anniversary")):
        period = "card_year"
    else:
        period = "cycle"
        recorder.add(
            card_id,
            "reward_rule",
            "interpretation",
            period_text or "none",
            f"{label}: unknown or missing cap period read as one statement cycle",
        )
    if "spend" in unit:
        return "spend", paise(cap), period
    if earn_type == "cashback":
        if unit and not any(token in unit for token in ("inr", "rs", "₹", "rupee")):
            value = point_value if point_value is not None else Fraction(1)
            recorder.add(
                card_id,
                "reward_rule",
                "interpretation",
                f"{cap} {unit}",
                f"{label}: cashback cap in '{unit}' converted to rupees at "
                f"₹{_describe(value)} per unit"
                + ("" if point_value is not None else " (no reward_point_value_inr; 1:1)"),
            )
            return "earned", paise(cap * value), period
        return "earned", paise(cap), period
    if any(token in unit for token in ("inr", "rs", "₹", "rupee")):
        value = point_value if point_value is not None else Fraction(1)
        recorder.add(
            card_id,
            "reward_rule",
            "interpretation",
            f"{cap} {unit}",
            f"{label}: points cap stated in rupees converted to points at "
            f"₹{_describe(value)} per point",
        )
        return "earned", math.floor(cap / value), period
    return "earned", math.floor(cap), period


def _parse_cap_group(
    card_id: str, raw: Mapping[str, Any], cap_kind: CapKind | None, recorder: _Recorder
) -> str | None:
    """The rule's shared-cap group name, or None. A group without a cap of its own is ignored."""
    value = raw.get("cap_group")
    if value is None:
        return None
    label = f"{raw.get('category')} {raw.get('merchants') or ''}".strip()
    if not isinstance(value, str) or not value.strip():
        recorder.add(
            card_id,
            "reward_rule",
            "malformed_skipped",
            repr(value)[:200],
            f"{label}: cap_group is not a non-empty string; the rule keeps its own cap",
        )
        return None
    if cap_kind is None:
        recorder.add(
            card_id,
            "reward_rule",
            "interpretation",
            value.strip(),
            f"{label}: cap_group on a rule without a cap; ignored (the rule is uncapped)",
        )
        return None
    return value.strip()


_PERIOD_WORDS: dict[CapPeriod, str] = {
    "cycle": "statement cycle",
    "calendar_month": "calendar month",
    "quarter": "quarter (three statements)",
    "card_year": "card year",
}


def _rule_label(rule: RewardRule) -> str:
    return f"{rule.category} {list(rule.merchants)}" if rule.merchants else rule.category


def _cap_signature(rule: RewardRule) -> tuple[Any, ...]:
    """What members of one cap group must agree on: an earned cap also needs one earn type,
    since cashback caps count paise and points or miles caps count reward units."""
    unit = rule.earn_type if rule.cap_kind == "earned" else None
    return rule.cap_kind, rule.cap_value, rule.cap_period, unit


def _check_cap_groups(
    card_id: str, rules: tuple[RewardRule, ...], recorder: _Recorder
) -> tuple[RewardRule, ...]:
    """Keep a cap group only when every member has the same cap kind, value and period (and,
    for an earned cap, earn type); otherwise its members fall back to their own caps."""
    members: dict[str, list[RewardRule]] = {}
    for rule in rules:
        if rule.cap_group is not None:
            members.setdefault(rule.cap_group, []).append(rule)
    broken: set[str] = set()
    for group, grouped in members.items():
        names = ", ".join(_rule_label(r) for r in grouped)
        signatures = {_cap_signature(r) for r in grouped}
        if len(signatures) > 1:
            broken.add(group)
            seen = "; ".join(
                f"{_rule_label(r)}: {r.cap_kind} {r.cap_value} per {r.cap_period} ({r.earn_type})"
                for r in grouped
            )
            recorder.add(
                card_id,
                "reward_rule",
                "conflict_choice",
                group,
                f"cap group {group} members disagree on the cap ({seen}); each rule keeps "
                "its own cap instead",
            )
        elif len(grouped) > 1:
            first = grouped[0]
            if first.cap_kind == "spend":
                amount = f"₹{Decimal(first.cap_value) / 100:,} of eligible spend"
            elif first.is_cashback:
                amount = f"₹{Decimal(first.cap_value) / 100:,} of cashback"
            else:
                amount = f"{first.cap_value} {first.earn_type}"
            recorder.add(
                card_id,
                "reward_rule",
                "interpretation",
                group,
                f"{names} share one cap of {amount} per {_PERIOD_WORDS[first.cap_period]}: "
                "one running total for the group, filled in transaction order",
            )
    if not broken:
        return rules
    return tuple(replace(r, cap_group=None) if r.cap_group in broken else r for r in rules)


def _parse_rewards(
    facts: _CardFacts, point_value: Fraction | None, recorder: _Recorder
) -> tuple[tuple[RewardRule, ...], frozenset[str]]:
    card_id = facts.card.card_id
    exclusions: set[str] = set()
    for candidate in facts.by_field.get("reward_exclusion", []):
        try:
            exclusions.update(_parse_exclusion(candidate.value))
        except FactError as error:
            recorder.add(
                card_id,
                "reward_exclusion",
                "malformed_skipped",
                repr(candidate.value)[:200],
                f"from {candidate.source_id}: {error}",
            )

    parsed: list[tuple[RewardRule, _Candidate]] = []
    for candidate in facts.by_field.get("reward_rule", []):
        try:
            raw = _mapping(candidate.value)
            category = raw.get("category")
            if category not in CATEGORIES:
                raise FactError(f"category {category!r} is not in CATEGORIES")
            earn_type = raw.get("earn_type")
            if earn_type not in ("points", "cashback", "miles"):
                raise FactError(f"earn_type {earn_type!r}")
            rate = _num(raw.get("rate"), what="rate")
            if rate <= 0 or (earn_type == "cashback" and rate > 50):
                raise FactError(f"rate {rate} out of range")
            per = _opt_num(raw.get("per_inr"), what="per_inr")
            if earn_type == "cashback":
                per_inr = None
            elif per is None or per <= 0:
                per_inr = 100
                recorder.add(
                    card_id,
                    "reward_rule",
                    "interpretation",
                    "per_inr=100",
                    f"{category}: points rule without per_inr read as per ₹100",
                )
            else:
                per_inr = int(per)
            merchants_raw = raw.get("merchants") or []
            if not isinstance(merchants_raw, list):
                merchants_raw = [merchants_raw]
            names = [str(m) for m in merchants_raw if str(m).strip()]
            usable = [n for n in names if not (merchant_match_key(n)[1] & _GENERIC_MERCHANT_WORDS)]
            if category == "partner_merchant" and not names:
                recorder.add(
                    card_id,
                    "reward_rule",
                    "interpretation",
                    "partner_merchant",
                    f"partner_merchant rule at {_describe(rate)} names no merchant; "
                    "unused (no merchant is categorised partner_merchant)",
                )
                continue
            if names and not usable:
                recorder.add(
                    card_id,
                    "reward_rule",
                    "interpretation",
                    ", ".join(names),
                    f"{category} rule at {_describe(rate)} names no specific merchant; "
                    "unused (it never applies)",
                )
                continue
            if len(usable) < len(names):
                recorder.add(
                    card_id,
                    "reward_rule",
                    "interpretation",
                    ", ".join(names),
                    f"{category}: generic merchant entries dropped, kept {', '.join(usable)}",
                )
            cap_kind, cap_value, cap_period = _parse_cap(
                card_id, raw, earn_type, point_value, recorder
            )
            cap_group = _parse_cap_group(card_id, raw, cap_kind, recorder)
        except FactError as error:
            recorder.add(
                card_id,
                "reward_rule",
                "malformed_skipped",
                repr(candidate.value)[:200],
                f"from {candidate.source_id}: {error}",
            )
            continue
        rule = RewardRule(
            index=0,
            category=category,
            merchants=tuple(usable),
            earn_type=earn_type,
            rate=rate,
            per_inr=per_inr,
            cap_kind=cap_kind,
            cap_value=cap_value,
            cap_period=cap_period,
            cap_group=cap_group,
            _match_keys=tuple(merchant_match_key(n) for n in usable),
        )
        parsed.append((rule, candidate))

    # One rule per (category, merchant set): conflicting facts keep the lowest rate, the
    # reading that holds for a default customer (e.g. 3% for non-Prime over 5% for Prime).
    groups: dict[tuple[str, frozenset[str]], list[tuple[RewardRule, _Candidate]]] = {}
    for rule, candidate in parsed:
        key = (rule.category, frozenset(k for k, _ in rule._match_keys))
        groups.setdefault(key, []).append((rule, candidate))
    chosen: list[RewardRule] = []
    for (category, _), members in groups.items():
        members.sort(key=lambda rc: (rc[0].rate, rc[1].position))
        keep = members[0][0]
        if len(members) > 1:
            dropped = "; ".join(
                f"{_describe(r.rate)} ({c.conditions[:80]})" for r, c in members[1:]
            )
            recorder.add(
                card_id,
                "reward_rule",
                "conflict_choice",
                f"{category} {list(keep.merchants)} rate {_describe(keep.rate)}",
                f"{len(members)} rules for the same category and merchants; kept the "
                f"lowest rate (default-customer reading); dropped: {dropped}",
            )
        chosen.append(keep)
    final = _check_cap_groups(
        card_id, tuple(replace(rule, index=i) for i, rule in enumerate(chosen)), recorder
    )
    for rule in final:
        if not rule.merchants and rule.category in exclusions and rule.category != "all_other":
            recorder.add(
                card_id,
                "reward_rule",
                "conflict_choice",
                rule.category,
                f"{rule.category} has both an earning rule and an exclusion; the exclusion wins",
            )
    return final, frozenset(exclusions)


def _waiver_exclusions(conditions: str) -> frozenset[str]:
    if not _NEGATION.search(conditions):
        return frozenset()
    return frozenset(
        cat for pattern, cat in _WAIVER_KEYWORDS if re.search(pattern, conditions, re.I)
    )


def _group_facts(
    catalog: Iterable[Mapping[str, Any]], cards: list[TargetCard]
) -> dict[str, _CardFacts]:
    by_id = {c.card_id: _CardFacts(c) for c in cards}
    position = 0
    for entry in catalog:
        facts = by_id.get(str(entry.get("card_id")))
        if facts is None:
            continue
        for fact in entry.get("facts") or []:
            if not isinstance(fact, Mapping) or "field" not in fact:
                continue
            source = fact.get("source") or {}
            facts.by_field.setdefault(str(fact["field"]), []).append(
                _Candidate(
                    value=fact.get("value"),
                    source_id=str(source.get("id", "")) if isinstance(source, Mapping) else "",
                    conditions=str(fact.get("conditions") or ""),
                    position=position,
                )
            )
            position += 1
    return by_id


def build_card_rules(
    catalog: list[dict[str, Any]], cards: list[TargetCard]
) -> tuple[dict[str, CardRules], list[Assumption]]:
    """Typed rules for every target card that appears in the catalog, plus every assumption."""
    recorder = _Recorder()
    grouped = _group_facts(catalog, cards)
    in_catalog = {str(e.get("card_id")) for e in catalog}
    for card in cards:
        if card.card_id not in in_catalog:
            recorder.add(
                card.card_id,
                "*",
                "malformed_skipped",
                "absent",
                "target card missing from the catalog; not generated",
            )
    present = [c for c in cards if c.card_id in in_catalog]

    chosen: dict[str, dict[str, tuple[Any, _Candidate] | None]] = {
        c.card_id: {f: _choose(grouped[c.card_id], f, recorder) for f in _SCALAR_PARSERS}
        for c in present
    }

    def resolve(card: TargetCard, field_name: str) -> Any:
        own = chosen[card.card_id][field_name]
        if own is not None:
            return own[0]
        for donor in present:
            if donor.issuer == card.issuer and donor.card_id != card.card_id:
                theirs = chosen[donor.card_id][field_name]
                if theirs is not None:
                    recorder.add(
                        card.card_id,
                        field_name,
                        "fallback_issuer",
                        theirs[0],
                        f"no usable fact; copied from {donor.card_id} (same issuer, "
                        "first such card in target_cards.yaml order)",
                    )
                    return theirs[0]
        default, text = _REQUIRED_DEFAULTS[field_name]
        recorder.add(
            card.card_id,
            field_name,
            "default",
            default,
            f"no usable fact for this card or its issuer; default: {text}",
        )
        return default

    rules: dict[str, CardRules] = {}
    for card in present:
        facts = grouped[card.card_id]
        own = chosen[card.card_id]
        point_value_pick = own["reward_point_value_inr"]
        point_value = None if point_value_pick is None else point_value_pick[0]

        waiver_pick = own["annual_fee_waiver"]
        if waiver_pick is None:
            waiver_spend, waiver_excluded = None, frozenset[str]()
            recorder.add(
                card.card_id,
                "annual_fee_waiver",
                "interpretation",
                "none",
                "no usable waiver fact: the annual fee is never waived by spend",
            )
        else:
            waiver_spend = waiver_pick[0]
            waiver_excluded = _waiver_exclusions(waiver_pick[1].conditions)
            recorder.add(
                card.card_id,
                "annual_fee_waiver",
                "interpretation",
                ", ".join(sorted(waiver_excluded)) or "none",
                "categories excluded from the waiver spend, read from the fact's "
                "conditions; all other purchases count, net of their refunds",
            )
        mad_pct, mad_floor = resolve(card, "min_amount_due")
        rewards, exclusions = _parse_rewards(facts, point_value, recorder)
        rules[card.card_id] = CardRules(
            card_id=card.card_id,
            name=card.name,
            issuer=card.issuer,
            segment=card.segment,
            joining_fee_paise=resolve(card, "joining_fee_inr"),
            annual_fee_paise=resolve(card, "annual_fee_inr"),
            waiver_spend_paise=waiver_spend,
            waiver_excluded_categories=waiver_excluded,
            finance_charge_monthly_pct=resolve(card, "finance_charge_monthly_pct"),
            late_fee_slabs=resolve(card, "late_payment_fee_slabs"),
            mad_pct=mad_pct,
            mad_floor_paise=mad_floor,
            interest_free_days_max=resolve(card, "interest_free_period_days"),
            forex_markup_pct=resolve(card, "forex_markup_pct"),
            fuel_waiver=resolve(card, "fuel_surcharge_waiver"),
            reward_rules=rewards,
            reward_exclusions=exclusions,
        )
        fuel = rules[card.card_id].fuel_waiver
        if fuel is not None:
            recorder.add(
                card.card_id,
                "fuel_surcharge_waiver",
                "interpretation",
                fuel,
                "applied at every fuel merchant (merchant restrictions in the "
                "conditions are ignored); the cap is per statement cycle",
            )
    return rules, recorder.items
