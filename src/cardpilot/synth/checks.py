"""Billing-rule checks over a finished warehouse (billing rules 1-10 + duplicates).

Each check is an independent function that recomputes what a statement should contain from the
warehouse tables and the card rules alone, and returns one ``Violation`` per statement that
differs. A clean statement passes all of them; an anomalous statement fails exactly the check
for its injected anomaly (``ANOMALY_CHECK``). The statement-audit engine can reuse this
logic. The generator's billing code is deliberately not used here: balances, cap usage (shared
caps included) and fee decisions are replayed from the posted lines.
"""

from __future__ import annotations

import itertools
import json
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from functools import cached_property
from pathlib import Path

import duckdb

from cardpilot.synth.rules import (
    CREDIT_LINE_TYPES,
    FEE_LINE_TYPES,
    GST_BEARING_LINE_TYPES,
    LATE_FEE_GRACE_DAYS,
    PRINCIPAL_CREDIT_TYPES,
    PRINCIPAL_DEBIT_TYPES,
    CardRules,
    RewardRule,
    add_months,
    add_years,
    cap_period_key,
    fuel_surcharge,
    gst_on,
    merchant_brand,
    raw_earn,
)

ANOMALY_CHECK: dict[str, str] = {
    "duplicate_charge": "duplicate_charge",
    "late_fee_despite_on_time_payment": "rule4_late_fee",
    "wrong_late_fee_slab": "rule4_late_fee",
    "forex_markup_on_domestic": "rule8_forex_markup",
    "annual_fee_despite_waiver": "rule7_joining_annual_fee",
    "interest_despite_full_payment": "rule5_interest",
    "wrong_gst_on_fee": "rule6_gst",
}
DUPLICATE_WINDOW_S = 3600  # same card, merchant and amount within an hour


@dataclass(frozen=True)
class Violation:
    check: str
    statement_id: str
    detail: str


@dataclass(frozen=True)
class Line:
    line_id: str
    line_type: str
    txn_id: str | None
    posted: int  # date ordinal
    amount: int  # paise
    related: str | None


@dataclass(frozen=True)
class Stmt:
    statement_id: str
    user_card_id: str
    period_start: int
    period_end: int
    statement_date: int
    due_date: int
    opening: int
    purchases: int
    payments: int
    credits: int
    fees: int
    interest: int
    gst: int
    total: int
    mad: int
    reward_points: int


@dataclass(frozen=True)
class Txn:
    txn_id: str
    user_card_id: str
    merchant_id: str
    ts: int  # seconds since the epoch
    amount: int
    is_international: bool
    category: str
    brand: str


@dataclass(frozen=True)
class Card:
    user_card_id: str
    card_id: str
    opened_on: int
    billing_day: int
    payment_due_days: int


_ORD = "CAST(({col}) - DATE '0001-01-01' AS BIGINT) + 1"
_PAISE = "CAST(({col}) * 100 AS BIGINT)"


@dataclass
class Warehouse:
    """The warehouse tables as plain records (money in paise, dates as ordinals)."""

    cards: dict[str, Card]
    statements: list[Stmt]  # ordered by (user_card_id, statement_date)
    lines: dict[str, list[Line]]  # by statement_id, in line_id order
    payments: dict[str, list[tuple[int, int]]]  # paid statement_id -> (paid_on, amount)
    txns: dict[str, Txn]
    by_card: dict[str, list[int]] = field(default_factory=dict)  # card -> statement positions

    def __post_init__(self) -> None:
        if not self.by_card:
            for i, s in enumerate(self.statements):
                self.by_card.setdefault(s.user_card_id, []).append(i)

    @cached_property
    def line_index(self) -> dict[str, Line]:
        return {ln.line_id: ln for lines in self.lines.values() for ln in lines}


def load_warehouse(path: Path) -> Warehouse:
    con = duckdb.connect(str(path), read_only=True)
    try:
        return _load(con)
    finally:
        con.close()


def _load(con: duckdb.DuckDBPyConnection) -> Warehouse:
    def o(col: str) -> str:
        return _ORD.format(col=col)

    def p(col: str) -> str:
        return _PAISE.format(col=col)

    cards = {
        r[0]: Card(r[0], r[1], int(r[2]), int(r[3]), int(r[4]))
        for r in con.execute(
            f"SELECT user_card_id, card_id, {o('opened_on')}, billing_day, payment_due_days "
            "FROM user_cards"
        ).fetchall()
    }
    money = ", ".join(
        p(c)
        for c in (
            "opening_balance_inr",
            "purchases_inr",
            "payments_inr",
            "credits_inr",
            "fees_inr",
            "interest_inr",
            "gst_inr",
            "total_due_inr",
            "minimum_due_inr",
        )
    )
    statements = [
        Stmt(r[0], r[1], *(int(v) for v in r[2:]))
        for r in con.execute(
            f"SELECT statement_id, user_card_id, {o('period_start')}, {o('period_end')}, "
            f"{o('statement_date')}, {o('due_date')}, {money}, reward_points FROM statements "
            "ORDER BY user_card_id, statement_date"
        ).fetchall()
    ]
    lines: dict[str, list[Line]] = defaultdict(list)
    cursor = con.execute(
        f"SELECT statement_id, line_id, line_type, txn_id, {o('posted_on')}, "
        f"{p('amount_inr')}, related_line_id FROM statement_lines ORDER BY line_id"
    )
    while batch := cursor.fetchmany(50000):
        for r in batch:
            lines[r[0]].append(Line(r[1], r[2], r[3], int(r[4]), int(r[5]), r[6]))
    payments: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for r in con.execute(
        f"SELECT statement_id, {o('paid_on')}, {p('amount_inr')} FROM payments ORDER BY payment_id"
    ).fetchall():
        payments[r[0]].append((int(r[1]), int(r[2])))
    txns: dict[str, Txn] = {}
    cursor = con.execute(
        "SELECT t.txn_id, t.user_card_id, t.merchant_id, epoch(t.txn_at)::BIGINT, "
        f"{p('t.amount_inr')}, t.is_international, m.category, m.name "
        "FROM transactions t JOIN merchants m USING (merchant_id)"
    )
    while batch := cursor.fetchmany(50000):
        for r in batch:
            txns[r[0]] = Txn(
                r[0], r[1], r[2], int(r[3]), int(r[4]), bool(r[5]), r[6], merchant_brand(r[7])
            )
    return Warehouse(cards, statements, dict(lines), dict(payments), txns)


# ---------------------------------------------------------------------------------------------
Rules = dict[str, CardRules]


def _sum(lines: list[Line], kinds: frozenset[str] | set[str]) -> int:
    return sum(ln.amount for ln in lines if ln.line_type in kinds)


def _rules(w: Warehouse, rules: Rules, s: Stmt) -> CardRules:
    return rules[w.cards[s.user_card_id].card_id]


def _paid_by(w: Warehouse, statement_id: str, day: int) -> int:
    return sum(a for d, a in w.payments.get(statement_id, []) if d <= day)


def _per_card(w: Warehouse) -> list[list[Stmt]]:
    return [[w.statements[i] for i in idx] for idx in w.by_card.values()]


def _ts_order(w: Warehouse, lines: list[Line], kind: str) -> list[Line]:
    """Lines of one type in transaction-time order (ties by txn id)."""
    chosen = [ln for ln in lines if ln.line_type == kind and ln.txn_id is not None]
    return sorted(chosen, key=lambda ln: (w.txns[ln.txn_id or ""].ts, ln.txn_id))


def check_cycle(w: Warehouse, rules: Rules, window_start: date) -> list[Violation]:
    """Rule 1: statement on the billing day, periods back to back, due = date + due days."""
    out: list[Violation] = []
    for stmts in _per_card(w):
        card = w.cards[stmts[0].user_card_id]
        expected_due_days = rules[card.card_id].payment_due_days
        for k, s in enumerate(stmts):
            problems = []
            day = date.fromordinal(s.statement_date)
            if s.period_end != s.statement_date or day.day != card.billing_day:
                problems.append("statement date is not the billing day / period end")
            if card.payment_due_days != expected_due_days:
                problems.append(
                    f"card has {card.payment_due_days} due days, rule gives {expected_due_days}"
                )
            if s.due_date != s.statement_date + expected_due_days:
                problems.append("due date != statement date + payment_due_days")
            if k == 0:
                first = max(card.opened_on, window_start.toordinal())
                expected_first = date.fromordinal(first).replace(day=card.billing_day)
                if expected_first.toordinal() <= first:
                    expected_first = add_months(expected_first, 1)
                if s.period_start != first or s.statement_date != expected_first.toordinal():
                    problems.append(
                        "first period does not start at max(opened_on, window start)"
                        " and end on the next billing day"
                    )
            else:
                prev = stmts[k - 1]
                if s.period_start != prev.statement_date + 1:
                    problems.append("period does not start the day after the previous statement")
                if day != add_months(date.fromordinal(prev.statement_date), 1):
                    problems.append("statement is not one month after the previous one")
            out += [Violation("rule1_cycle", s.statement_id, p) for p in problems]
    return out


def check_reconciliation(w: Warehouse, rules: Rules) -> list[Violation]:
    """Rule 2: totals follow from the columns, the columns from the lines, and the opening
    balance is the previous total due."""
    out: list[Violation] = []
    for stmts in _per_card(w):
        for k, s in enumerate(stmts):
            lines = w.lines.get(s.statement_id, [])
            problems = []
            opening = stmts[k - 1].total if k else 0
            if s.opening != opening:
                problems.append(f"opening {s.opening} != previous total {opening}")
            formula = s.opening + s.purchases + s.fees + s.interest + s.gst - s.payments - s.credits
            if s.total != formula:
                problems.append(f"total {s.total} != formula {formula}")
            if sum(ln.amount for ln in lines) != s.total - s.opening:
                problems.append("lines do not sum to total − opening")
            columns = {
                "purchases": (_sum(lines, PRINCIPAL_DEBIT_TYPES), s.purchases),
                "payments": (-_sum(lines, {"payment"}), s.payments),
                "credits": (-_sum(lines, CREDIT_LINE_TYPES), s.credits),
                "fees": (_sum(lines, FEE_LINE_TYPES), s.fees),
                "interest": (_sum(lines, {"finance_charge"}), s.interest),
                "gst": (_sum(lines, {"gst"}), s.gst),
            }
            problems += [
                f"{name}: lines {a} != column {b}" for name, (a, b) in columns.items() if a != b
            ]
            out += [Violation("rule2_reconciliation", s.statement_id, p) for p in problems]
    return out


def check_minimum_due(w: Warehouse, rules: Rules) -> list[Violation]:
    """Rule 3: the card's MAD formula, always covering the statement's fees, interest, GST."""
    out = []
    for s in w.statements:
        expected = _rules(w, rules, s).minimum_due(s.total, s.fees + s.interest + s.gst)
        if s.mad != expected:
            out.append(
                Violation(
                    "rule3_minimum_due", s.statement_id, f"MAD {s.mad} != expected {expected}"
                )
            )
    return out


def expected_late_fee(w: Warehouse, rules: CardRules, prev: Stmt | None) -> int:
    """Late fee due on the statement after ``prev``: only if the MAD was not paid by due date
    + 3 days, from the slab of the amount outstanding after the due date."""
    if prev is None or prev.total <= 0:
        return 0
    if _paid_by(w, prev.statement_id, prev.due_date + LATE_FEE_GRACE_DAYS) >= prev.mad:
        return 0
    return rules.late_fee_for(prev.total - _paid_by(w, prev.statement_id, prev.due_date))


def check_late_fees(w: Warehouse, rules: Rules) -> list[Violation]:
    """Rule 4."""
    out = []
    for stmts in _per_card(w):
        for k, s in enumerate(stmts):
            expected = expected_late_fee(w, _rules(w, rules, s), stmts[k - 1] if k else None)
            charged = _sum(w.lines.get(s.statement_id, []), {"late_fee"})
            if charged != expected:
                out.append(
                    Violation(
                        "rule4_late_fee",
                        s.statement_id,
                        f"late fee {charged} != expected {expected}",
                    )
                )
    return out


def check_interest(w: Warehouse, rules: Rules) -> list[Violation]:
    """Rule 5: average daily principal × monthly rate, only if the previous statement was not
    paid in full by its due date. Principal is replayed from the lines across the card."""
    out = []
    for stmts in _per_card(w):
        principal = 0
        for k, s in enumerate(stmts):
            lines = w.lines.get(s.statement_id, [])
            events = sorted(
                (ln.posted, ln.line_type in PRINCIPAL_CREDIT_TYPES, ln.amount)
                for ln in lines
                if ln.line_type in PRINCIPAL_DEBIT_TYPES or ln.line_type in PRINCIPAL_CREDIT_TYPES
            )
            total, cursor = 0, 0
            for day in range(s.period_start, s.period_end + 1):
                while cursor < len(events) and events[cursor][0] == day:
                    principal = max(0, principal + events[cursor][2])
                    cursor += 1
                total += principal
            prev = stmts[k - 1] if k else None
            revolving = (
                prev is not None
                and prev.total > 0
                and _paid_by(w, prev.statement_id, prev.due_date) < prev.total
            )
            card_rules = _rules(w, rules, s)
            expected = (
                card_rules.finance_charge(total, s.period_end - s.period_start + 1)
                if revolving
                else 0
            )
            charged = _sum(lines, {"finance_charge"})
            if charged != expected:
                out.append(
                    Violation(
                        "rule5_interest",
                        s.statement_id,
                        f"finance charge {charged} != expected {expected}",
                    )
                )
    return out


def check_gst(w: Warehouse, rules: Rules) -> list[Violation]:
    """Rule 6: one 18% GST line per fee, interest and markup line, pointing at it."""
    out = []
    for s in w.statements:
        lines = w.lines.get(s.statement_id, [])
        by_id = {ln.line_id: ln for ln in lines}
        gst_for: dict[str, list[Line]] = defaultdict(list)
        for ln in lines:
            if ln.line_type == "gst":
                related = by_id.get(ln.related or "")
                if related is None or related.line_type not in GST_BEARING_LINE_TYPES:
                    out.append(
                        Violation(
                            "rule6_gst",
                            s.statement_id,
                            f"{ln.line_id} is not linked to a taxable line",
                        )
                    )
                    continue
                gst_for[related.line_id].append(ln)
        for ln in lines:
            if ln.line_type not in GST_BEARING_LINE_TYPES:
                continue
            taxes = gst_for.get(ln.line_id, [])
            expected = gst_on(ln.amount)
            if len(taxes) != 1 or taxes[0].amount != expected:
                got = [t.amount for t in taxes]
                out.append(
                    Violation(
                        "rule6_gst",
                        s.statement_id,
                        f"GST on {ln.line_id} is {got}, expected {expected}",
                    )
                )
    return out


def check_joining_and_annual_fees(w: Warehouse, rules: Rules) -> list[Violation]:
    """Rule 7: joining fee on the first statement of a card opened in the window; annual fee on
    the anniversary statement unless the previous card year's eligible spend met the waiver.
    Eligible spend is net of refunds: purchases minus refunds posted in the card year, both
    only at merchants whose category counts for the waiver."""
    out = []
    for stmts in _per_card(w):
        card = w.cards[stmts[0].user_card_id]
        card_rules = rules[card.card_id]
        opened = date.fromordinal(card.opened_on)
        spend_lines = [  # purchases (+) and refunds (-)
            (ln.posted, ln.amount, w.txns[ln.txn_id or ""].category)
            for s in stmts
            for ln in w.lines.get(s.statement_id, [])
            if ln.line_type in ("purchase", "refund")
        ]
        for k, s in enumerate(stmts):
            lines = w.lines.get(s.statement_id, [])
            joining = (
                card_rules.joining_fee_paise if k == 0 and s.period_start == card.opened_on else 0
            )
            if _sum(lines, {"joining_fee"}) != joining:
                out.append(
                    Violation(
                        "rule7_joining_annual_fee",
                        s.statement_id,
                        f"joining fee {_sum(lines, {'joining_fee'})} != {joining}",
                    )
                )
            expected = 0
            for years in range(1, date.fromordinal(s.period_end).year - opened.year + 1):
                anniversary = add_years(opened, years).toordinal()
                if s.period_start <= anniversary <= s.period_end:
                    year_start = add_years(opened, years - 1).toordinal()
                    spend = sum(
                        a
                        for d, a, c in spend_lines
                        if year_start <= d < anniversary and card_rules.counts_for_waiver(c)
                    )
                    if not card_rules.waiver_met(spend):
                        expected = card_rules.annual_fee_paise
            charged = _sum(lines, {"annual_fee"})
            if charged != expected:
                out.append(
                    Violation(
                        "rule7_joining_annual_fee",
                        s.statement_id,
                        f"annual fee {charged} != expected {expected}",
                    )
                )
    return out


def check_forex_markup(w: Warehouse, rules: Rules) -> list[Violation]:
    """Rule 8: exactly one markup per international purchase, at the card's rate; none on
    domestic transactions."""
    out = []
    for s in w.statements:
        card_rules = _rules(w, rules, s)
        lines = w.lines.get(s.statement_id, [])
        markups: dict[str, list[int]] = defaultdict(list)
        for ln in lines:
            if ln.line_type == "forex_markup":
                markups[ln.txn_id or ""].append(ln.amount)
        for ln in lines:
            if ln.line_type != "purchase" or ln.txn_id is None:
                continue
            txn = w.txns[ln.txn_id]
            got = markups.pop(ln.txn_id, [])
            expected = card_rules.forex_markup(ln.amount) if txn.is_international else 0
            if sum(got) != expected or len(got) > 1:
                out.append(
                    Violation(
                        "rule8_forex_markup",
                        s.statement_id,
                        f"markup on {ln.txn_id} is {got}, expected {expected}",
                    )
                )
        for txn_id, got in markups.items():
            out.append(
                Violation(
                    "rule8_forex_markup",
                    s.statement_id,
                    f"markup {got} without an international purchase ({txn_id})",
                )
            )
    return out


def check_fuel_surcharge(w: Warehouse, rules: Rules) -> list[Violation]:
    """Rule 9: 1% surcharge per fuel purchase, waived per the card's range and cycle cap."""
    out = []
    for s in w.statements:
        card_rules = _rules(w, rules, s)
        lines = w.lines.get(s.statement_id, [])
        surcharges = {ln.txn_id: ln.amount for ln in lines if ln.line_type == "fuel_surcharge"}
        waivers = {ln.txn_id: -ln.amount for ln in lines if ln.line_type == "fuel_surcharge_waiver"}
        used = 0
        seen = set()
        for ln in _ts_order(w, lines, "purchase"):
            if w.txns[ln.txn_id or ""].category != "fuel":
                continue
            seen.add(ln.txn_id)
            expected = fuel_surcharge(ln.amount)
            waiver = card_rules.fuel_waiver_amount(ln.amount, expected, used)
            used += waiver
            if surcharges.get(ln.txn_id, 0) != expected or waivers.get(ln.txn_id, 0) != waiver:
                out.append(
                    Violation(
                        "rule9_fuel_surcharge",
                        s.statement_id,
                        f"{ln.txn_id}: surcharge/waiver {surcharges.get(ln.txn_id, 0)}/"
                        f"{waivers.get(ln.txn_id, 0)}, expected {expected}/{waiver}",
                    )
                )
        stray = (set(surcharges) | set(waivers)) - seen
        out += [
            Violation("rule9_fuel_surcharge", s.statement_id, f"stray line for {t}") for t in stray
        ]
    return out


CapBucket = tuple[str, int | str]  # ("rule", rule index) or ("group", cap_group)


def _cap_buckets(card_rules: CardRules) -> dict[int, CapBucket]:
    """Which running cap total each rule (by index) draws on. Rules of the card that name the
    same ``cap_group`` share one total when their caps agree (kind, value, period, and the earn
    type for an earned cap); every other rule has its own."""
    grouped: dict[str, list[RewardRule]] = defaultdict(list)
    for rule in card_rules.reward_rules:
        if rule.cap_group is not None and rule.cap_kind is not None:
            grouped[rule.cap_group].append(rule)
    buckets: dict[int, CapBucket] = {r.index: ("rule", r.index) for r in card_rules.reward_rules}
    for name, members in grouped.items():
        caps = {
            (m.cap_kind, m.cap_value, m.cap_period, m.earn_type if m.cap_kind == "earned" else "")
            for m in members
        }
        if len(caps) == 1:
            buckets.update({m.index: ("group", name) for m in members})
    return buckets


def _capped_earn(rule: RewardRule, amount: int, used: int) -> tuple[int, int]:
    """(earned, the bucket's cap usage after) for one purchase. A spend cap limits the spend
    that earns; an earned cap limits the cashback or reward units themselves."""
    if rule.cap_kind is None:
        return raw_earn(rule, amount), used
    room = max(0, rule.cap_value - used)
    if rule.cap_kind == "spend":
        counted = min(amount, room)
        return raw_earn(rule, counted), used + counted
    earned = min(raw_earn(rule, amount), room)
    return earned, used + earned


def check_rewards(w: Warehouse, rules: Rules) -> list[Violation]:
    """Rule 10: points earned per statement and cashback credited on the next statement,
    replaying cap usage across the card's statements: one running total per rule, or per
    ``cap_group`` for rules that share a cap, per cap period."""
    out = []
    for stmts in _per_card(w):
        card = w.cards[stmts[0].user_card_id]
        card_rules = rules[card.card_id]
        buckets = _cap_buckets(card_rules)
        opened = date.fromordinal(card.opened_on)
        used: dict[tuple[CapBucket, tuple[int, int]], int] = {}
        cashback_due = 0
        for k, s in enumerate(stmts):
            lines = w.lines.get(s.statement_id, [])
            credited = -_sum(lines, {"cashback"})
            if credited != cashback_due or sum(ln.line_type == "cashback" for ln in lines) > 1:
                out.append(
                    Violation(
                        "rule10_rewards",
                        s.statement_id,
                        f"cashback credited {credited} != earned {cashback_due}",
                    )
                )
            points = cashback = 0
            for ln in _ts_order(w, lines, "purchase"):
                txn = w.txns[ln.txn_id or ""]
                rule = card_rules.reward_rule_for(txn.brand, txn.category)
                if rule is None:
                    continue
                period = cap_period_key(rule, k, date.fromordinal(ln.posted), opened)
                key = (buckets[rule.index], period)
                earned, used[key] = _capped_earn(rule, ln.amount, used.get(key, 0))
                if rule.is_cashback:
                    cashback += earned
                else:
                    points += earned
            if s.reward_points != points:
                out.append(
                    Violation(
                        "rule10_rewards",
                        s.statement_id,
                        f"reward points {s.reward_points} != earned {points}",
                    )
                )
            cashback_due = cashback
    return out


def check_duplicate_charges(w: Warehouse, rules: Rules) -> list[Violation]:
    """A purchase repeated on the same card at the same merchant for the same amount within
    an hour (the later one is the duplicate), unless a refund of that full amount at the same
    merchant on the same card follows it: refunds are not linked to purchases, so a refunded
    repeat is not an overcharge one can show (the generator never refunds a duplicated
    purchase)."""
    out = []
    by_key: dict[tuple[str, str, int], list[tuple[int, str, str]]] = defaultdict(list)
    refunds: dict[tuple[str, str, int], list[int]] = defaultdict(list)
    for s in w.statements:
        for ln in w.lines.get(s.statement_id, []):
            if ln.txn_id is None or ln.line_type not in ("purchase", "refund"):
                continue
            txn = w.txns[ln.txn_id]
            if ln.line_type == "purchase":
                by_key[(txn.user_card_id, txn.merchant_id, ln.amount)].append(
                    (txn.ts, ln.line_id, s.statement_id)
                )
            else:
                refunds[(txn.user_card_id, txn.merchant_id, -ln.amount)].append(txn.ts)
    for key, events in by_key.items():
        events.sort()
        for (t0, _, _), (t1, line_id, statement_id) in itertools.pairwise(events):
            refunded = any(ts > t1 for ts in refunds.get(key, []))
            if t1 - t0 <= DUPLICATE_WINDOW_S and not refunded:
                out.append(
                    Violation(
                        "duplicate_charge",
                        statement_id,
                        f"{line_id} repeats a purchase {t1 - t0} s earlier",
                    )
                )
    return out


CHECKS: dict[str, Callable[[Warehouse, Rules], list[Violation]]] = {
    "rule2_reconciliation": check_reconciliation,
    "rule3_minimum_due": check_minimum_due,
    "rule4_late_fee": check_late_fees,
    "rule5_interest": check_interest,
    "rule6_gst": check_gst,
    "rule7_joining_annual_fee": check_joining_and_annual_fees,
    "rule8_forex_markup": check_forex_markup,
    "rule9_fuel_surcharge": check_fuel_surcharge,
    "rule10_rewards": check_rewards,
    "duplicate_charge": check_duplicate_charges,
}


def run_all_checks(w: Warehouse, rules: Rules, window_start: date) -> dict[str, list[Violation]]:
    results = {"rule1_cycle": check_cycle(w, rules, window_start)}
    for name, check in CHECKS.items():
        results[name] = check(w, rules)
    return results


def failing_statements(results: dict[str, list[Violation]]) -> dict[str, set[str]]:
    return {name: {v.statement_id for v in found} for name, found in results.items()}


def window_start_of(warehouse_path: Path) -> date:
    """The window start recorded in the manifest next to a warehouse database."""
    manifest = warehouse_path.with_name("warehouse.manifest.json")
    return date.fromisoformat(json.loads(manifest.read_text())["window"]["start"])


def compare_with_labels(
    results: dict[str, list[Violation]], labels_path: Path
) -> dict[str, tuple[set[str], set[str]]]:
    """Per check: (statements flagged but not injected, injected but not flagged)."""
    con = duckdb.connect(str(labels_path), read_only=True)
    try:
        rows = con.execute("SELECT statement_id, anomaly_type FROM injected_anomalies").fetchall()
    finally:
        con.close()
    expected: dict[str, set[str]] = {name: set() for name in results}
    for statement_id, kind in rows:
        expected.setdefault(ANOMALY_CHECK[kind], set()).add(statement_id)
    flagged = failing_statements(results)
    return {
        name: (flagged.get(name, set()) - expected[name], expected[name] - flagged.get(name, set()))
        for name in expected
    }
