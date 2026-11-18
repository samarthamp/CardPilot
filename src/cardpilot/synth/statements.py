"""The billing engine: statements, statement lines and payments for one card at a time.

Each card is simulated cycle by cycle (billing rules 1-10, as documented in
data/README.md). Randomness for payment behaviour and anomaly details comes from per-card
streams derived from the seed, so injecting an anomaly on one card never changes another card,
and a card's statements before its injected one are identical with and without the injection.

Interest-bearing principal (rule 5) is tracked as a bucket ``P``: purchases add to it; payments,
refunds and cashback reduce it (never below zero; any excess sits against charges). Fees,
interest, GST, markups and surcharges never enter it. On each day debits apply before credits;
interest is ``sum over the period's days of end-of-day P / days × monthly rate``.
"""

from __future__ import annotations

from array import array
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, timedelta
from fractions import Fraction

import numpy as np
import pandas as pd

from cardpilot.synth.merchants import Merchant
from cardpilot.synth.rules import (
    LATE_FEE_GRACE_DAYS,
    CardRules,
    add_months,
    add_years,
    apply_rule,
    cap_period_key,
    fuel_surcharge,
    gst_on,
    round_half_up,
)

LINE_CODE = {
    name: i
    for i, name in enumerate(
        (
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
    )
}
CODE_LINE = {v: k for k, v in LINE_CODE.items()}
_PURCHASE, _REFUND, _PAYMENT = LINE_CODE["purchase"], LINE_CODE["refund"], LINE_CODE["payment"]
_CASHBACK, _GST = LINE_CODE["cashback"], LINE_CODE["gst"]
_GST_BEARING = {
    LINE_CODE[t]
    for t in (
        "joining_fee",
        "annual_fee",
        "late_fee",
        "finance_charge",
        "forex_markup",
        "cash_advance_fee",
    )
}
_FEES = {
    LINE_CODE[t]
    for t in (
        "joining_fee",
        "annual_fee",
        "late_fee",
        "forex_markup",
        "fuel_surcharge",
        "cash_advance_fee",
    )
}
_CREDITS = {LINE_CODE[t] for t in ("refund", "cashback", "fuel_surcharge_waiver")}
_PRINCIPAL_CREDITS = {_REFUND, _PAYMENT, _CASHBACK}

METHODS = ("upi", "netbanking", "autopay", "neft_imps")
_MANUAL = ("upi", "netbanking", "neft_imps")
# The card's usual way of paying, by habit (autopay only for cards that pay the full total or
# the minimum: an autopay mandate debits that amount on the due date).
_METHOD_BY_HABIT: dict[str, tuple[float, float, float, float]] = {
    "full": (0.33, 0.17, 0.45, 0.05),
    "full_grace": (0.55, 0.30, 0.0, 0.15),
    "partial": (0.55, 0.30, 0.0, 0.15),
    "minimum": (0.40, 0.20, 0.35, 0.05),
    "late": (0.60, 0.30, 0.0, 0.10),
}


def statement_periods(
    opened_on: date, billing_day: int, start: date, end: date
) -> list[tuple[date, date]]:
    """Rule 1: statements fall on ``billing_day``; a period runs from the previous statement
    date + 1 to the statement date. The first period starts on max(opened_on, window start)
    and ends on the first billing day after it; the last statement is on or before ``end``."""
    first_day = max(opened_on, start)
    statement = date(first_day.year, first_day.month, billing_day)
    if statement <= first_day:
        statement = add_months(statement, 1)
    periods: list[tuple[date, date]] = []
    period_start = first_day
    while statement <= end:
        periods.append((period_start, statement))
        period_start = statement + timedelta(days=1)
        statement = add_months(statement, 1)
    return periods


@dataclass
class _Line:
    code: int
    posted: int  # date ordinal
    amount: int  # paise, signed
    txn: int = -1  # internal transaction index
    related: int = -1  # index in the statement's local line list
    aux: int = -1  # payment index for payment lines


@dataclass
class _Prev:
    total: int
    mad: int
    due: int  # ordinal
    payments: list[tuple[int, int]]  # (paid ordinal, amount)

    def paid_by(self, day: int) -> int:
        return sum(a for d, a in self.payments if d <= day)


@dataclass
class TxnArrays:
    """Columnar view of the base transactions (sorted by time) for the billing loop."""

    uc: np.ndarray
    ts: np.ndarray  # int64 seconds since the epoch
    day: np.ndarray  # date ordinal
    amount: np.ndarray
    is_refund: np.ndarray
    is_intl: np.ndarray
    merchant: np.ndarray
    refund_src: np.ndarray  # row of the refunded purchase, -1 for purchases
    has_refund: np.ndarray  # purchases that some refund row refunds (posted or not)
    by_card: list[np.ndarray]

    @classmethod
    def from_frame(cls, txns: pd.DataFrame, n_cards: int) -> TxnArrays:
        ts = txns["ts"].to_numpy().astype("datetime64[s]").astype(np.int64)
        day = ts // 86400 + date(1970, 1, 1).toordinal()
        uc = txns["uc_idx"].to_numpy()
        order = np.argsort(uc, kind="stable")
        bounds = np.searchsorted(uc[order], np.arange(n_cards + 1))
        by_card = [order[bounds[i] : bounds[i + 1]] for i in range(n_cards)]
        is_refund = txns["is_refund"].to_numpy()
        refund_src = txns["refund_src"].to_numpy()
        has_refund = np.zeros(len(txns), dtype=bool)
        has_refund[refund_src[is_refund & (refund_src >= 0)]] = True
        return cls(
            uc=uc,
            ts=ts,
            day=day,
            amount=txns["amount_paise"].to_numpy(),
            is_refund=is_refund,
            is_intl=txns["is_international"].to_numpy(),
            merchant=txns["merchant_idx"].to_numpy(),
            refund_src=refund_src,
            has_refund=has_refund,
            by_card=by_card,
        )


@dataclass
class Ledger:
    """Everything the second (recording) pass produces, in columnar form."""

    n_base_txns: int
    # statements
    s_uc: list[int] = field(default_factory=list)
    s_values: list[tuple[int, ...]] = field(default_factory=list)
    # lines
    l_stmt: array[int] = field(default_factory=lambda: array("q"))
    l_code: array[int] = field(default_factory=lambda: array("q"))
    l_txn: array[int] = field(default_factory=lambda: array("q"))
    l_posted: array[int] = field(default_factory=lambda: array("q"))
    l_amount: array[int] = field(default_factory=lambda: array("q"))
    l_related: array[int] = field(default_factory=lambda: array("q"))
    l_aux: array[int] = field(default_factory=lambda: array("q"))
    # payments
    p_uc: list[int] = field(default_factory=list)
    p_stmt: list[int] = field(default_factory=list)
    p_day: list[int] = field(default_factory=list)
    p_amount: list[int] = field(default_factory=list)
    p_method: list[str] = field(default_factory=list)
    # transactions: statement per base txn, plus injected duplicates
    txn_stmt: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    extra_src: list[int] = field(default_factory=list)  # duplicated base txn
    extra_ts: list[int] = field(default_factory=list)
    extra_stmt: list[int] = field(default_factory=list)
    # labels
    labels: list[tuple[int, int, str, int, int, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.txn_stmt = np.full(self.n_base_txns, -1, dtype=np.int64)


STATEMENT_FIELDS = (
    "k",
    "period_start",
    "period_end",
    "due_date",
    "opening",
    "purchases",
    "payments",
    "credits",
    "fees",
    "interest",
    "gst",
    "total",
    "mad",
    "reward_points",
)


@dataclass(frozen=True)
class CardContext:
    uc: int
    rules: CardRules
    opened_on: date
    billing_day: int
    habit: str
    credit_limit: int
    method: str  # the card's usual payment method
    periods: list[tuple[date, date]]
    joining_on_first: bool
    seed: int


class Biller:
    def __init__(
        self,
        txns: TxnArrays,
        merchants: list[Merchant],
        user_cards: pd.DataFrame,
        card_rules: dict[str, CardRules],
        start: date,
        end: date,
        seed: int,
    ) -> None:
        self.t = txns
        self.m_category = [m.category for m in merchants]
        self.m_brand = [m.brand for m in merchants]
        self.is_fuel = np.array([m.category == "fuel" for m in merchants])
        self.declined = 0  # purchases declined at the credit limit in the last pass
        self.cards: list[CardContext] = []
        columns = zip(
            user_cards["card_id"].tolist(),
            user_cards["opened_on"].tolist(),
            user_cards["billing_day"].tolist(),
            user_cards["payment_habit"].tolist(),
            user_cards["credit_limit_paise"].tolist(),
            strict=True,
        )
        for uc, (card_id, opened, billing_day, habit, limit) in enumerate(columns):
            self.cards.append(
                CardContext(
                    uc=uc,
                    rules=card_rules[str(card_id)],
                    opened_on=opened,
                    billing_day=int(billing_day),
                    habit=str(habit),
                    credit_limit=int(limit),
                    method=METHODS[
                        int(
                            np.random.default_rng([seed, 13, uc]).choice(
                                len(METHODS), p=np.array(_METHOD_BY_HABIT[str(habit)])
                            )
                        )
                    ],
                    periods=statement_periods(opened, int(billing_day), start, end),
                    joining_on_first=opened >= start,
                    seed=seed,
                )
            )

    # -----------------------------------------------------------------------------------------
    def simulate(
        self, uc: int, inject: tuple[int, str] | None = None, ledger: Ledger | None = None
    ) -> list[frozenset[str]]:
        """Bill one card. Returns, per statement, the anomaly types it could carry.

        With ``ledger`` the results are recorded; ``inject`` = (statement index, anomaly type)
        bills that statement as a bank error would."""
        card = self.cards[uc]
        rules = card.rules
        t = self.t
        pay_rng = np.random.default_rng([card.seed, 7, uc])
        anomaly_rng = np.random.default_rng([card.seed, 11, uc])
        card_txns = t.by_card[uc]
        txn_day = t.day[card_txns]
        eligibility: list[frozenset[str]] = []

        principal = 0
        prev: _Prev | None = None
        pending: list[tuple[int, int, int]] = []  # (day, amount, ledger payment index)
        cashback_due = 0
        # cap usage per (bucket, cap period): a shared cap's bucket is its group, else the rule
        cap_used: dict[tuple[int | str, tuple[int, int]], int] = {}
        # purchases (+) and refunds (-) for the annual-fee waiver: (day, amount, category)
        spend_history: list[tuple[int, int, str]] = []
        billed: set[int] = set()  # purchases authorised so far (a refund needs its purchase)
        n_periods = len(card.periods)

        for k, (p_start, p_end) in enumerate(card.periods):
            ps, pe = p_start.toordinal(), p_end.toordinal()
            injected = inject[1] if inject is not None and inject[0] == k else None
            lines: list[_Line] = []
            label: tuple[int, str, int, int, str] | None = None  # local line, type, ...
            stmt_index = len(ledger.s_uc) if ledger is not None else -1

            lo, hi = np.searchsorted(txn_day, [ps, pe + 1])
            tx_list = self._authorise(
                card,
                [int(i) for i in card_txns[lo:hi]],
                prev.total if prev else 0,
                sorted((d, a) for d, a, _ in pending if ps <= d <= pe),
                billed,
            )
            if ledger is not None:
                ledger.txn_stmt[tx_list] = stmt_index

            # --- anomaly candidates among this period's purchases
            domestic = [
                i
                for i in tx_list
                if not t.is_refund[i] and not t.is_intl[i] and not self.is_fuel[t.merchant[i]]
            ]
            # a purchase that is ever refunded is never duplicated (the warehouse does not link
            # refunds to purchases, so a refunded duplicate would be undetectable); the copy is
            # new and has no refund either
            dup_candidates = [
                i for i in domestic if int(t.ts[i]) % 86400 < 23 * 3600 and not t.has_refund[i]
            ]
            markup_candidates = [i for i in domestic if int(t.amount[i]) >= 10000]
            dup_txn = dup_source = -1  # internal index of an injected duplicate, and its source
            dup_ts = 0
            if injected == "duplicate_charge":
                source = dup_candidates[int(anomaly_rng.integers(len(dup_candidates)))]
                dup_source = source
                taken = {int(t.ts[i]) for i in tx_list}
                dup_ts = int(t.ts[source]) + int(anomaly_rng.integers(60, 1200))
                while dup_ts in taken:
                    dup_ts += 1
                dup_txn = t.uc.shape[0] + (len(ledger.extra_src) if ledger is not None else 0)
                position = 0
                while position < len(tx_list) and int(t.ts[tx_list[position]]) <= dup_ts:
                    position += 1
                tx_list.insert(position, -source - 1)  # negative: the duplicate of ``source``

            # --- 1. purchases, refunds, markups, fuel surcharges
            fuel_used = 0
            purchase_lines: list[tuple[int, int]] = []  # (local line, source txn)
            for entry in tx_list:
                src = -entry - 1 if entry < 0 else entry
                internal = dup_txn if entry < 0 else entry
                amount = int(t.amount[src])
                day = int(t.day[src])  # a duplicate posts minutes later, the same day
                if t.is_refund[src]:
                    lines.append(_Line(_REFUND, day, amount, internal))
                    spend_history.append((day, amount, self.m_category[t.merchant[src]]))
                    continue
                lines.append(_Line(_PURCHASE, day, amount, internal))
                purchase = len(lines) - 1
                purchase_lines.append((purchase, src))
                if entry < 0:
                    label = (
                        purchase,
                        "duplicate_charge",
                        amount,
                        0,
                        f"purchase of the same amount at the same merchant posted again "
                        f"{(dup_ts - int(t.ts[src])) // 60} minutes later",
                    )
                if t.is_intl[src]:
                    markup = rules.forex_markup(amount)
                    if markup > 0:
                        lines.append(
                            _Line(LINE_CODE["forex_markup"], day, markup, internal, purchase)
                        )
                        lines.append(_Line(_GST, day, gst_on(markup), -1, len(lines) - 1))
                if self.is_fuel[t.merchant[src]]:
                    surcharge = fuel_surcharge(amount)
                    if surcharge > 0:
                        lines.append(
                            _Line(LINE_CODE["fuel_surcharge"], day, surcharge, internal, purchase)
                        )
                        surcharge_line = len(lines) - 1
                        waiver = rules.fuel_waiver_amount(amount, surcharge, fuel_used)
                        if waiver > 0:
                            fuel_used += waiver
                            lines.append(
                                _Line(
                                    LINE_CODE["fuel_surcharge_waiver"],
                                    day,
                                    -waiver,
                                    internal,
                                    surcharge_line,
                                )
                            )
                spend_history.append(
                    (
                        day,
                        amount,
                        "international" if t.is_intl[src] else self.m_category[t.merchant[src]],
                    )
                )

            if injected == "forex_markup_on_domestic":
                source = markup_candidates[int(anomaly_rng.integers(len(markup_candidates)))]
                purchase = next(li for li, s in purchase_lines if s == source)
                markup = rules.forex_markup(int(t.amount[source]))
                day = int(t.day[source])
                lines.append(_Line(LINE_CODE["forex_markup"], day, markup, source, purchase))
                label = (
                    len(lines) - 1,
                    "forex_markup_on_domestic",
                    markup,
                    0,
                    "foreign-currency markup charged on a domestic INR purchase",
                )
                lines.append(_Line(_GST, day, gst_on(markup), -1, len(lines) - 1))

            # --- 2. payments received in the period, 3. cashback earned last statement
            for day, amount, p_idx in pending:
                if ps <= day <= pe:
                    lines.append(_Line(_PAYMENT, day, -amount, -1, -1, p_idx))
            pending = [p for p in pending if p[0] > pe]
            if cashback_due > 0:
                lines.append(_Line(_CASHBACK, pe, -cashback_due))
            cashback_due = 0

            # --- 4. interest on the average daily principal
            events = sorted(
                (ln.posted, ln.code in _PRINCIPAL_CREDITS, ln.amount)
                for ln in lines
                if ln.code == _PURCHASE or ln.code in _PRINCIPAL_CREDITS
            )
            sum_principal, cursor = 0, 0
            for day in range(ps, pe + 1):
                while cursor < len(events) and events[cursor][0] == day:
                    principal = max(0, principal + events[cursor][2])
                    cursor += 1
                sum_principal += principal
            prev_paid_full = prev is None or prev.total <= 0 or prev.paid_by(prev.due) >= prev.total
            interest = 0
            if not prev_paid_full:
                interest = rules.finance_charge(sum_principal, pe - ps + 1)
            can_interest_anomaly = prev is not None and prev.total >= 10000 and prev_paid_full
            if injected == "interest_despite_full_payment":
                assert prev is not None
                interest = round_half_up(
                    Fraction(prev.total) * rules.finance_charge_monthly_pct / 100
                )
                label = (
                    len(lines),
                    injected,
                    interest,
                    0,
                    "finance charge although the previous statement was paid in full by "
                    "its due date",
                )
            if interest > 0:
                lines.append(_Line(LINE_CODE["finance_charge"], pe, interest))
                lines.append(_Line(_GST, pe, gst_on(interest), -1, len(lines) - 1))

            # --- 5. late fee for the previous statement
            late_fee = 0
            can_on_time_anomaly = can_slab_anomaly = False
            wrong_fee: int | None = None
            if prev is not None and prev.total > 0:
                is_late = prev.paid_by(prev.due + LATE_FEE_GRACE_DAYS) < prev.mad
                outstanding = prev.total - prev.paid_by(prev.due)
                if is_late:
                    late_fee = rules.late_fee_for(outstanding)
                    wrong_fee = _wrong_slab_fee(rules, prev.total, outstanding, late_fee)
                    can_slab_anomaly = late_fee > 0 and wrong_fee is not None
                else:
                    can_on_time_anomaly = rules.late_fee_for(prev.total) > 0
                if injected == "late_fee_despite_on_time_payment":
                    late_fee = rules.late_fee_for(prev.total)
                    label = (
                        len(lines),
                        injected,
                        late_fee,
                        0,
                        f"late fee although ₹{prev.paid_by(prev.due + 3) / 100:.2f} was "
                        f"paid by due date + 3 days against a minimum of "
                        f"₹{prev.mad / 100:.2f}",
                    )
                elif injected == "wrong_late_fee_slab":
                    assert wrong_fee is not None
                    label = (
                        len(lines),
                        injected,
                        wrong_fee,
                        late_fee,
                        f"slab for ₹{outstanding / 100:.2f} outstanding after the due date "
                        f"is ₹{late_fee / 100:.2f}",
                    )
                    late_fee = wrong_fee
            if late_fee > 0:
                lines.append(_Line(LINE_CODE["late_fee"], pe, late_fee))
                lines.append(_Line(_GST, pe, gst_on(late_fee), -1, len(lines) - 1))

            # --- 6. joining fee (first statement) and annual fee (anniversary statement)
            if k == 0 and card.joining_on_first and rules.joining_fee_paise > 0:
                lines.append(_Line(LINE_CODE["joining_fee"], pe, rules.joining_fee_paise))
                lines.append(_Line(_GST, pe, gst_on(rules.joining_fee_paise), -1, len(lines) - 1))
            can_annual_anomaly = False
            anniversary = _anniversary_in(card.opened_on, p_start, p_end)
            if anniversary is not None and rules.annual_fee_paise > 0:
                year_start = add_years(anniversary, -1).toordinal()
                # net of refunds: purchases minus refunds posted in the card year, both only
                # in categories that count for the waiver
                spend = sum(
                    a
                    for d, a, c in spend_history
                    if year_start <= d < anniversary.toordinal() and rules.counts_for_waiver(c)
                )
                waived = rules.waiver_met(spend)
                can_annual_anomaly = waived
                if injected == "annual_fee_despite_waiver":
                    label = (
                        len(lines),
                        injected,
                        rules.annual_fee_paise,
                        0,
                        f"annual fee although ₹{spend / 100:.2f} eligible spend (net of "
                        f"refunds) in the card "
                        f"year met the ₹{(rules.waiver_spend_paise or 0) / 100:.2f} waiver",
                    )
                if not waived or injected == "annual_fee_despite_waiver":
                    lines.append(_Line(LINE_CODE["annual_fee"], pe, rules.annual_fee_paise))
                    lines.append(
                        _Line(_GST, pe, gst_on(rules.annual_fee_paise), -1, len(lines) - 1)
                    )

            # --- 7. a GST line at the wrong rate
            gst_lines = [
                i
                for i, ln in enumerate(lines)
                if ln.code == _GST
                and lines[ln.related].amount >= 100
                and (label is None or ln.related != label[0])
            ]
            if injected == "wrong_gst_on_fee":
                target = gst_lines[int(anomaly_rng.integers(len(gst_lines)))]
                fee = lines[lines[target].related].amount
                rate = (12, 28)[int(anomaly_rng.integers(2))]
                wrong = round_half_up(Fraction(fee * rate, 100))
                label = (
                    target,
                    injected,
                    wrong,
                    lines[target].amount,
                    f"GST at {rate}% instead of 18% on the "
                    f"{CODE_LINE[lines[lines[target].related].code].replace('_', ' ')}",
                )
                lines[target].amount = wrong

            # --- 8. rewards on this statement's purchases (cashback is credited next statement)
            points = cashback = 0
            for li, src in purchase_lines:
                category = "international" if t.is_intl[src] else self.m_category[t.merchant[src]]
                rule = rules.reward_rule_for(self.m_brand[t.merchant[src]], category)
                if rule is None:
                    continue
                key = (
                    rule.index if rule.cap_group is None else rule.cap_group,
                    cap_period_key(rule, k, date.fromordinal(lines[li].posted), card.opened_on),
                )
                earned, cap_used[key] = apply_rule(rule, lines[li].amount, cap_used.get(key, 0))
                if rule.is_cashback:
                    cashback += earned
                else:
                    points += earned
            cashback_due = cashback

            # --- 9. totals, minimum due, due date
            opening = prev.total if prev is not None else 0
            sums = _sums(lines)
            total = opening + sum(ln.amount for ln in lines)
            charges = sums["fees"] + sums["interest"] + sums["gst"]
            mad = rules.minimum_due(total, charges)
            due = pe + rules.payment_due_days

            eligible = set()
            if dup_candidates:
                eligible.add("duplicate_charge")
            if markup_candidates and rules.forex_markup_pct > 0:
                eligible.add("forex_markup_on_domestic")
            if can_interest_anomaly:
                eligible.add("interest_despite_full_payment")
            if can_on_time_anomaly:
                eligible.add("late_fee_despite_on_time_payment")
            if can_slab_anomaly:
                eligible.add("wrong_late_fee_slab")
            if can_annual_anomaly:
                eligible.add("annual_fee_despite_waiver")
            if gst_lines:
                eligible.add("wrong_gst_on_fee")
            eligibility.append(frozenset(eligible))
            if injected is not None and injected not in eligible:
                raise RuntimeError(f"card {uc} statement {k}: {injected} is not possible here")

            # --- 10. the cardholder pays (during the next cycle)
            payments: list[tuple[int, int]] = []
            next_end = card.periods[k + 1][1].toordinal() if k + 1 < n_periods else None
            for day, amount, method in _decide_payment(
                pay_rng, card.habit, total, mad, pe, due, next_end, card.credit_limit, card.method
            ):
                payments.append((day, amount))
                p_idx = -1
                if ledger is not None:
                    p_idx = len(ledger.p_uc)
                    ledger.p_uc.append(uc)
                    ledger.p_stmt.append(stmt_index)
                    ledger.p_day.append(day)
                    ledger.p_amount.append(amount)
                    ledger.p_method.append(method)
                pending.append((day, amount, p_idx))
            prev = _Prev(total=total, mad=mad, due=due, payments=payments)

            if ledger is not None:
                self._record(
                    ledger,
                    uc,
                    stmt_index,
                    lines,
                    label,
                    dup_source,
                    dup_ts,
                    (
                        k,
                        ps,
                        pe,
                        due,
                        opening,
                        sums["purchases"],
                        sums["payments"],
                        sums["credits"],
                        sums["fees"],
                        sums["interest"],
                        sums["gst"],
                        total,
                        mad,
                        points,
                    ),
                )
        return eligibility

    # -----------------------------------------------------------------------------------------
    def _authorise(
        self,
        card: CardContext,
        candidates: list[int],
        opening: int,
        payments: list[tuple[int, int]],
        billed: set[int],
    ) -> list[int]:
        """The period's transactions that get through: a purchase is declined (never posted)
        when it, with its own markup, GST and fuel surcharge, would take the outstanding
        balance above the credit limit. The balance is the opening balance plus everything
        authorised so far, minus payments received up to that day. A refund posts only if its
        purchase did."""
        t, rules = self.t, card.rules
        balance, cursor, accepted = opening, 0, []
        for i in candidates:
            while cursor < len(payments) and payments[cursor][0] <= t.day[i]:
                balance -= payments[cursor][1]
                cursor += 1
            amount = int(t.amount[i])
            if t.is_refund[i]:
                if int(t.refund_src[i]) in billed:
                    accepted.append(i)
                    balance += amount
                continue
            cost = amount
            if t.is_intl[i]:
                markup = rules.forex_markup(amount)
                cost += markup + gst_on(markup)
            if self.is_fuel[t.merchant[i]]:
                cost += fuel_surcharge(amount)
            if balance + cost > card.credit_limit:
                self.declined += 1
                continue
            balance += cost
            accepted.append(i)
            billed.add(i)
        return accepted

    @staticmethod
    def _record(
        ledger: Ledger,
        uc: int,
        stmt_index: int,
        lines: list[_Line],
        label: tuple[int, str, int, int, str] | None,
        dup_source: int,
        dup_ts: int,
        values: tuple[int, ...],
    ) -> None:
        order = sorted(range(len(lines)), key=lambda i: (lines[i].posted, i))
        base = len(ledger.l_stmt)
        position = {old: base + new for new, old in enumerate(order)}
        for old in order:
            ln = lines[old]
            ledger.l_stmt.append(stmt_index)
            ledger.l_code.append(ln.code)
            ledger.l_txn.append(ln.txn)
            ledger.l_posted.append(ln.posted)
            ledger.l_amount.append(ln.amount)
            ledger.l_related.append(position[ln.related] if ln.related >= 0 else -1)
            ledger.l_aux.append(ln.aux)
        if label is not None:
            local, kind, charged, expected, note = label
            ledger.labels.append((stmt_index, position[local], kind, charged, expected, note))
        ledger.s_uc.append(uc)
        ledger.s_values.append(values)
        if dup_source >= 0:
            ledger.extra_src.append(dup_source)
            ledger.extra_ts.append(dup_ts)
            ledger.extra_stmt.append(stmt_index)

    def run_pass(
        self, inject: dict[int, tuple[int, str]], ledger: Ledger | None
    ) -> list[list[frozenset[str]]]:
        self.declined = 0
        return [self.simulate(uc, inject.get(uc), ledger) for uc in range(len(self.cards))]


def _sums(lines: Iterable[_Line]) -> dict[str, int]:
    out = dict.fromkeys(("purchases", "payments", "credits", "fees", "interest", "gst"), 0)
    for ln in lines:
        if ln.code == _PURCHASE:
            out["purchases"] += ln.amount
        elif ln.code == _PAYMENT:
            out["payments"] -= ln.amount
        elif ln.code in _CREDITS:
            out["credits"] -= ln.amount
        elif ln.code in _FEES:
            out["fees"] += ln.amount
        elif ln.code == LINE_CODE["finance_charge"]:
            out["interest"] += ln.amount
        elif ln.code == _GST:
            out["gst"] += ln.amount
    return out


def _anniversary_in(opened_on: date, period_start: date, period_end: date) -> date | None:
    """The card anniversary (1st or later) that falls inside the period, if any."""
    for years in range(1, period_end.year - opened_on.year + 1):
        anniversary = add_years(opened_on, years)
        if period_start <= anniversary <= period_end:
            return anniversary
    return None


def _wrong_slab_fee(rules: CardRules, total: int, outstanding: int, correct: int) -> int | None:
    """The fee a bank would charge from the wrong slab: the total due's slab (the classic
    mistake), else the next slab up, else the next one down."""
    by_total = rules.late_fee_for(total)
    if by_total not in (correct, 0):
        return by_total
    fees: list[int] = [s.fee_paise for s in rules.late_fee_slabs]
    here = next(
        (
            i
            for i, s in enumerate(rules.late_fee_slabs)
            if s.max_paise is None or outstanding <= s.max_paise
        ),
        len(fees) - 1,
    )
    candidates: list[int] = fees[here + 1 :] + fees[:here][::-1]
    return next((fee for fee in candidates if fee not in (correct, 0)), None)


def _decide_payment(
    rng: np.random.Generator,
    habit: str,
    total: int,
    mad: int,
    statement_day: int,
    due: int,
    next_statement: int | None,
    credit_limit: int,
    usual_method: str,
) -> list[tuple[int, int, str]]:
    """(day, amount, method) of the cardholder's payment(s) against a statement. Above 90% of
    the credit limit, everyone who pays at all pays the balance down to 60% of the limit."""
    u = rng.random(6)
    if total <= 0 or next_statement is None:
        return []
    on_time = statement_day + 2 + int(u[1] * (due - statement_day - 1))
    grace = due + 1 + int(u[1] * LATE_FEE_GRACE_DAYS)
    late = due + LATE_FEE_GRACE_DAYS + 1 + int(u[1] * 6)
    between = mad + int(u[2] * max(0, total - mad) / 100) * 100
    method = usual_method
    if method != "autopay" and u[4] < 0.1:  # now and then another manual channel
        method = _MANUAL[int(u[5] * len(_MANUAL))]
    plan: tuple[int, int] | None
    if method == "autopay":  # the mandate debits on the due date
        plan = (due, total if habit == "full" else mad)
    elif habit == "full":
        plan = (on_time, total)
    elif habit == "full_grace":
        plan = (grace, total) if u[0] < 0.2 else (on_time, total)
    elif habit == "partial":
        plan = (on_time, total) if u[0] < 0.15 else (on_time, min(total, between))
    elif habit == "minimum":
        if u[0] < 0.15:
            plan = (on_time, total)
        elif u[0] < 0.25:
            plan = (grace, mad)
        else:
            plan = (on_time, mad)
    else:  # late
        if u[0] < 0.45:
            plan = (on_time, total)
        elif u[0] < 0.65:
            plan = (late, total if u[3] < 0.5 else min(total, between))
        elif u[0] < 0.85:
            plan = (grace, mad)
        else:
            plan = None
    if plan is None or plan[1] <= 0:
        return []
    amount = plan[1]
    if total > credit_limit * 9 // 10:
        amount = max(amount, total - credit_limit * 6 // 10)
    return [(min(plan[0], next_statement), min(total, amount), method)]
