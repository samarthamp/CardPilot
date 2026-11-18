"""The seven audit rules. Each takes a warehouse connection and the parsed card facts.

Every rule reads only warehouse tables (``statements``, ``statement_lines``, ``transactions``,
``payments``, ``user_cards``, ``merchants``), card facts from the catalog and the RBI rules in
:mod:`cardpilot.audit.model`. Conventions (all stated in the finding's explanation or here):

* A statement's payments are those in ``payments`` whose ``statement_id`` is that statement (the
  warehouse records which statement each payment is for).
* "Previous statement" is the same card's statement with the next-earlier statement date.
* Late fees and interest for a statement's dues are billed on the following statement.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

import duckdb

from cardpilot.audit.facts import CardFacts
from cardpilot.audit.model import (
    CLAUSE_INTEREST,
    CLAUSE_LATE_FEE,
    DUPLICATE_WINDOW_MINUTES,
    GST_RATE,
    LATE_FEE_GRACE_DAYS,
    PAISA,
    ZERO,
    Finding,
    RuleResult,
    Skip,
    fmt_date,
    fmt_inr,
    money,
)

Connection = duckdb.DuckDBPyConnection
Rule = Callable[[Connection, Mapping[str, CardFacts]], RuleResult]

# Lines that are fees or charges levied by the issuer, on which GST is due.
FEE_LINE_TYPES = frozenset(
    {
        "joining_fee",
        "annual_fee",
        "late_fee",
        "finance_charge",
        "forex_markup",
        "cash_advance_fee",
        "fuel_surcharge",
    }
)
_FEE_NAMES = {
    "joining_fee": "joining fee",
    "annual_fee": "annual fee",
    "late_fee": "late payment fee",
    "finance_charge": "finance charge",
    "forex_markup": "foreign currency markup",
    "cash_advance_fee": "cash advance fee",
    "fuel_surcharge": "fuel surcharge",
}


@dataclass(frozen=True)
class StatementCtx:
    statement_id: str
    user_card_id: str
    card_id: str
    opened_on: date
    period_start: date
    period_end: date
    statement_date: date
    due_date: date
    opening_balance: Decimal
    total_due: Decimal
    minimum_due: Decimal
    prev_id: str | None
    data_start: date  # first day of this card's first statement in the warehouse
    paid_by_due: Decimal  # payments for this statement received on or before the due date
    paid_by_grace: Decimal  # ... on or before due date + 3 days
    last_paid_on: date | None


def load_statements(con: Connection) -> dict[str, StatementCtx]:
    rows = con.execute(
        """
        WITH pay AS (
            SELECT p.statement_id,
                   sum(CASE WHEN p.paid_on <= s.due_date THEN p.amount_inr ELSE 0 END) AS by_due,
                   sum(CASE WHEN p.paid_on <= s.due_date + CAST(? AS INTEGER)
                            THEN p.amount_inr ELSE 0 END) AS by_grace,
                   max(p.paid_on) AS last_paid_on
            FROM payments p JOIN statements s USING (statement_id)
            GROUP BY p.statement_id
        )
        SELECT s.statement_id, s.user_card_id, uc.card_id, uc.opened_on, s.period_start,
               s.period_end, s.statement_date, s.due_date, s.opening_balance_inr,
               s.total_due_inr, s.minimum_due_inr,
               lag(s.statement_id) OVER (
                   PARTITION BY s.user_card_id ORDER BY s.statement_date) AS prev_id,
               min(s.period_start) OVER (PARTITION BY s.user_card_id) AS data_start,
               coalesce(pay.by_due, 0), coalesce(pay.by_grace, 0), pay.last_paid_on
        FROM statements s
        JOIN user_cards uc USING (user_card_id)
        LEFT JOIN pay USING (statement_id)
        """,
        [LATE_FEE_GRACE_DAYS],
    ).fetchall()
    return {
        r[0]: StatementCtx(
            statement_id=r[0],
            user_card_id=r[1],
            card_id=r[2],
            opened_on=r[3],
            period_start=r[4],
            period_end=r[5],
            statement_date=r[6],
            due_date=r[7],
            opening_balance=Decimal(r[8]),
            total_due=Decimal(r[9]),
            minimum_due=Decimal(r[10]),
            prev_id=r[11],
            data_start=r[12],
            paid_by_due=money(r[13]),
            paid_by_grace=money(r[14]),
            last_paid_on=r[15],
        )
        for r in rows
    }


def _charge_lines(con: Connection, line_type: str) -> list[tuple[str, str, Decimal, date]]:
    """(line_id, statement_id, amount, posted_on) of every line of one type."""
    rows = con.execute(
        "SELECT line_id, statement_id, amount_inr, posted_on FROM statement_lines "
        "WHERE line_type = ? ORDER BY line_id",
        [line_type],
    ).fetchall()
    return [(r[0], r[1], Decimal(r[2]), r[3]) for r in rows]


def _paid_phrase(ctx: StatementCtx) -> str:
    if ctx.last_paid_on is None:
        return "no payment was received"
    return f"you paid {fmt_inr(ctx.paid_by_grace)} by {fmt_date(ctx.last_paid_on)}"


# --- 1. duplicate_charge -------------------------------------------------------------------


def duplicate_charge(con: Connection, facts: Mapping[str, CardFacts]) -> RuleResult:
    """A purchase repeated on the same card, at the same merchant, for the same amount, within
    ``DUPLICATE_WINDOW_MINUTES``. The later posting is the duplicate; a matching refund after it
    means the issuer already reversed one, so no finding."""
    del facts  # generic rule
    result = RuleResult("duplicate_charge")
    result.checked = int(
        con.execute("SELECT count(*) FROM statement_lines WHERE line_type = 'purchase'").fetchone()[
            0
        ]  # type: ignore[index]
    )
    rows = con.execute(
        """
        WITH p AS (
            SELECT l.line_id, l.statement_id, t.txn_id, t.user_card_id, t.merchant_id,
                   t.amount_inr, t.txn_at, t.descriptor
            FROM statement_lines l JOIN transactions t USING (txn_id)
            WHERE l.line_type = 'purchase'
        ),
        pairs AS (
            SELECT b.line_id, b.statement_id, b.amount_inr, b.txn_at, b.descriptor,
                   b.user_card_id, b.merchant_id, a.line_id AS first_line, a.txn_at AS first_at,
                   row_number() OVER (PARTITION BY b.line_id ORDER BY a.txn_at, a.txn_id) AS rn
            FROM p a JOIN p b
              ON a.user_card_id = b.user_card_id AND a.merchant_id = b.merchant_id
             AND a.amount_inr = b.amount_inr
             AND (b.txn_at > a.txn_at OR (b.txn_at = a.txn_at AND b.txn_id > a.txn_id))
             AND b.txn_at <= a.txn_at + to_minutes(CAST(? AS BIGINT))
        )
        SELECT pr.line_id, pr.statement_id, pr.amount_inr, pr.txn_at, pr.descriptor,
               pr.first_line, pr.first_at,
               (SELECT min(r.txn_id) FROM transactions r
                 WHERE r.user_card_id = pr.user_card_id AND r.merchant_id = pr.merchant_id
                   AND r.amount_inr = -pr.amount_inr AND r.txn_at > pr.txn_at) AS refund_txn
        FROM pairs pr WHERE rn = 1
        ORDER BY pr.line_id
        """,
        [DUPLICATE_WINDOW_MINUTES],
    ).fetchall()
    for line_id, statement_id, amount, txn_at, descriptor, first_line, first_at, refund in rows:
        amount = Decimal(amount)
        if refund is not None:
            result.skipped.append(
                Skip(statement_id, line_id, "reversed by a refund", f"refund {refund}")
            )
            continue
        minutes = int((txn_at - first_at).total_seconds() // 60)
        result.findings.append(
            Finding(
                statement_id=statement_id,
                line_id=line_id,
                anomaly_type="duplicate_charge",
                charged_inr=money(amount),
                expected_inr=ZERO,
                rule_id="generic:duplicate_posting",
                clause_id=None,
                explanation=(
                    f"The {fmt_inr(amount)} charge from {descriptor} on {fmt_date(txn_at.date())} "
                    f"appears twice, {minutes} minute{'s' if minutes != 1 else ''} apart, with no "
                    "refund, so the second posting looks like a duplicate you should not pay."
                ),
                evidence_line_ids=(first_line, line_id),
            )
        )
    return result


# --- 2 and 3. late fees (RBI ¶23(5)) -------------------------------------------------------


def _late_fee_lines(
    con: Connection, statements: Mapping[str, StatementCtx]
) -> list[tuple[str, StatementCtx, Decimal, StatementCtx | None]]:
    """(line_id, billing statement, fee, statement whose dues it penalises)."""
    out = []
    for line_id, statement_id, amount, _ in _charge_lines(con, "late_fee"):
        ctx = statements[statement_id]
        prev = statements.get(ctx.prev_id) if ctx.prev_id else None
        out.append((line_id, ctx, amount, prev))
    return out


def _past_due(prev: StatementCtx | None) -> bool:
    """¶23(5): more than 3 days past due = the minimum due was not paid by due date + 3 days."""
    return prev is not None and prev.minimum_due > 0 and prev.paid_by_grace < prev.minimum_due


def late_fee_despite_on_time_payment(con: Connection, facts: Mapping[str, CardFacts]) -> RuleResult:
    """A late fee although the previous statement's minimum due was paid by due date + 3 days
    (or there was nothing due). Needs no card fact: the grace period is RBI's."""
    del facts
    statements = load_statements(con)
    result = RuleResult("late_fee_despite_on_time_payment")
    for line_id, ctx, fee, prev in _late_fee_lines(con, statements):
        result.checked += 1
        if _past_due(prev):
            continue
        if prev is None:
            reason = "there is no earlier statement on this card that could have been overdue"
        elif prev.minimum_due <= 0:
            reason = f"the statement dated {fmt_date(prev.statement_date)} had no minimum due"
        else:
            reason = (
                f"{_paid_phrase(prev)}, which covered the minimum due of "
                f"{fmt_inr(prev.minimum_due)} within the {fmt_date(prev.due_date)} due date plus "
                "the 3-day grace period"
            )
        result.findings.append(
            Finding(
                statement_id=ctx.statement_id,
                line_id=line_id,
                anomaly_type="late_fee_despite_on_time_payment",
                charged_inr=money(fee),
                expected_inr=ZERO,
                rule_id="generic:late_fee_after_3_days_past_due",
                clause_id=CLAUSE_LATE_FEE,
                explanation=(
                    f"You were charged a late payment fee of {fmt_inr(fee)} although {reason}; "
                    "RBI rules allow a late fee only when an account is more than 3 days past due."
                ),
                evidence_line_ids=(line_id,),
            )
        )
    return result


def wrong_late_fee_slab(con: Connection, facts: Mapping[str, CardFacts]) -> RuleResult:
    """A late fee that is due, but not the card's slab fee for the amount outstanding after the
    due date (previous total due − payments received by the due date), per ¶23(5)."""
    statements = load_statements(con)
    result = RuleResult("wrong_late_fee_slab")
    for line_id, ctx, fee, prev in _late_fee_lines(con, statements):
        if prev is None or not _past_due(prev):
            continue  # not a legitimate late fee at all: the other late-fee rule's case
        cf = facts.get(ctx.card_id)
        if cf is None or cf.late_fee_slabs is None:
            reason = cf.late_fee_slabs_problem if cf else "card not in the catalog"
            result.skipped.append(
                Skip(ctx.statement_id, line_id, "not checkable: missing card fact", reason or "")
            )
            continue
        result.checked += 1
        outstanding = money(prev.total_due - prev.paid_by_due)
        fees = [money(f) for f in cf.slab_fees(outstanding)]
        if money(fee) in fees:
            continue
        expected = fees[0]
        paid = (
            f"after your payment of {fmt_inr(prev.paid_by_due)} by the due date"
            if prev.paid_by_due > 0
            else "with nothing paid by the due date"
        )
        result.findings.append(
            Finding(
                statement_id=ctx.statement_id,
                line_id=line_id,
                anomaly_type="wrong_late_fee_slab",
                charged_inr=money(fee),
                expected_inr=expected,
                rule_id=cf.late_fee_rule_id,
                clause_id=CLAUSE_LATE_FEE,
                explanation=(
                    f"Your late payment fee should be {fmt_inr(expected)}, the card's slab for the "
                    f"{fmt_inr(outstanding)} left outstanding {paid} on "
                    f"{fmt_date(prev.due_date)}, but you were charged {fmt_inr(fee)}, the fee "
                    "for a larger amount; RBI rules base it on what is outstanding after the due "
                    "date, not on the total due."
                    if fee > expected
                    else f"Your late payment fee should be {fmt_inr(expected)}, the card's slab "
                    f"for the {fmt_inr(outstanding)} left outstanding {paid} on "
                    f"{fmt_date(prev.due_date)}, but you were charged {fmt_inr(fee)}."
                ),
                evidence_line_ids=(line_id,),
            )
        )
    return result


# --- 4. forex_markup_on_domestic ----------------------------------------------------------


def forex_markup_on_domestic(con: Connection, facts: Mapping[str, CardFacts]) -> RuleResult:
    """A foreign-currency markup line whose purchase is a domestic transaction. International
    transactions billed in INR (dynamic currency conversion) may carry a markup, so the test is
    ``is_international``, not the currency."""
    del facts
    result = RuleResult("forex_markup_on_domestic")
    rows = con.execute(
        """
        SELECT m.line_id, m.statement_id, m.amount_inr, p.line_id, t.is_international,
               t.descriptor, t.amount_inr, t.txn_at
        FROM statement_lines m
        LEFT JOIN statement_lines p ON p.line_id = m.related_line_id
        LEFT JOIN transactions t ON t.txn_id = p.txn_id
        WHERE m.line_type = 'forex_markup'
        ORDER BY m.line_id
        """
    ).fetchall()
    for line_id, statement_id, markup, purchase_line, is_intl, descriptor, amount, txn_at in rows:
        if purchase_line is None or is_intl is None:
            result.skipped.append(Skip(statement_id, line_id, "markup not linked to a purchase"))
            continue
        result.checked += 1
        if is_intl:
            continue
        result.findings.append(
            Finding(
                statement_id=statement_id,
                line_id=line_id,
                anomaly_type="forex_markup_on_domestic",
                charged_inr=money(markup),
                expected_inr=ZERO,
                rule_id="generic:forex_markup_international_only",
                clause_id=None,
                explanation=(
                    f"You were charged a foreign currency markup of {fmt_inr(Decimal(markup))} on "
                    f"a domestic {fmt_inr(Decimal(amount))} purchase at {descriptor} on "
                    f"{fmt_date(txn_at.date())}; a markup applies only to international "
                    "transactions."
                ),
                evidence_line_ids=(purchase_line, line_id),
            )
        )
    return result


# --- 5. annual_fee_despite_waiver ---------------------------------------------------------


def _anniversary(opened_on: date, start: date, end: date) -> date | None:
    """The card anniversary that falls in [start, end], if any (29 Feb → 28 Feb)."""
    for year in range(start.year, end.year + 1):
        day = 28 if (opened_on.month, opened_on.day) == (2, 29) else opened_on.day
        candidate = date(year, opened_on.month, day)
        if start <= candidate <= end and candidate > opened_on:
            return candidate
    return None


def _year_before(day: date) -> date:
    try:
        return day.replace(year=day.year - 1)
    except ValueError:  # 29 Feb
        return day.replace(year=day.year - 1, day=28)


def annual_fee_despite_waiver(con: Connection, facts: Mapping[str, CardFacts]) -> RuleResult:
    """An annual fee although eligible spend in the 12 months before the card anniversary reached
    the card's waiver threshold. Eligible spend = purchases minus refunds (reversals do not
    count), leaving out categories the waiver fact's conditions exclude. Spend before the
    warehouse starts is unknown, so a fee is flagged only when in-warehouse spend alone reaches
    the threshold; otherwise, with incomplete history, the line is reported as not decidable."""
    statements = load_statements(con)
    result = RuleResult("annual_fee_despite_waiver")
    fee_lines = _charge_lines(con, "annual_fee")
    cards = sorted({statements[s].user_card_id for _, s, _, _ in fee_lines})
    spend: dict[str, list[tuple[date, Decimal, str]]] = defaultdict(list)
    if cards:
        rows = con.execute(
            """
            SELECT t.user_card_id, CAST(t.txn_at AS DATE), t.amount_inr, m.category
            FROM transactions t JOIN merchants m USING (merchant_id)
            WHERE t.user_card_id IN (SELECT unnest(?))
            """,
            [cards],
        ).fetchall()
        for uc, day, amount, category in rows:
            spend[uc].append((day, Decimal(amount), category))
    for line_id, statement_id, fee, _ in fee_lines:
        ctx = statements[statement_id]
        cf = facts.get(ctx.card_id)
        if cf is None or cf.annual_fee_waiver is None:
            reason = cf.annual_fee_waiver_problem if cf else "card not in the catalog"
            result.skipped.append(
                Skip(statement_id, line_id, "not checkable: missing card fact", reason or "")
            )
            continue
        waiver = cf.annual_fee_waiver
        anniversary = _anniversary(ctx.opened_on, ctx.period_start, ctx.period_end)
        end = anniversary or ctx.statement_date
        start = _year_before(end)
        eligible = [
            (amount, category)
            for day, amount, category in spend[ctx.user_card_id]
            if start <= day < end and category not in waiver.excluded_categories
        ]
        net = money(sum((a for a, _ in eligible), ZERO))
        gross = money(sum((a for a, _ in eligible if a > 0), ZERO))
        result.checked += 1
        if net < waiver.spend_inr:
            if gross >= waiver.spend_inr:
                result.skipped.append(
                    Skip(
                        statement_id,
                        line_id,
                        "undecidable: waiver met only before netting refunds",
                        f"gross {gross}, net {net}, threshold {waiver.spend_inr}",
                    )
                )
            elif start < ctx.data_start and ctx.opened_on < ctx.data_start:
                result.skipped.append(
                    Skip(
                        statement_id,
                        line_id,
                        "undecidable: spend history before the warehouse window",
                        f"spend before {ctx.data_start} unknown; in-warehouse eligible spend "
                        f"{net} < {waiver.spend_inr}",
                    )
                )
            continue
        excluded = (
            f" (leaving out {', '.join(sorted(waiver.excluded_categories))} spends)"
            if waiver.excluded_categories
            else ""
        )
        result.findings.append(
            Finding(
                statement_id=statement_id,
                line_id=line_id,
                anomaly_type="annual_fee_despite_waiver",
                charged_inr=money(fee),
                expected_inr=ZERO,
                rule_id=cf.waiver_rule_id,
                clause_id=None,
                explanation=(
                    f"You were charged an annual fee of {fmt_inr(fee)} although you spent "
                    f"{fmt_inr(net)}{excluded} in the year before your card anniversary on "
                    f"{fmt_date(end)}, above the {fmt_inr(waiver.spend_inr)} that waives it."
                ),
                evidence_line_ids=(line_id,),
            )
        )
    return result


# --- 6. interest_despite_full_payment (RBI ¶23(6)) ---------------------------------------


def interest_despite_full_payment(con: Connection, facts: Mapping[str, CardFacts]) -> RuleResult:
    """A finance charge although the previous statement's total due was paid in full by its due
    date (or nothing was owed), so the interest-free period was never lost (¶23(3), ¶23(6))."""
    del facts
    statements = load_statements(con)
    result = RuleResult("interest_despite_full_payment")
    for line_id, statement_id, charge, _ in _charge_lines(con, "finance_charge"):
        ctx = statements[statement_id]
        prev = statements.get(ctx.prev_id) if ctx.prev_id else None
        if prev is None:
            if ctx.opening_balance > 0:
                result.skipped.append(
                    Skip(statement_id, line_id, "undecidable: no earlier statement")
                )
                continue
            reason = "no balance was carried over from an earlier statement"
        elif prev.total_due <= 0:
            reason = f"the statement dated {fmt_date(prev.statement_date)} had nothing to pay"
        elif prev.paid_by_due >= prev.total_due:
            reason = (
                f"you paid the full {fmt_inr(prev.total_due)} of the statement dated "
                f"{fmt_date(prev.statement_date)} by its {fmt_date(prev.due_date)} due date"
            )
        else:
            result.checked += 1
            continue
        result.checked += 1
        result.findings.append(
            Finding(
                statement_id=statement_id,
                line_id=line_id,
                anomaly_type="interest_despite_full_payment",
                charged_inr=money(charge),
                expected_inr=ZERO,
                rule_id="generic:interest_free_if_paid_in_full",
                clause_id=CLAUSE_INTEREST,
                explanation=(
                    f"You were charged interest of {fmt_inr(charge)} although {reason}, so no "
                    "interest should apply."
                ),
                evidence_line_ids=(line_id,),
            )
        )
    return result


# --- 7. wrong_gst_on_fee ------------------------------------------------------------------


def wrong_gst_on_fee(con: Connection, facts: Mapping[str, CardFacts]) -> RuleResult:
    """A GST line that is not 18% of the fee it points to. Any rounding of the exact 18% to the
    paisa passes (half up, half even, up or down): the charge must be within ₹0.01 of it."""
    del facts
    result = RuleResult("wrong_gst_on_fee")
    rows = con.execute(
        """
        SELECT g.line_id, g.statement_id, g.amount_inr, f.line_id, f.line_type, f.amount_inr
        FROM statement_lines g
        LEFT JOIN statement_lines f ON f.line_id = g.related_line_id
        WHERE g.line_type = 'gst'
        ORDER BY g.line_id
        """
    ).fetchall()
    for line_id, statement_id, gst, fee_line, fee_type, fee in rows:
        if fee_line is None:
            result.skipped.append(Skip(statement_id, line_id, "GST not linked to a line"))
            continue
        if fee_type not in FEE_LINE_TYPES:
            result.skipped.append(
                Skip(statement_id, line_id, "GST on a non-fee line", str(fee_type))
            )
            continue
        result.checked += 1
        gst, fee = Decimal(gst), Decimal(fee)
        exact = fee * GST_RATE
        if abs(gst - exact) < PAISA:
            continue
        expected = money(exact)
        rate = (gst / fee * 100).quantize(Decimal("0.1")) if fee else Decimal(0)
        result.findings.append(
            Finding(
                statement_id=statement_id,
                line_id=line_id,
                anomaly_type="wrong_gst_on_fee",
                charged_inr=money(gst),
                expected_inr=expected,
                rule_id="generic:gst_18pct_on_fees",
                clause_id=None,
                explanation=(
                    f"The GST of {fmt_inr(gst)} on your {fmt_inr(fee)} {_FEE_NAMES[fee_type]} is "
                    f"{rate}% of it, but GST on card fees is 18%, which is {fmt_inr(expected)}."
                ),
                evidence_line_ids=(fee_line, line_id),
            )
        )
    return result


RULES: dict[str, Rule] = {
    "duplicate_charge": duplicate_charge,
    "late_fee_despite_on_time_payment": late_fee_despite_on_time_payment,
    "wrong_late_fee_slab": wrong_late_fee_slab,
    "forex_markup_on_domestic": forex_markup_on_domestic,
    "annual_fee_despite_waiver": annual_fee_despite_waiver,
    "interest_despite_full_payment": interest_despite_full_payment,
    "wrong_gst_on_fee": wrong_gst_on_fee,
}
