"""T5 compositional builder: charge verdicts and card-choice what-ifs, gold computed by code.

Two kinds of item:

* **Charge verdicts** (late fee, annual fee, forex markup, interest) on one statement line of one
  cardholder. Wrong charges come from the injected anomalies in the eval-only
  ``labels.duckdb`` (the gold may read it, the system never does); correct charges are lines no
  anomaly touched. Every verdict is re-derived here from the warehouse records and the catalog
  (late-fee slabs, waiver thresholds, markup rates); an instance where the re-derivation and the
  label disagree is dropped and logged. Each verdict cites the governing rule: the card's fee
  schedule fact, plus the RBI clause in force for bank-issued cards (``rbi-cc-dc-directions-
  2025#23(5)`` for late fees, ``#23(6)`` for interest). SBI Card is an NBFC (decision
  2026-11-29): no SBI item asks about RBI compliance, so SBI cards appear only in the fee-schedule
  verdicts (annual fee, forex markup).
* **What-ifs**: which of the cardholder's cards would have earned the most on a slice of their
  spend "if all of that spend had been on that card", or how much cashback one card would have
  earned on it. Rewards follow decision 6 (merchant-scoped rules, exclusions, rupee values only
  via ``reward_point_value_inr``). A slice is used only when the answer is robust: no refunds in
  it, no cap that could bind (each capped rule earns at most half its cap over the whole slice),
  every card's rewards have a rupee value, no rule-reading ambiguity (e.g. "5% on all online
  spends" against merchants outside online shopping), and the winner leads by at least 10%
  whether points are floored per transaction or not.

Statements whose missed due date is before 2025-11-28 (when the 2022 Master Direction's rules
still applied to banks) are not used for RBI-rule verdicts.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Final

from cardpilot.agent.state import Store
from cardpilot.evaluation.golden.draft import Candidate, DraftResult
from cardpilot.evaluation.golden.llm import CallStats
from cardpilot.evaluation.golden.t2 import Rule as CatalogRule
from cardpilot.evaluation.golden.t2 import (
    exclusions,
    names_brand,
    number,
    point_value,
    rules,
)
from cardpilot.evaluation.golden.templated import (
    MONTHS,
    QUARTERS,
    CardInfo,
    Family,
    Kit,
    Period,
    Template,
    day_label,
    finish,
    inr,
    merchant_brand,
    money,
    month_period,
    picker,
    reference_questions,
    reject_reference_duplicates,
    run_llm_steps,
    sql_str,
)
from cardpilot.llm.client import LLMClient

log = logging.getLogger(__name__)

NEW_RULES_FROM: Final = date(2025, 11, 28)  # 2025 Directions in force for commercial banks
LATE_FEE_CLAUSE: Final = "rbi-cc-dc-directions-2025#23(5)"
INTEREST_CLAUSE: Final = "rbi-cc-dc-directions-2025#23(6)"
GRACE_DAYS: Final = 3
WAIVER_SAFE_EXCLUDE: Final = (
    "rent",
    "wallet",
    "emi",
    "government",
    "education",
    "insurance",
    "jewellery",
    "fuel",
)


def _fam(fid: str, desc: str, texts: Sequence[tuple[str, str]], v1: int = 2) -> Family:
    templates = tuple(
        Template(f"{fid}.{chr(97 + n)}", text, intent) for n, (text, intent) in enumerate(texts)
    )
    return Family(fid, "T5", desc, templates, tuple(t.id for t in templates[:v1]))


FAMILIES: Final[tuple[Family, ...]] = (
    _fam(
        "t5-late-fee-verdict",
        "was a late fee correct under the card's fee schedule and the RBI rule in force",
        (
            (
                "Was the late fee on my {card} statement dated {date} correct under my card's "
                "fee schedule and RBI rules?",
                "verdict (true = the charge was correct)",
            ),
            (
                "My {card} statement of {date} has a late payment charge. Was it charged "
                "correctly, going by the card's terms and RBI rules?",
                "verdict (true = the charge was correct)",
            ),
            (
                "Check the late fee on my {card} statement dated {date}: was it allowed under "
                "the fee schedule and RBI rules?",
                "verdict",
            ),
        ),
    ),
    _fam(
        "t5-late-fee-amount",
        "the late fee a statement should have carried, or the overcharge",
        (
            (
                "What late fee (before GST) should my {card} statement dated {date} have "
                "carried under the card's fee schedule and RBI rules?",
                "the correct amount (0 if none was allowed)",
            ),
            (
                "How much was I overcharged in late fees (before GST) on my {card} statement "
                "dated {date}, if at all?",
                "charged minus correct (0 if the fee was right)",
            ),
            ("What should the late fee on my {card} statement of {date} have been?", "amount"),
        ),
    ),
    _fam(
        "t5-annual-fee-verdict",
        "was an annual fee correct under the card's fee schedule (incl. its spend waiver)",
        (
            (
                "Was the annual fee charged on my {card} statement dated {date} correct under "
                "the card's fee schedule?",
                "verdict (true = the charge was correct)",
            ),
            (
                "Should my {card} have charged me the annual fee on the {date} statement, given "
                "its fee schedule and my spending?",
                "verdict (true = the fee was due)",
            ),
            ("Was I rightly billed the annual fee on my {card} statement of {date}?", "verdict"),
        ),
    ),
    _fam(
        "t5-forex-verdict",
        "was a foreign-currency markup on one purchase correct under the card's fee schedule",
        (
            (
                "Was the foreign currency markup on my {amount} purchase at {merchant} on "
                "{date}, on my {card}, charged correctly?",
                "verdict (true = the markup was correct)",
            ),
            (
                "My {card} charged a forex markup on my {amount} {merchant} purchase of {date}. "
                "Was that correct under the card's fees?",
                "verdict (true = the markup was correct)",
            ),
            (
                "Should there be a forex markup on my {amount} {merchant} purchase of {date}?",
                "verdict",
            ),
        ),
    ),
    _fam(
        "t5-interest-verdict",
        "was interest correctly charged, given the previous bill's payment and the RBI rule",
        (
            (
                "Should I have been charged any interest on my {card} statement dated {date}, "
                "given how I paid the previous bill, under the card's terms and RBI rules?",
                "verdict (true = interest was allowed)",
            ),
            (
                "My {card} statement of {date} shows a finance charge. Was charging interest "
                "correct there, under the card's terms and RBI rules?",
                "verdict (true = interest was allowed)",
            ),
            ("Was the interest on my {card} statement dated {date} legitimate?", "verdict"),
        ),
    ),
    _fam(
        "t5-whatif-best",
        "which of the cardholder's cards would have earned the most on a slice of spend",
        (
            (
                "Which of my cards would have earned the most rewards on my {category} spend "
                "in {period} if all of that spend had been on that one card?",
                "argmax card under the stated what-if (rewards in rupees)",
            ),
            (
                "If I had put all of my {category} purchases in {period} on just one of my "
                "cards, which card would have given me the most reward value?",
                "argmax card under the stated what-if",
            ),
            (
                "Looking back at my {category} spending in {period}, which of my cards should I "
                "have used for all of it to earn the most?",
                "argmax card",
            ),
        ),
    ),
    _fam(
        "t5-whatif-amount",
        "how much cashback one card would have earned on a slice of spend",
        (
            (
                "If all of my {category} spend in {period} had been on my {card}, how much "
                "cashback would it have earned?",
                "cashback under the stated what-if",
            ),
            (
                "How much cashback would my {card} have given me on all of my {category} "
                "purchases in {period} if I had used it for every one of them?",
                "cashback under the stated what-if",
            ),
            ("What would my {card} have paid back on my {category} spend in {period}?", "amount"),
        ),
    ),
)
FAMILY_BY_ID: Final = {f.id: f for f in FAMILIES}

CATEGORY_LABELS: Final[dict[str, str]] = {
    "food_delivery": "food delivery",
    "dining": "dining out",
    "grocery": "groceries",
    "fuel": "fuel",
    "online_shopping": "online shopping",
    "entertainment": "entertainment",
    "hotel": "hotel bookings",
    "airline": "airline tickets",
}


# ---------------------------------------------------------------------------------------------
# Shared record lookups
# ---------------------------------------------------------------------------------------------


@dataclass
class Charge:
    line_id: str
    line_type: str
    charged: float
    statement_id: str
    statement_date: date
    user_card_id: str
    user_id: str
    card_id: str
    related_line_id: str | None
    anomaly: str | None
    expected: float | None  # from labels.duckdb, for anomalous lines


def charges(kit: Kit, line_type: str) -> list[Charge]:
    rows = kit.query(
        "SELECT l.line_id, l.line_type, l.amount_inr, l.related_line_id, s.statement_id, "
        "s.statement_date, s.user_card_id, uc.user_id, uc.card_id "
        "FROM statement_lines l JOIN statements s ON s.statement_id = l.statement_id "
        "JOIN user_cards uc ON uc.user_card_id = s.user_card_id "
        f"WHERE l.line_type = {sql_str(line_type)} ORDER BY l.line_id"
    )
    labels = {
        r["line_id"]: r
        for r in kit.query(
            "SELECT line_id, anomaly_type, expected_inr FROM injected_anomalies", labels=True
        )
    }
    out = []
    for r in rows:
        lab = labels.get(r["line_id"])
        out.append(
            Charge(
                line_id=r["line_id"],
                line_type=r["line_type"],
                charged=money(r["amount_inr"]),
                statement_id=r["statement_id"],
                statement_date=r["statement_date"],
                user_card_id=r["user_card_id"],
                user_id=r["user_id"],
                card_id=r["card_id"],
                related_line_id=r["related_line_id"],
                anomaly=lab["anomaly_type"] if lab else None,
                expected=money(lab["expected_inr"]) if lab else None,
            )
        )
    return out


def lines_of_type(kit: Kit, statement_id: str, line_type: str) -> int:
    return int(
        kit.scalar(
            f"SELECT count(*) FROM statement_lines WHERE statement_id = {sql_str(statement_id)} "
            f"AND line_type = {sql_str(line_type)}"
        )
    )


def previous_statement(kit: Kit, ch: Charge) -> dict[str, Any] | None:
    rows = kit.query(
        "SELECT statement_id, statement_date, due_date, total_due_inr, minimum_due_inr "
        f"FROM statements WHERE user_card_id = {sql_str(ch.user_card_id)} "
        f"AND statement_date < DATE '{ch.statement_date.isoformat()}' "
        "ORDER BY statement_date DESC LIMIT 1"
    )
    return rows[0] if rows else None


def statement_before(kit: Kit, user_card_id: str, day: date) -> dict[str, Any] | None:
    rows = kit.query(
        "SELECT statement_id, statement_date, due_date, total_due_inr FROM statements "
        f"WHERE user_card_id = {sql_str(user_card_id)} "
        f"AND statement_date < DATE '{day.isoformat()}' "
        "ORDER BY statement_date DESC LIMIT 1"
    )
    return rows[0] if rows else None


def payments_for(kit: Kit, statement_id: str) -> list[dict[str, Any]]:
    return kit.query(
        "SELECT payment_id, paid_on, amount_inr FROM payments "
        f"WHERE statement_id = {sql_str(statement_id)} ORDER BY paid_on, payment_id"
    )


def paid_by(pays: Sequence[dict[str, Any]], day: date) -> float:
    return money(sum(float(p["amount_inr"]) for p in pays if p["paid_on"] <= day))


def slab_fee(slabs: Sequence[dict[str, Any]], outstanding: float) -> tuple[float, float | None]:
    """The slab fee for an amount outstanding after the due date (a slab covers amounts up to
    and including its maximum), and the distance to the nearest slab boundary."""
    if outstanding <= 0:
        return 0.0, None
    ordered = sorted(slabs, key=lambda s: number(s.get("min_due_inr")) or 0)
    gap = min(
        (abs(outstanding - m) for s in ordered if (m := number(s.get("max_due_inr"))) is not None),
        default=None,
    )
    for s in ordered:
        top = number(s.get("max_due_inr"))
        if top is None or outstanding <= top:
            return float(number(s.get("fee_inr")) or 0), gap
    return float(number(ordered[-1].get("fee_inr")) or 0), gap


def fee_fact_evidence(kit: Kit, card: CardInfo, field_name: str) -> tuple[list[str], list[str]]:
    """(``kg:`` ids, ``chunk:`` ids) for a card's fee-schedule fact (a single fact required)."""
    facts = card.of(field_name)
    if len(facts) != 1:
        raise ValueError(f"{card.card_id}: expected one {field_name} fact, got {len(facts)}")
    fact = facts[0]
    label = "Term" if field_name in ("interest_free_period_days", "min_amount_due") else "Fee"
    if field_name == "annual_fee_waiver":  # attached to the annual-fee Fee node in the graph
        fact = card.of("annual_fee_inr")[0]
    return [f"kg:{label}:{fact.fact_id}"], [f"chunk:{c}" for c in kit.fact_chunks(facts[0])[:2]]


def clause_evidence(kit: Kit, key: str) -> list[str]:
    return [f"kg:Clause:{key}"] + [f"chunk:{c}" for c in kit.clause_chunks(key)[:2]]


@dataclass
class Item:
    family: str
    variant: int
    user_id: str
    slots: dict[str, str]
    keep: list[str]
    value: Any
    value_type: str
    answer: str
    evidence_ids: list[str]
    stores: list[str]
    computation: dict[str, Any]


# ---------------------------------------------------------------------------------------------
# Late fees
# ---------------------------------------------------------------------------------------------


def late_fee_case(kit: Kit, ch: Charge) -> dict[str, Any] | None:
    """Re-derive a late fee from the records and the card's slabs; None if unusable."""
    card = kit.cards.get(ch.card_id)
    if card is None or not card.is_bank or lines_of_type(kit, ch.statement_id, "late_fee") != 1:
        return None
    prev = previous_statement(kit, ch)
    if prev is None or prev["due_date"] < NEW_RULES_FROM:
        return None
    slabs_fact = card.of("late_payment_fee_slabs")
    if len(slabs_fact) != 1 or not isinstance(slabs_fact[0].value, list):
        return None
    pays = payments_for(kit, prev["statement_id"])
    due: date = prev["due_date"]
    by_due = paid_by(pays, due)
    by_grace = paid_by(pays, due + timedelta(days=GRACE_DAYS))
    mad = money(prev["minimum_due_inr"])
    outstanding = round(money(prev["total_due_inr"]) - by_due, 2)
    fee_allowed = by_grace < mad
    slab, gap = slab_fee(slabs_fact[0].value, outstanding)
    if gap is not None and gap < 1:
        return None  # too close to a slab boundary to be a clean question
    expected = slab if fee_allowed else 0.0
    labelled = ch.expected if ch.anomaly else ch.charged
    if abs(expected - (labelled or 0)) > 0.005:
        log.warning(
            "late fee %s: re-derived %.2f, label %.2f; dropped", ch.line_id, expected, labelled or 0
        )
        return None
    return {
        "card": card,
        "prev": prev,
        "payments": pays,
        "paid_by_due": by_due,
        "paid_by_grace": by_grace,
        "mad": mad,
        "outstanding": outstanding,
        "expected": expected,
        "fee_allowed": fee_allowed,
    }


def late_fee_item(kit: Kit, ch: Charge, case: dict[str, Any], family: str, variant: int) -> Item:
    card: CardInfo = case["card"]
    prev = case["prev"]
    due: date = prev["due_date"]
    correct = abs(ch.charged - case["expected"]) <= 0.005
    paid = (
        f"by the {day_label(due)} due date you had paid {inr(case['paid_by_due'], paise=True)}, "
        f"and {inr(case['paid_by_grace'], paise=True)} within 3 days of it, against a minimum due "
        f"of {inr(case['mad'], paise=True)}; {inr(case['outstanding'], paise=True)} was "
        "outstanding after the due date"
    )
    if correct:
        why = (
            f"Yes. {paid[0].upper() + paid[1:]}, so a late fee was allowed (more than 3 days past "
            f"due), and {inr(ch.charged)} is the card's slab for that outstanding amount."
        )
    elif not case["fee_allowed"]:
        why = (
            f"No. {paid[0].upper() + paid[1:]}. The minimum was paid within 3 days of the due "
            f"date, so RBI's rule (2025 Directions ¶23(5)) allows no late fee; {inr(ch.charged)} "
            "was charged."
        )
    else:
        size = "larger" if ch.charged > case["expected"] else "smaller"
        why = (
            f"No. {paid[0].upper() + paid[1:]}. The fee should be {inr(case['expected'])}, the "
            f"card's slab for the amount outstanding after the due date, but {inr(ch.charged)} "
            f"was charged (the slab for a {size} amount)."
        )
    if family == "t5-late-fee-amount" and variant == 1 and ch.charged < case["expected"]:
        variant = 0  # "overcharged" only reads naturally when the charge was not too low
    if family == "t5-late-fee-verdict":
        value: Any = correct
        value_type = "bool"
        answer = why
    elif variant == 0:
        value, value_type = case["expected"], "number"
        answer = f"{inr(case['expected'], paise=True)} (before GST). " + why
    else:
        value, value_type = round(ch.charged - case["expected"], 2), "number"
        answer = f"{inr(value, paise=True)} (before GST). " + why
    kg, chunks = fee_fact_evidence(kit, card, "late_payment_fee_slabs")
    evidence = [
        f"sql:statement_lines:{ch.line_id}",
        f"sql:statements:{ch.statement_id}",
        f"sql:statements:{prev['statement_id']}",
        *[f"sql:payments:{p['payment_id']}" for p in case["payments"]],
        *kg,
        *clause_evidence(kit, LATE_FEE_CLAUSE),
        *chunks,
    ]
    date_text = day_label(ch.statement_date)
    return Item(
        family,
        variant,
        ch.user_id,
        {"card": card.short, "date": date_text},
        [card.short, date_text],
        value,
        value_type,
        answer,
        evidence,
        ["sql", "graph", "vector"],
        {
            "charge": {
                "line_id": ch.line_id,
                "charged": ch.charged,
                "statement_id": ch.statement_id,
            },
            "previous_statement": {
                "statement_id": prev["statement_id"],
                "due_date": str(due),
                "total_due": money(prev["total_due_inr"]),
                "minimum_due": case["mad"],
            },
            "paid_by_due": case["paid_by_due"],
            "paid_by_due_plus_3": case["paid_by_grace"],
            "outstanding_after_due": case["outstanding"],
            "expected_fee": case["expected"],
            "label": ch.anomaly or "none (clean line)",
            "rule": "late fee only if paid < MAD by due + 3 days; slab on (previous total due - "
            "payments by due date); RBI 2025 Directions ¶23(5)",
        },
    )


# ---------------------------------------------------------------------------------------------
# Annual fees, forex markups, interest
# ---------------------------------------------------------------------------------------------


def anniversary_in(opened: date, start: date, end: date) -> date | None:
    for years in range(1, 30):
        try:
            day = opened.replace(year=opened.year + years)
        except ValueError:
            day = opened.replace(year=opened.year + years, day=28)
        if start <= day <= end:
            return day
        if day > end:
            return None
    return None


def annual_fee_case(kit: Kit, ch: Charge) -> dict[str, Any] | None:
    card = kit.cards.get(ch.card_id)
    if card is None or lines_of_type(kit, ch.statement_id, "annual_fee") != 1:
        return None
    fees = card.of("annual_fee_inr")
    if len(fees) != 1 or abs((number(fees[0].value) or 0) - ch.charged) > 0.005:
        return None
    st = kit.query(
        "SELECT s.period_start, s.period_end, uc.opened_on FROM statements s JOIN user_cards uc "
        f"ON uc.user_card_id = s.user_card_id WHERE s.statement_id = {sql_str(ch.statement_id)}"
    )[0]
    anniv = anniversary_in(st["opened_on"], st["period_start"], st["period_end"])
    if anniv is None:
        return None
    waivers = card.of("annual_fee_waiver")
    if ch.anomaly == "annual_fee_despite_waiver":
        if len(waivers) != 1 or not isinstance(waivers[0].value, dict):
            return None
        threshold = number(waivers[0].value.get("spend_inr"))
        if threshold is None:
            return None
        start = max(date(anniv.year - 1, anniv.month, min(anniv.day, 28)), MONTHS[0])
        excluded = ", ".join(sql_str(c) for c in WAIVER_SAFE_EXCLUDE)
        spend = money(
            kit.scalar(
                "SELECT COALESCE(SUM(t.amount_inr), 0) FROM transactions t JOIN merchants m "
                "ON m.merchant_id = t.merchant_id "
                f"WHERE t.user_card_id = {sql_str(ch.user_card_id)} "
                f"AND t.txn_at >= DATE '{start.isoformat()}' "
                f"AND t.txn_at < DATE '{anniv.isoformat()}' "
                f"AND m.category NOT IN ({excluded})"
            )
        )
        if spend < 1.1 * threshold:
            return None  # the waiver must be met even under the strictest exclusions
        return {
            "card": card,
            "anniversary": anniv,
            "threshold": threshold,
            "spend": spend,
            "correct": False,
            "waiver_start": start,
        }
    if ch.anomaly is None and not waivers:
        return {
            "card": card,
            "anniversary": anniv,
            "threshold": None,
            "spend": None,
            "correct": True,
        }
    return None


def annual_fee_item(kit: Kit, ch: Charge, case: dict[str, Any], variant: int) -> Item:
    card: CardInfo = case["card"]
    if case["correct"]:
        answer = (
            f"Yes. The {card.short}'s annual fee is {inr(ch.charged)} (plus GST) from the second "
            f"year, charged at the card anniversary ({day_label(case['anniversary'])}), and its "
            "fee schedule states no spend-based waiver."
        )
        kg, chunks = fee_fact_evidence(kit, card, "annual_fee_inr")
    else:
        answer = (
            f"No. You spent at least {inr(case['spend'], paise=True)} on the card between "
            f"{day_label(case['waiver_start'])} and the {day_label(case['anniversary'])} "
            f"anniversary (net of refunds, leaving out rent, wallet, EMI, government, education, "
            f"insurance, jewellery and fuel), above the {inr(case['threshold'])} that waives the "
            f"annual fee, so the {inr(ch.charged)} fee should not have been charged."
        )
        kg, chunks = fee_fact_evidence(kit, card, "annual_fee_waiver")
        _, fee_chunks = fee_fact_evidence(kit, card, "annual_fee_inr")
        chunks = list(dict.fromkeys(chunks + fee_chunks))
    date_text = day_label(ch.statement_date)
    return Item(
        "t5-annual-fee-verdict",
        variant,
        ch.user_id,
        {"card": card.short, "date": date_text},
        [card.short, date_text],
        case["correct"],
        "bool",
        answer,
        [f"sql:statement_lines:{ch.line_id}", f"sql:statements:{ch.statement_id}", *kg, *chunks],
        ["sql", "graph", "vector"],
        {
            "charge": {
                "line_id": ch.line_id,
                "charged": ch.charged,
                "statement_id": ch.statement_id,
            },
            "anniversary": str(case["anniversary"]),
            "waiver_threshold": case["threshold"],
            "eligible_spend_in_window_strict": case["spend"],
            "label": ch.anomaly or "none (clean line; card has no spend waiver)",
            "rule": "annual fee due at the anniversary unless the waiver spend was met",
        },
    )


def forex_case(kit: Kit, ch: Charge) -> dict[str, Any] | None:
    card = kit.cards.get(ch.card_id)
    if card is None or not ch.related_line_id:
        return None
    rows = kit.query(
        "SELECT t.txn_id, t.txn_at, t.amount_inr, t.is_international, t.original_currency, m.name "
        "FROM statement_lines p JOIN transactions t ON t.txn_id = p.txn_id "
        "JOIN merchants m ON m.merchant_id = t.merchant_id "
        f"WHERE p.line_id = {sql_str(ch.related_line_id)}"
    )
    if len(rows) != 1:
        return None
    txn = rows[0]
    pct_facts = card.of("forex_markup_pct")
    if len(pct_facts) != 1:
        return None
    pct = number(pct_facts[0].value)
    if pct is None:
        return None
    # the purchase must be unique by (card, merchant, day, amount) so the question names it
    same = int(
        kit.scalar(
            f"SELECT count(*) FROM transactions WHERE user_card_id = {sql_str(ch.user_card_id)} "
            "AND merchant_id = (SELECT merchant_id FROM transactions "
            f"WHERE txn_id = {sql_str(txn['txn_id'])}) "
            f"AND CAST(txn_at AS DATE) = DATE '{txn['txn_at'].date().isoformat()}' "
            f"AND amount_inr = {money(txn['amount_inr']):.2f}"
        )
    )
    if same != 1:
        return None
    expected = (
        round(money(txn["amount_inr"]) * pct / 100 + 1e-9, 2) if txn["is_international"] else 0.0
    )
    correct = abs(expected - ch.charged) <= 0.011
    if correct != (ch.anomaly is None):
        log.warning(
            "forex %s: re-derived verdict %s disagrees with the label %s",
            ch.line_id,
            correct,
            ch.anomaly,
        )
        return None
    if ch.anomaly not in (None, "forex_markup_on_domestic"):
        return None
    return {"card": card, "txn": txn, "pct": pct, "expected": expected, "correct": correct}


def forex_item(kit: Kit, ch: Charge, case: dict[str, Any], variant: int) -> Item:
    card: CardInfo = case["card"]
    txn = case["txn"]
    amount = inr(money(txn["amount_inr"]), paise=True)
    merchant = txn["name"]
    day = day_label(txn["txn_at"].date())
    if case["correct"]:
        answer = (
            f"Yes. It was an international ({txn['original_currency']}) purchase, and "
            f"{inr(ch.charged, paise=True)} is the card's {case['pct']:g}% foreign currency markup "
            f"on {amount}."
        )
    else:
        answer = (
            f"No. The purchase at {merchant} was a domestic INR transaction, and the card's "
            f"{case['pct']:g}% markup applies only to foreign-currency transactions, so the "
            f"{inr(ch.charged, paise=True)} markup should not have been charged."
        )
    kg, chunks = fee_fact_evidence(kit, card, "forex_markup_pct")
    return Item(
        "t5-forex-verdict",
        variant,
        ch.user_id,
        {"card": card.short, "amount": amount, "merchant": merchant, "date": day},
        [card.short, amount, merchant, day],
        case["correct"],
        "bool",
        answer,
        [
            f"sql:statement_lines:{ch.line_id}",
            f"sql:statement_lines:{ch.related_line_id}",
            f"sql:transactions:{txn['txn_id']}",
            *kg,
            *chunks,
        ],
        ["sql", "graph", "vector"],
        {
            "charge": {"line_id": ch.line_id, "charged": ch.charged},
            "purchase": {
                "txn_id": txn["txn_id"],
                "amount": money(txn["amount_inr"]),
                "is_international": bool(txn["is_international"]),
                "currency": txn["original_currency"],
            },
            "markup_pct": case["pct"],
            "expected_markup": case["expected"],
            "label": ch.anomaly or "none (clean line)",
            "rule": "markup = pct x amount on foreign-currency purchases only",
        },
    )


def interest_case(kit: Kit, ch: Charge) -> dict[str, Any] | None:
    card = kit.cards.get(ch.card_id)
    if (
        card is None
        or not card.is_bank
        or lines_of_type(kit, ch.statement_id, "finance_charge") != 1
    ):
        return None
    prev = previous_statement(kit, ch)
    if prev is None or prev["due_date"] < NEW_RULES_FROM:
        return None
    pays = payments_for(kit, prev["statement_id"])
    by_due = paid_by(pays, prev["due_date"])
    total = money(prev["total_due_inr"])
    paid_in_full = by_due >= total - 0.005
    if paid_in_full == (ch.anomaly is None):
        log.warning(
            "interest %s: paid_in_full=%s disagrees with the label %s",
            ch.line_id,
            paid_in_full,
            ch.anomaly,
        )
        return None
    if ch.anomaly not in (None, "interest_despite_full_payment"):
        return None
    if paid_in_full:  # the bill before must be paid in full too, or residual interest is arguable
        before = statement_before(kit, ch.user_card_id, prev["statement_date"])
        if before is not None and (
            paid_by(payments_for(kit, before["statement_id"]), before["due_date"])
            < money(before["total_due_inr"]) - 0.005
        ):
            return None
    elif by_due >= 0.5 * total:
        return None  # keep clear cases: well under the total paid by the due date
    return {
        "card": card,
        "prev": prev,
        "payments": pays,
        "paid_by_due": by_due,
        "total": total,
        "allowed": not paid_in_full,
    }


def interest_item(kit: Kit, ch: Charge, case: dict[str, Any], variant: int) -> Item:
    card: CardInfo = case["card"]
    prev = case["prev"]
    due = day_label(prev["due_date"])
    if case["allowed"]:
        answer = (
            f"Yes. By the {due} due date you had paid {inr(case['paid_by_due'], paise=True)} of "
            f"the previous statement's {inr(case['total'], paise=True)} total, so the "
            "interest-free "
            "period was lost and interest on the outstanding amount was allowed."
        )
    else:
        answer = (
            f"No. You paid the previous statement's full {inr(case['total'], paise=True)} by its "
            f"{due} due date, so no interest should apply; {inr(ch.charged, paise=True)} was "
            "charged."
        )
    kg_term, chunks = fee_fact_evidence(kit, card, "interest_free_period_days")
    kg_fee, fee_chunks = fee_fact_evidence(kit, card, "finance_charge_monthly_pct")
    date_text = day_label(ch.statement_date)
    return Item(
        "t5-interest-verdict",
        variant,
        ch.user_id,
        {"card": card.short, "date": date_text},
        [card.short, date_text],
        case["allowed"],
        "bool",
        answer,
        [
            f"sql:statement_lines:{ch.line_id}",
            f"sql:statements:{ch.statement_id}",
            f"sql:statements:{prev['statement_id']}",
            *[f"sql:payments:{p['payment_id']}" for p in case["payments"]],
            *kg_term,
            *kg_fee,
            *clause_evidence(kit, INTEREST_CLAUSE),
            *chunks,
            *fee_chunks,
        ],
        ["sql", "graph", "vector"],
        {
            "charge": {
                "line_id": ch.line_id,
                "charged": ch.charged,
                "statement_id": ch.statement_id,
            },
            "previous_statement": {
                "statement_id": prev["statement_id"],
                "due_date": str(prev["due_date"]),
                "total_due": case["total"],
            },
            "paid_by_due": case["paid_by_due"],
            "label": ch.anomaly or "none (clean line)",
            "rule": "interest only when the previous total due was not paid in full by its due "
            "date; RBI 2025 Directions ¶23(6)",
        },
    )


# ---------------------------------------------------------------------------------------------
# What-ifs
# ---------------------------------------------------------------------------------------------

EARNED_CAP_UNITS: Final = ("inr", "cashpoints", "points", "fuel points", "reward points", "miles")


@dataclass
class Earn:
    exact: float  # rupees, points floored per transaction (cashback floored to the paisa)
    simple: float  # rupees, no flooring
    rules: list[str]  # fact ids of the rules used
    term: str | None  # fact id of the point-value term, if used
    cashback_only: bool
    problem: str | None


def card_earn(card: CardInfo, txns: Sequence[dict[str, Any]]) -> Earn:
    value, term = point_value(card)
    excl = exclusions(card)
    card_rules = rules(card)
    used: dict[str, CatalogRule] = {}
    per_rule_exact: dict[str, float] = {}
    per_rule_spend: dict[str, float] = {}
    per_rule_units: dict[str, float] = {}
    exact = simple = 0.0
    cashback_only = True
    for t in txns:
        amount = float(t["amount_inr"])
        brand = merchant_brand(t["name"])
        named = [
            r for r in card_rules if r.merchants and any(names_brand(m, brand) for m in r.merchants)
        ]
        if named:
            if len({(r.rate, r.per_inr, r.earn_type) for r in named}) > 1:
                return Earn(0, 0, [], None, False, f"two rules name {brand}")
            rule: CatalogRule | None = named[0]
        elif t["category"] in excl:
            rule = None
        else:
            rule = next(
                (r for r in card_rules if not r.merchants and r.category == t["category"]), None
            )
            rule = rule or next(
                (r for r in card_rules if not r.merchants and r.category == "all_other"), None
            )
        if rule is None:
            continue
        fid = rule.fact.fact_id
        used[fid] = rule
        if rule.earn_type == "cashback" and rule.per_inr is None:
            e_exact = math.floor(amount * 100 * rule.rate / 100) / 100
            e_simple = amount * rule.rate / 100
            units = e_exact
        else:
            cashback_only = False
            if not rule.per_inr or value is None:
                return Earn(0, 0, [], None, False, f"{card.card_id}: points without a rupee value")
            pts = math.floor(amount / rule.per_inr) * rule.rate
            units = pts
            e_exact = pts * value
            e_simple = amount / rule.per_inr * rule.rate * value
        exact += e_exact
        simple += e_simple
        per_rule_exact[fid] = per_rule_exact.get(fid, 0) + e_exact
        per_rule_spend[fid] = per_rule_spend.get(fid, 0) + amount
        per_rule_units[fid] = per_rule_units.get(fid, 0) + units
    for fid, rule in used.items():
        if rule.cap is None:
            continue
        unit = (rule.cap_unit or "").strip().lower()
        if unit == "inr spend":
            load = per_rule_spend[fid]
        elif unit in EARNED_CAP_UNITS:
            load = per_rule_units[fid]
        else:
            return Earn(0, 0, [], None, False, f"{fid}: unknown cap unit {rule.cap_unit!r}")
        if load > 0.5 * rule.cap:
            return Earn(
                0, 0, [], None, False, f"{fid}: cap could bind ({load:.0f} of {rule.cap:g})"
            )
    uses_points = any(not (r.earn_type == "cashback" and r.per_inr is None) for r in used.values())
    return Earn(
        round(exact, 2),
        round(simple, 2),
        sorted(used),
        term.fact_id if (term is not None and uses_points) else None,
        cashback_only,
        None,
    )


def _purchases(txns: Sequence[Any]) -> str:
    return f"{len(txns)} purchase{'s' if len(txns) != 1 else ''}"


def slice_txns(kit: Kit, user: str, category: str, period: Period) -> list[dict[str, Any]] | None:
    rows = kit.query(
        "SELECT t.txn_id, t.amount_inr, t.user_card_id, m.name, m.category, m.is_online "
        "FROM transactions t JOIN user_cards uc ON uc.user_card_id = t.user_card_id "
        "JOIN merchants m ON m.merchant_id = t.merchant_id "
        f"WHERE uc.user_id = {sql_str(user)} AND m.category = {sql_str(category)} AND "
        f"{period.sql('t.txn_at')} ORDER BY t.txn_at, t.txn_id"
    )
    if not rows or any(float(r["amount_inr"]) <= 0 for r in rows):
        return None  # refunds make "net" vs "gross" readings differ
    return rows


def whatif_case(kit: Kit, user: str, category: str, period: Period) -> dict[str, Any] | None:
    ucs = kit.user_cards(user)
    if len(ucs) < 2 or len({u["card_id"] for u in ucs}) != len(ucs):
        return None
    txns = slice_txns(kit, user, category, period)
    if txns is None or sum(float(t["amount_inr"]) for t in txns) < 1000:
        return None
    cards = [kit.cards[u["card_id"]] for u in ucs if u["card_id"] in kit.cards]
    if len(cards) != len(ucs):
        return None
    # "5% on all online spends"-style category rules are ambiguous for online merchants that sit
    # in other categories; skip such slices.
    if (
        category != "online_shopping"
        and any(t["is_online"] for t in txns)
        and any(
            not r.merchants and r.category == "online_shopping" for c in cards for r in rules(c)
        )
    ):
        return None
    earns = {c.card_id: card_earn(c, txns) for c in cards}
    if any(e.problem for e in earns.values()):
        return None
    return {"ucs": ucs, "cards": cards, "txns": txns, "earns": earns}


def whatif_best_item(
    kit: Kit, user: str, category: str, period: Period, case: dict[str, Any], variant: int
) -> Item | None:
    earns: dict[str, Earn] = case["earns"]
    by_exact = sorted(earns, key=lambda c: earns[c].exact, reverse=True)
    by_simple = sorted(earns, key=lambda c: earns[c].simple, reverse=True)
    win = by_exact[0]
    if by_simple[0] != win or earns[win].exact < 20:
        return None
    for key in ("exact", "simple"):
        top, second = (
            getattr(earns[c], key) for c in (by_exact if key == "exact" else by_simple)[:2]
        )
        if top < 1.1 * second:
            return None
    total = money(sum(float(t["amount_inr"]) for t in case["txns"]))
    label = CATEGORY_LABELS[category]
    parts = "; ".join(f"{kit.cards[c].short} {inr(earns[c].exact, paise=True)}" for c in by_exact)
    answer = (
        f"The {kit.cards[win].short}. If all {inr(total, paise=True)} of your {label} spend in "
        f"{period.label} ({_purchases(case['txns'])}) had been on one card, the rewards would "
        f"have been worth: {parts}."
    )
    evidence = [f"sql:user_cards:{u['user_card_id']}" for u in case["ucs"]]
    for c in by_exact:
        evidence += [f"kg:RewardRule:{f}" for f in earns[c].rules]
        if earns[c].term:
            evidence.append(f"kg:Term:{earns[c].term}")
    return Item(
        "t5-whatif-best",
        variant,
        user,
        {"category": label, "period": period.label},
        [period.keep, label, "all of that spend" if variant == 0 else "all of my"],
        win,
        "text",
        answer,
        evidence,
        ["sql", "graph"],
        {
            "slice": {
                "category": category,
                "period": [str(period.start), str(period.end)],
                "purchases": len(case["txns"]),
                "spend": total,
            },
            "rupee_value_exact": {c: earns[c].exact for c in by_exact},
            "rupee_value_unfloored": {c: earns[c].simple for c in by_exact},
            "rule": "each card's rewards on every purchase of the slice (merchant rule, else "
            "category rule, else base rate; 0 if excluded); points x reward_point_value_inr; "
            "winner leads by >= 10% floored or not; no cap reaches half its limit; no refunds",
        },
    )


def whatif_amount_item(
    kit: Kit, user: str, category: str, period: Period, case: dict[str, Any], variant: int
) -> Item | None:
    earns: dict[str, Earn] = case["earns"]
    if category == "fuel":  # fuel cards bundle the surcharge waiver into "cashback" claims
        return None
    pick = [
        c
        for c in sorted(earns)
        if earns[c].cashback_only
        and earns[c].exact >= 20
        and abs(earns[c].exact - earns[c].simple) <= 0.002 * earns[c].exact
        # the card must not be the one that already paid for all of it (a real what-if)
    ]
    if not pick:
        return None
    rng = picker(f"t5-amount:{user}:{category}:{period.label}")
    card_id = rng.choice(pick)
    used_cards = {t["user_card_id"] for t in case["txns"]}
    own = next(u["user_card_id"] for u in case["ucs"] if u["card_id"] == card_id)
    if used_cards == {own}:
        return None
    e = earns[card_id]
    total = money(sum(float(t["amount_inr"]) for t in case["txns"]))
    label = CATEGORY_LABELS[category]
    name = kit.cards[card_id].short
    answer = (
        f"{inr(e.exact, paise=True)}: the {name}'s cashback on all {inr(total, paise=True)} of "
        f"your {label} purchases in {period.label} ({_purchases(case['txns'])}), no cap reached."
    )
    evidence = [f"sql:user_cards:{u['user_card_id']}" for u in case["ucs"]] + [
        f"kg:RewardRule:{f}" for f in e.rules
    ]
    return Item(
        "t5-whatif-amount",
        variant,
        user,
        {"category": label, "period": period.label, "card": name},
        [period.keep, label, name, "all of"],
        e.exact,
        "number",
        answer,
        evidence,
        ["sql", "graph"],
        {
            "slice": {
                "category": category,
                "period": [str(period.start), str(period.end)],
                "purchases": len(case["txns"]),
                "spend": total,
            },
            "card_id": card_id,
            "cashback_exact": e.exact,
            "cashback_unfloored": e.simple,
            "rule": "cashback per purchase (merchant rule, else category rule, else base rate; "
            "0 if excluded), floored to the paisa; no cap reaches half its limit; no refunds",
        },
    )


# ---------------------------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------------------------

QUOTA: Final[dict[str, dict[str, int]]] = {
    # family -> {pool: how many}
    "t5-late-fee-verdict": {
        "late_fee_despite_on_time_payment": 4,
        "wrong_late_fee_slab": 3,
        "clean": 5,
    },
    "t5-late-fee-amount": {
        "late_fee_despite_on_time_payment": 2,
        "wrong_late_fee_slab": 2,
        "clean": 2,
    },
    "t5-annual-fee-verdict": {"annual_fee_despite_waiver": 5, "clean": 3},
    "t5-forex-verdict": {"forex_markup_on_domestic": 5, "clean": 4},
    "t5-interest-verdict": {"interest_despite_full_payment": 5, "clean": 4},
}
WHATIF_SLICES: Final = [
    (cat, period)
    for period in (*QUARTERS, *(month_period(m) for m in MONTHS[2:9:2]))
    for cat in (
        "food_delivery",
        "dining",
        "grocery",
        "online_shopping",
        "entertainment",
        "fuel",
        "hotel",
        "airline",
    )
]
WHATIF_BEST: Final = 9
WHATIF_AMOUNT: Final = 6


def _pool(kit: Kit, line_type: str, label: str, seed: str) -> list[Charge]:
    found = [c for c in charges(kit, line_type) if (c.anomaly or "clean") == label]
    picker(seed).shuffle(found)
    return found


def verdict_items(kit: Kit, used_users: set[str]) -> list[Item]:
    out: list[Item] = []
    used_lines: set[str] = set()
    plan = [
        ("t5-late-fee-verdict", "late_fee", late_fee_case),
        ("t5-late-fee-amount", "late_fee", late_fee_case),
        ("t5-annual-fee-verdict", "annual_fee", annual_fee_case),
        ("t5-forex-verdict", "forex_markup", forex_case),
        ("t5-interest-verdict", "finance_charge", interest_case),
    ]
    for family, line_type, make_case in plan:
        n_item = 0
        cards_used: set[str] = set()  # prefer a different card for every item of a family
        for label, quota in QUOTA[family].items():
            taken = 0
            pool = _pool(kit, line_type, label, f"t5:{family}:{label}")
            tried: set[str] = set()
            while taken < quota:
                fresh = (c for c in pool if c.line_id not in tried and c.card_id not in cards_used)
                ch = next(fresh, None) or next((c for c in pool if c.line_id not in tried), None)
                if ch is None:
                    break
                tried.add(ch.line_id)
                if ch.line_id in used_lines or ch.user_id in used_users:
                    continue
                if (
                    label == "clean"
                    and family == "t5-annual-fee-verdict"
                    and kit.cards[ch.card_id].of("annual_fee_waiver")
                ):
                    continue
                case = make_case(kit, ch)
                if case is None:
                    continue
                variant = n_item % 2
                if family.startswith("t5-late-fee"):
                    item = late_fee_item(kit, ch, case, family, variant)
                elif family == "t5-annual-fee-verdict":
                    item = annual_fee_item(kit, ch, case, variant)
                elif family == "t5-forex-verdict":
                    item = forex_item(kit, ch, case, variant)
                else:
                    item = interest_item(kit, ch, case, variant)
                out.append(item)
                used_lines.add(ch.line_id)
                used_users.add(ch.user_id)
                cards_used.add(ch.card_id)
                taken += 1
                n_item += 1
            if taken < quota:
                log.warning("T5 %s/%s: only %d of %d instances", family, label, taken, quota)
    return out


def whatif_items(kit: Kit, used_users: set[str]) -> list[Item]:
    out: list[Item] = []
    users = list(kit.user_ids)
    picker("t5:whatif:users").shuffle(users)
    slices = list(WHATIF_SLICES)
    picker("t5:whatif:slices").shuffle(slices)
    best = amount = 0
    used_slices: set[tuple[str, str]] = set()
    for user in users:
        if best >= WHATIF_BEST and amount >= WHATIF_AMOUNT:
            break
        if user in used_users:
            continue
        for category, period in slices:
            if (category, period.label) in used_slices:
                continue
            case = whatif_case(kit, user, category, period)
            if case is None:
                continue
            item = None
            if best < WHATIF_BEST:
                item = whatif_best_item(kit, user, category, period, case, best % 2)
                if item is not None:
                    best += 1
            if item is None and amount < WHATIF_AMOUNT:
                item = whatif_amount_item(kit, user, category, period, case, amount % 2)
                if item is not None:
                    amount += 1
            if item is not None:
                out.append(item)
                used_users.add(user)
                used_slices.add((category, period.label))
                break
    if best < WHATIF_BEST or amount < WHATIF_AMOUNT:
        log.warning("T5 what-ifs: %d best-card, %d amount items", best, amount)
    return out


STORE_PREFIXES: Final[tuple[tuple[Store, str], ...]] = (
    ("sql", "sql:"),
    ("graph", "kg:"),
    ("vector", "chunk:"),
)


def evidence_stores(it: Item) -> list[Store]:
    """The item's stores that actually hold some of its gold evidence."""
    return [
        st
        for st, prefix in STORE_PREFIXES
        if st in it.stores and any(e.startswith(prefix) for e in it.evidence_ids)
    ]


def make_candidates(kit: Kit) -> list[Candidate]:
    used: set[str] = set()
    items = verdict_items(kit, used) + whatif_items(kit, used)
    out = []
    for n, it in enumerate(items, 1):
        fam = FAMILY_BY_ID[it.family]
        template = fam.template(fam.v1[it.variant])
        text = template.text.format(**it.slots)
        labels = (
            {it.value: kit.cards[it.value].name}
            if isinstance(it.value, str) and it.value in kit.cards
            else {}
        )
        meta: dict[str, Any] = {
            "family": it.family,
            "user_id": it.user_id,
            "template_text": text,
            "template_intent": f"{fam.description}: {template.intent}",
            "keep": list(dict.fromkeys(it.keep)),
            "computation": it.computation,
            "gold_source": "warehouse + catalog (+ labels.duckdb for which charges are wrong)",
        }
        if labels:
            meta["value_labels"] = labels
        out.append(
            Candidate(
                local_id=f"t5-{n:03d}",
                type="T5",
                question=text,
                answer=it.answer,
                value=it.value,
                value_type=it.value_type,  # type: ignore[arg-type]
                evidence_ids=list(dict.fromkeys(it.evidence_ids)),
                # the stores that hold the gold evidence (a fee fact whose quote is not located
                # in the chunks leaves the item without vector evidence)
                stores=evidence_stores(it),
                template_id=template.id,
                meta=meta,
            )
        )
    return out


def build_t5(
    client: LLMClient | None,
    kit: Kit,
    stats: CallStats | None = None,
    *,
    draft_dir: Any = None,
    critic: bool = True,
) -> DraftResult:
    stats = stats or CallStats()
    candidates = make_candidates(kit)
    refs = reference_questions(draft_dir, "T5")
    reject_reference_duplicates(candidates, refs)
    run_llm_steps(client, "T5", candidates, stats, critic=critic)
    reject_reference_duplicates(candidates, refs)
    return finish("T5", candidates, kit)
