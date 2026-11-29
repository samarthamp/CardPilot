"""T3 aggregation builder: templated questions over one cardholder's records, gold by SQL.

Every gold value comes from a hand-written query run directly on the warehouse (read-only), never
via text-to-SQL (decision 9). The exact SQL that produced the value is stored in
``meta.gold_sql`` (literals inlined), so the gold is reproducible by re-running it.

Conventions:

* Windows use complete months only, Oct 2025 - Aug 2026 (Sep 2026 is partial); quarters are
  calendar quarters, so only Q4 2025, Q1 2026 and Q2 2026 are complete.
* "Spend" is net of refunds (``SUM(amount_inr)`` by ``txn_at``); the "gross" family says so.
* Fee totals say "including GST" or "excluding GST"; a fee's GST is the ``gst`` line whose
  ``related_line_id`` points at it. Fee periods are by statement date.
* Questions are checked against the text-to-SQL few-shot bank (``sql_examples.yaml``) and the
  other drafts for near-duplicates.

Evidence: the warehouse records the answer rests on, when there are at most
:data:`MAX_RECORDS` of them (``sql:transactions:…`` / ``sql:statement_lines:…``); otherwise the
cardholder's cards involved (``sql:user_cards:…``). ``meta.user_id`` scopes the question.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Final

from cardpilot.evaluation.golden.draft import Candidate, DraftResult
from cardpilot.evaluation.golden.llm import CallStats
from cardpilot.evaluation.golden.templated import (
    MONTHS,
    QUARTERS,
    Family,
    Kit,
    Period,
    Template,
    check_period,
    finish,
    inr,
    merchant_brand,
    money,
    month_period,
    picker,
    range_period,
    reference_questions,
    reject_reference_duplicates,
    run_llm_steps,
    sql_str,
)
from cardpilot.llm.client import LLMClient

log = logging.getLogger(__name__)

MAX_RECORDS: Final = 25
MIN_AMOUNT: Final = 500.0  # a spend total below this is too small to be a good question

CATEGORY_LABELS: Final[dict[str, str]] = {
    "grocery": "groceries",
    "dining": "dining out",
    "fuel": "fuel",
    "food_delivery": "food delivery",
    "entertainment": "entertainment",
    "utilities": "utility bills",
    "insurance": "insurance premiums",
    "online_shopping": "online shopping",
    "rent": "rent",
    "education": "education",
    "jewellery": "jewellery",
    "travel": "travel",
    "airline": "airline tickets",
    "hotel": "hotels",
    "telecom": "mobile and DTH recharges",
    "government": "government payments",
    "emi": "EMI payments",
    "wallet": "wallet loads",
}
# Categories whose name is a poor answer to "what did I spend the most on": catch-alls, and
# names a cardholder would say differently ("groceries", "hotels") or would fold into "travel".
NOT_A_TOP_ANSWER: Final = frozenset(
    {"all_other", "international", "grocery", "hotel", "airline", "telecom", "government"}
)
TRAVEL_FAMILY: Final = ("travel", "airline", "hotel")

FEE_LABELS: Final[dict[str, str]] = {
    "late_fee": "late payment fees",
    "finance_charge": "interest (finance charges)",
    "annual_fee": "annual fees",
    "forex_markup": "forex markup",
}


def _fam(fid: str, desc: str, texts: Sequence[tuple[str, str]], v1: int = 2) -> Family:
    templates = tuple(
        Template(f"{fid}.{chr(97 + n)}", text, intent) for n, (text, intent) in enumerate(texts)
    )
    return Family(fid, "T3", desc, templates, tuple(t.id for t in templates[:v1]))


FAMILIES: Final[tuple[Family, ...]] = (
    _fam(
        "t3-cat-spend",
        "net spend in one category over a period",
        (
            ("How much did I spend on {category} in {period}?", "category spend, one month"),
            ("What was my total {category} spend in {period}?", "category spend, one quarter"),
            ("What did my {category} cost me over {period}?", "category spend, a month range"),
        ),
    ),
    _fam(
        "t3-card-cat-spend",
        "net spend in one category on one of the cardholder's cards",
        (
            ("How much did I spend on {category} with my {card} in {period}?", "card + category"),
            (
                "On my {card}, what did my {category} purchases add up to in {period}?",
                "card + category",
            ),
            ("What was my {category} spend on the {card} during {period}?", "card + category"),
        ),
    ),
    _fam(
        "t3-compare",
        "the change in category spend between two periods",
        (
            ("How much more did I spend on {category} in {p2} than in {p1}?", "increase"),
            ("By how much did my {category} spending drop from {p1} to {p2}?", "decrease"),
            (
                "What's the difference between my {category} spend in {p1} and in {p2}?",
                "difference",
            ),
        ),
    ),
    _fam(
        "t3-brand-spend",
        "net spend at one merchant brand (all its outlets, any category)",
        (
            ("How much have I spent at {brand} from {period}?", "brand spend, month range"),
            ("What's my total {brand} spend in {period}?", "brand spend, quarter"),
            ("What did {brand} cost me in {period}?", "brand spend"),
        ),
    ),
    _fam(
        "t3-fee-total",
        "a fee type's total, with GST stated explicitly",
        (
            (
                "How much did I pay in {fee} on statements dated {period}, {gst}?",
                "fee total with GST stated, all cards",
            ),
            (
                "What did {fee} cost me on my {card} on statements dated {period}, {gst}?",
                "fee total with GST stated, one card",
            ),
            ("What's the total of my {fee} in {period}, GST included?", "fee total incl. GST"),
        ),
    ),
    _fam(
        "t3-count",
        "a count of purchases",
        (
            (
                "How many purchases above {amount} did I make in {period}?",
                "count above a threshold",
            ),
            ("How many times did I buy from {brand} in {period}?", "count at a brand"),
            ("How many card transactions over {amount} did I have in {period}?", "count"),
        ),
    ),
    _fam(
        "t3-top-category",
        "the category with the highest net spend in a period",
        (
            (
                "Which spend category took the most of my money in {period}?",
                "argmax category, quarter",
            ),
            ("In {period}, what did I spend the most on, by category?", "argmax category, month"),
            ("What was my biggest spending category in {period}?", "argmax category"),
        ),
    ),
    _fam(
        "t3-avg-monthly",
        "average monthly net spend in a category",
        (
            ("What was my average monthly {category} spend from {period}?", "average over a range"),
            (
                "On average, how much did I spend per month on {category} in {period}?",
                "quarter average",
            ),
            ("Per month, what did {category} cost me on average over {period}?", "average"),
        ),
    ),
    _fam(
        "t3-largest",
        "the largest single purchase",
        (
            ("What was my biggest single purchase in {period}?", "max purchase, one month"),
            (
                "What's the largest amount I spent in one transaction on {category} in {period}?",
                "max purchase in a category",
            ),
            ("What was the most I paid in a single card transaction in {period}?", "max purchase"),
        ),
    ),
    _fam(
        "t3-share",
        "a category's share of total net spend",
        (
            ("What percentage of my spending in {period} went on {category}?", "share, quarter"),
            ("What share of my total card spend in {period} was {category}?", "share, month"),
            ("How big a slice of my {period} spending was {category}, in percent?", "share"),
        ),
    ),
    _fam(
        "t3-international",
        "net spend on international (foreign-currency) purchases, markup excluded",
        (
            (
                "How much did I spend on international purchases in {period}, not counting "
                "the forex markup?",
                "international spend, quarter",
            ),
            (
                "What did my foreign-currency transactions add up to in {period}, in rupees, "
                "excluding markup and GST?",
                "international spend, month",
            ),
            (
                "How much did I spend abroad or in foreign currency in {period}, before markup?",
                "intl",
            ),
        ),
    ),
    _fam(
        "t3-gross",
        "gross purchases (refunds not subtracted) in a category",
        (
            (
                "What were my gross {category} purchases in {period}, before refunds?",
                "gross spend (purchases only)",
            ),
            (
                "Not subtracting any refunds, how much did I buy in {category} during {period}?",
                "gross spend (purchases only)",
            ),
            ("What's my {category} total for {period} if I ignore refunds?", "gross spend"),
        ),
    ),
)
FAMILY_BY_ID: Final = {f.id: f for f in FAMILIES}


# ---------------------------------------------------------------------------------------------
# Query building
# ---------------------------------------------------------------------------------------------


def _txn_where(
    user: str,
    period: Period,
    *,
    category: str | None = None,
    card: str | None = None,
    brand: str | None = None,
    extra: str = "",
) -> str:
    check_period(period)
    parts = [f"uc.user_id = {sql_str(user)}", period.sql("t.txn_at")]
    if category:
        parts.append(f"m.category = {sql_str(category)}")
    if card:
        parts.append(f"uc.user_card_id = {sql_str(card)}")
    if brand:
        parts.append(f"split_part(m.name, ' - ', 1) = {sql_str(brand)}")
    if extra:
        parts.append(extra)
    return " AND ".join(parts)


TXN_FROM: Final = (
    "FROM transactions t JOIN user_cards uc ON uc.user_card_id = t.user_card_id "
    "JOIN merchants m ON m.merchant_id = t.merchant_id"
)


def spend_sql(where: str, *, gross: bool = False) -> str:
    amount = "t.amount_inr" if not gross else "t.amount_inr) FILTER (WHERE t.amount_inr > 0"
    return f"SELECT COALESCE(SUM({amount}), 0) AS value {TXN_FROM} WHERE {where}"


@dataclass
class Result:
    value: Any
    value_type: str
    answer: str
    sql: str
    evidence_sql: str | None  # selects (table, id) of the records behind the value
    computation: dict[str, Any]
    keep: list[str]
    slots: dict[str, str]


def evidence(kit: Kit, user: str, evidence_sql: str | None, cards_where: str) -> list[str]:
    """The records behind a value (≤ MAX_RECORDS), else the cardholder's cards involved."""
    if evidence_sql:
        rows = kit.query(evidence_sql)
        if 0 < len(rows) <= MAX_RECORDS:
            return [f"sql:{r['tbl']}:{r['id']}" for r in rows]
    rows = kit.query(
        f"SELECT DISTINCT uc.user_card_id AS id {TXN_FROM} WHERE {cards_where} ORDER BY 1"
    )
    if not rows:
        rows = kit.query(
            f"SELECT user_card_id AS id FROM user_cards WHERE user_id = {sql_str(user)} ORDER BY 1"
        )
    return [f"sql:user_cards:{r['id']}" for r in rows]


def _txn_evidence_sql(where: str) -> str:
    return (
        f"SELECT 'transactions' AS tbl, t.txn_id AS id {TXN_FROM} WHERE {where} ORDER BY t.txn_id"
    )


def card_name(kit: Kit, card_id: str) -> str:
    return kit.cards[card_id].short if card_id in kit.cards else card_id


# ---------------------------------------------------------------------------------------------
# Instance computations: each returns a Result, or None when this user does not fit
# ---------------------------------------------------------------------------------------------


def cat_spend(kit: Kit, user: str, category: str, period: Period) -> Result | None:
    where = _txn_where(user, period, category=category)
    sql = spend_sql(where)
    value = money(kit.scalar(sql))
    if value < MIN_AMOUNT:
        return None
    label = CATEGORY_LABELS[category]
    return Result(
        value,
        "number",
        f"{inr(value, paise=True)} on {label} in {period.label}, net of refunds.",
        sql,
        _txn_evidence_sql(where),
        {"what": "net spend", "category": category, "period": [str(period.start), str(period.end)]},
        [period.keep, label],
        {"category": label, "period": period.label},
    )


def card_cat_spend(kit: Kit, user: str, category: str, period: Period) -> Result | None:
    cards = kit.user_cards(user)
    if len({c["card_id"] for c in cards}) != len(cards) or len(cards) < 2:
        return None
    totals = []
    for c in cards:
        where = _txn_where(user, period, category=category, card=c["user_card_id"])
        totals.append((money(kit.scalar(spend_sql(where))), c, where))
    used = [t for t in totals if t[0] >= MIN_AMOUNT]
    if len(used) < 1 or sum(1 for t in totals if t[0] > 0) < 2:
        return None  # "with my card" should matter: spend on at least two cards
    value, card, where = max(used, key=lambda t: (t[0], t[1]["user_card_id"]))
    label = CATEGORY_LABELS[category]
    name = card_name(kit, card["card_id"])
    return Result(
        value,
        "number",
        f"{inr(value, paise=True)} on {label} with the {name} in {period.label}, net of refunds.",
        spend_sql(where),
        _txn_evidence_sql(where),
        {
            "what": "net spend on one card",
            "user_card_id": card["user_card_id"],
            "card_id": card["card_id"],
            "other_cards": {t[1]["card_id"]: t[0] for t in totals if t[1] is not card},
        },
        [period.keep, label, name],
        {"category": label, "period": period.label, "card": name},
    )


def compare(
    kit: Kit, user: str, category: str, p1: Period, p2: Period, direction: str
) -> Result | None:
    w1, w2 = _txn_where(user, p1, category=category), _txn_where(user, p2, category=category)
    s1, s2 = money(kit.scalar(spend_sql(w1))), money(kit.scalar(spend_sql(w2)))
    diff = round(s2 - s1, 2)
    if min(s1, s2) < MIN_AMOUNT or abs(diff) < 0.1 * max(s1, s2):
        return None
    if (direction == "up") != (diff > 0):
        return None
    label = CATEGORY_LABELS[category]
    value = abs(diff)
    sql = (
        "SELECT ABS(a.v - b.v) AS value FROM "
        f"(SELECT COALESCE(SUM(t.amount_inr), 0) AS v {TXN_FROM} WHERE {w2}) a, "
        f"(SELECT COALESCE(SUM(t.amount_inr), 0) AS v {TXN_FROM} WHERE {w1}) b"
    )
    if abs(money(kit.scalar(sql)) - value) > 0.005:
        raise AssertionError("compare: the stored SQL does not reproduce the value")
    word = "more" if diff > 0 else "less"
    return Result(
        value,
        "number",
        f"{inr(value, paise=True)} {word}: {inr(s2, paise=True)} in {p2.label} vs "
        f"{inr(s1, paise=True)} in {p1.label} on {label}, net of refunds.",
        sql,
        None,
        {"what": "abs(spend p2 - spend p1)", "p1": s1, "p2": s2, "category": category},
        [p1.keep, p2.keep, label],
        {"category": label, "p1": p1.label, "p2": p2.label},
    )


def brand_ok(kit: Kit, brand: str) -> bool:
    """No other brand extends this one ("Starbucks" vs "Starbucks Seattle")."""
    brands = {merchant_brand(m["name"]) for m in kit.merchants}
    return brand in brands and not any(
        b != brand and b.lower().startswith(brand.lower() + " ") for b in brands
    )


def brand_spend(kit: Kit, user: str, brand: str, period: Period) -> Result | None:
    if not brand_ok(kit, brand):
        raise ValueError(f"brand {brand!r} is ambiguous or unknown")
    where = _txn_where(user, period, brand=brand)
    value = money(kit.scalar(spend_sql(where)))
    if value < MIN_AMOUNT:
        return None
    cats = kit.query(f"SELECT DISTINCT m.category AS c {TXN_FROM} WHERE {where} ORDER BY 1")
    return Result(
        value,
        "number",
        f"{inr(value, paise=True)} at {brand} in {period.label}, net of refunds.",
        spend_sql(where),
        _txn_evidence_sql(where),
        {
            "what": "net spend at brand (merchant name before ' - ')",
            "brand": brand,
            "categories": [r["c"] for r in cats],
        },
        [period.keep, brand],
        {"brand": brand, "period": period.label},
    )


def fee_total(
    kit: Kit, user: str, fee: str, period: Period, *, with_gst: bool, one_card: bool
) -> Result | None:
    check_period(period)
    cards = kit.user_cards(user)
    if one_card and len({c["card_id"] for c in cards}) != len(cards):
        return None
    candidates: list[dict[str, Any] | None] = list(cards) if one_card else [None]
    best = None
    for card in candidates:
        scope = f" AND s.user_card_id = {sql_str(card['user_card_id'])}" if card else ""
        base = (
            "FROM statement_lines f JOIN statements s ON s.statement_id = f.statement_id "
            "JOIN user_cards uc ON uc.user_card_id = s.user_card_id "
            f"WHERE uc.user_id = {sql_str(user)} AND f.line_type = {sql_str(fee)} AND "
            f"{period.sql('s.statement_date')}{scope}"
        )
        gst = (
            " + COALESCE((SELECT SUM(g.amount_inr) FROM statement_lines g "
            "WHERE g.line_type = 'gst' "
            f"AND g.related_line_id IN (SELECT f.line_id {base})), 0)"
            if with_gst
            else ""
        )
        sql = f"SELECT COALESCE((SELECT SUM(f.amount_inr) {base}), 0){gst} AS value"
        value = money(kit.scalar(sql))
        n = kit.scalar(f"SELECT count(*) {base}")
        if value > 0 and n >= (1 if one_card else 2) and (best is None or value > best[0]):
            best = (value, card, sql, base, n)
    if best is None:
        return None
    value, card, sql, base, n = best
    ev = f"SELECT 'statement_lines' AS tbl, f.line_id AS id {base} ORDER BY f.line_id"
    label = FEE_LABELS[fee]
    gst_word = "including GST" if with_gst else "excluding GST"
    name = card_name(kit, card["card_id"]) if card else None
    where = f" on the {name}" if name else ""
    slots = {"fee": label, "period": period.label, "gst": gst_word}
    keep = [period.keep, "including GST" if with_gst else "excluding GST"]
    if name:
        slots["card"] = name
        keep.append(name)
    return Result(
        value,
        "number",
        f"{inr(value, paise=True)} in {label}{where} on statements dated {period.label}, "
        f"{gst_word} ({n} charge{'s' if n != 1 else ''}).",
        sql,
        ev,
        {
            "what": f"sum of {fee} lines by statement date, {gst_word}",
            "lines": n,
            "user_card_id": card["user_card_id"] if card else None,
        },
        keep,
        slots,
    )


def count_above(kit: Kit, user: str, amount: float, period: Period) -> Result | None:
    where = _txn_where(user, period, extra=f"t.amount_inr > {amount:.2f}")
    sql = f"SELECT count(*) AS value {TXN_FROM} WHERE {where}"
    value = int(kit.scalar(sql))
    if value < 2:
        return None
    # the count must not hinge on a purchase of exactly the threshold
    at = int(
        kit.scalar(
            f"SELECT count(*) {TXN_FROM} WHERE "
            + _txn_where(user, period, extra=f"t.amount_inr = {amount:.2f}")
        )
    )
    if at:
        return None
    text = inr(amount)
    return Result(
        value,
        "number",
        f"{value} purchases above {text} in {period.label}.",
        sql,
        _txn_evidence_sql(where),
        {"what": "count of transactions with amount_inr > threshold", "threshold": amount},
        [period.keep, text],
        {"amount": text, "period": period.label},
    )


def count_brand(kit: Kit, user: str, brand: str, period: Period) -> Result | None:
    if not brand_ok(kit, brand):
        raise ValueError(f"brand {brand!r} is ambiguous or unknown")
    where = _txn_where(user, period, brand=brand, extra="t.amount_inr > 0")
    sql = f"SELECT count(*) AS value {TXN_FROM} WHERE {where}"
    value = int(kit.scalar(sql))
    if value < 3:
        return None
    return Result(
        value,
        "number",
        f"{value} purchases at {brand} in {period.label} (refunds not counted).",
        sql,
        _txn_evidence_sql(where),
        {"what": "count of purchases (amount > 0) at brand", "brand": brand},
        [period.keep, brand],
        {"brand": brand, "period": period.label},
    )


def top_category(kit: Kit, user: str, period: Period) -> Result | None:
    where = _txn_where(user, period)
    sql = (
        f"SELECT m.category AS category, SUM(t.amount_inr) AS spend {TXN_FROM} WHERE {where} "
        "GROUP BY 1 ORDER BY 2 DESC, 1"
    )
    rows = kit.query(sql)
    if len(rows) < 3:
        return None
    first, second = rows[0], rows[1]
    if first["category"] in NOT_A_TOP_ANSWER or first["category"] not in CATEGORY_LABELS:
        return None
    if money(first["spend"]) < 1.10 * money(second["spend"]):
        return None
    # a cardholder may count flights and hotels as "travel": that reading must not change the top
    broad = sum(money(r["spend"]) for r in rows if r["category"] in TRAVEL_FAMILY)
    if first["category"] not in TRAVEL_FAMILY and broad >= money(first["spend"]) / 1.10:
        return None
    label = CATEGORY_LABELS[first["category"]]
    return Result(
        first["category"],
        "text",
        f"{label} ({first['category']}): {inr(money(first['spend']), paise=True)} in "
        f"{period.label}, ahead of {CATEGORY_LABELS.get(second['category'], second['category'])} "
        f"({inr(money(second['spend']), paise=True)}).",
        sql + " LIMIT 1",
        None,
        {
            "what": "argmax category by net spend (top must lead by >= 10%)",
            "top3": [(r["category"], money(r["spend"])) for r in rows[:3]],
        },
        [period.keep],
        {"period": period.label},
    )


def avg_monthly(kit: Kit, user: str, category: str, period: Period) -> Result | None:
    where = _txn_where(user, period, category=category)
    months = kit.query(
        f"SELECT date_trunc('month', t.txn_at) AS mo, SUM(t.amount_inr) AS s {TXN_FROM} "
        f"WHERE {where} GROUP BY 1"
    )
    if len(months) != period.months or any(money(r["s"]) <= 0 for r in months):
        return None  # every month must have spend, so "average per month" has one reading
    sql = (
        f"SELECT COALESCE(SUM(t.amount_inr), 0) / {period.months} AS value {TXN_FROM} WHERE {where}"
    )
    value = money(kit.scalar(sql))
    if value < MIN_AMOUNT / 2:
        return None
    label = CATEGORY_LABELS[category]
    return Result(
        value,
        "number",
        f"{inr(value, paise=True)} a month on {label} over the {period.months} months of "
        f"{period.label} (net of refunds).",
        sql,
        None,
        {
            "what": f"net spend / {period.months} months (every month has spend)",
            "category": category,
        },
        [period.keep, label],
        {"category": label, "period": period.label},
    )


def largest(kit: Kit, user: str, period: Period, category: str | None) -> Result | None:
    where = _txn_where(user, period, category=category, extra="t.amount_inr > 0")
    rows = kit.query(
        f"SELECT t.txn_id, t.amount_inr, m.name {TXN_FROM} WHERE {where} "
        "ORDER BY t.amount_inr DESC, t.txn_id LIMIT 2"
    )
    if len(rows) < 2 or money(rows[0]["amount_inr"]) <= money(rows[1]["amount_inr"]):
        return None
    value = money(rows[0]["amount_inr"])
    if value < MIN_AMOUNT:
        return None
    sql = f"SELECT MAX(t.amount_inr) AS value {TXN_FROM} WHERE {where}"
    label = CATEGORY_LABELS.get(category or "", "")
    slots = {"period": period.label}
    keep = [period.keep]
    if category:
        slots["category"] = label
        keep.append(label)
    return Result(
        value,
        "number",
        f"{inr(value, paise=True)} at {rows[0]['name']} ({rows[0]['txn_id']}).",
        sql,
        f"SELECT 'transactions' AS tbl, '{rows[0]['txn_id']}' AS id",
        {
            "what": "max purchase amount",
            "category": category,
            "runner_up": money(rows[1]["amount_inr"]),
        },
        keep,
        slots,
    )


def share(kit: Kit, user: str, category: str, period: Period) -> Result | None:
    w_all = _txn_where(user, period)
    w_cat = _txn_where(user, period, category=category)
    total = money(kit.scalar(spend_sql(w_all)))
    part = money(kit.scalar(spend_sql(w_cat)))
    if total <= 0 or part < MIN_AMOUNT:
        return None
    sql = (
        "SELECT ROUND(100 * a.v / b.v, 2) AS value FROM "
        f"(SELECT SUM(t.amount_inr) AS v {TXN_FROM} WHERE {w_cat}) a, "
        f"(SELECT SUM(t.amount_inr) AS v {TXN_FROM} WHERE {w_all}) b"
    )
    value = float(kit.scalar(sql))
    if value < 3:
        return None
    label = CATEGORY_LABELS[category]
    return Result(
        value,
        "number",
        f"{value:.2f}%: {inr(part, paise=True)} of {inr(total, paise=True)} net spend in "
        f"{period.label} went on {label}.",
        sql,
        None,
        {"what": "100 * category net spend / total net spend", "part": part, "total": total},
        [period.keep, label],
        {"category": label, "period": period.label},
    )


def international(kit: Kit, user: str, period: Period) -> Result | None:
    where = _txn_where(user, period, extra="t.is_international")
    value = money(kit.scalar(spend_sql(where)))
    if value < MIN_AMOUNT:
        return None
    return Result(
        value,
        "number",
        f"{inr(value, paise=True)} in international purchases in {period.label} (billed INR "
        "amounts, without the markup lines and their GST).",
        spend_sql(where),
        _txn_evidence_sql(where),
        {"what": "net spend where is_international"},
        [period.keep],
        {"period": period.label},
    )


def gross(kit: Kit, user: str, category: str, period: Period) -> Result | None:
    where = _txn_where(user, period, category=category)
    g = money(kit.scalar(spend_sql(where, gross=True)))
    n = money(kit.scalar(spend_sql(where)))
    if g < MIN_AMOUNT or g - n < 0.02 * g:
        return None  # only where refunds make gross and net clearly differ
    label = CATEGORY_LABELS[category]
    return Result(
        g,
        "number",
        f"{inr(g, paise=True)} of {label} purchases in {period.label} before refunds "
        f"(net of refunds: {inr(n, paise=True)}).",
        spend_sql(where, gross=True),
        _txn_evidence_sql(where + " AND t.amount_inr > 0"),
        {"what": "gross purchases (amount > 0)", "net": n},
        [period.keep, label],
        {"category": label, "period": period.label},
    )


# ---------------------------------------------------------------------------------------------
# Instances
# ---------------------------------------------------------------------------------------------

M = {d.strftime("%Y-%m"): month_period(d) for d in MONTHS}
Q4_25, Q1_26, Q2_26 = QUARTERS


@dataclass(frozen=True)
class Spec:
    family: str
    variant: int
    compute: Callable[[Kit, str], Result | None]


def specs() -> list[Spec]:
    r = range_period

    def d(month: str) -> date:
        return M[month].start

    out = [
        Spec("t3-cat-spend", 0, lambda k, u: cat_spend(k, u, "grocery", M["2026-03"])),
        Spec("t3-cat-spend", 1, lambda k, u: cat_spend(k, u, "dining", Q1_26)),
        Spec("t3-cat-spend", 0, lambda k, u: cat_spend(k, u, "fuel", M["2025-11"])),
        Spec("t3-cat-spend", 1, lambda k, u: cat_spend(k, u, "food_delivery", Q2_26)),
        Spec("t3-cat-spend", 0, lambda k, u: cat_spend(k, u, "entertainment", M["2025-12"])),
        Spec("t3-cat-spend", 1, lambda k, u: cat_spend(k, u, "utilities", Q4_25)),
        Spec("t3-cat-spend", 0, lambda k, u: cat_spend(k, u, "jewellery", M["2025-10"])),
        Spec("t3-card-cat-spend", 0, lambda k, u: card_cat_spend(k, u, "grocery", Q2_26)),
        Spec("t3-card-cat-spend", 1, lambda k, u: card_cat_spend(k, u, "dining", M["2026-05"])),
        Spec("t3-card-cat-spend", 0, lambda k, u: card_cat_spend(k, u, "fuel", Q1_26)),
        Spec(
            "t3-card-cat-spend", 1, lambda k, u: card_cat_spend(k, u, "food_delivery", M["2026-07"])
        ),
        Spec("t3-card-cat-spend", 0, lambda k, u: card_cat_spend(k, u, "entertainment", Q4_25)),
        Spec("t3-compare", 0, lambda k, u: compare(k, u, "grocery", Q1_26, Q2_26, "up")),
        Spec(
            "t3-compare",
            1,
            lambda k, u: compare(k, u, "dining", M["2025-11"], M["2025-12"], "down"),
        ),
        Spec("t3-compare", 0, lambda k, u: compare(k, u, "fuel", M["2026-01"], M["2026-02"], "up")),
        Spec("t3-compare", 1, lambda k, u: compare(k, u, "food_delivery", Q4_25, Q1_26, "down")),
        Spec(
            "t3-compare",
            0,
            lambda k, u: compare(k, u, "utilities", M["2026-04"], M["2026-05"], "up"),
        ),
        Spec(
            "t3-brand-spend",
            0,
            lambda k, u: brand_spend(k, u, "Swiggy", r(d("2026-01"), d("2026-04"))),
        ),
        Spec("t3-brand-spend", 1, lambda k, u: brand_spend(k, u, "Amazon", Q4_25)),
        Spec(
            "t3-brand-spend",
            0,
            lambda k, u: brand_spend(k, u, "Uber", r(d("2025-10"), d("2026-03"))),
        ),
        Spec("t3-brand-spend", 1, lambda k, u: brand_spend(k, u, "Zomato", Q2_26)),
        Spec(
            "t3-brand-spend",
            0,
            lambda k, u: brand_spend(k, u, "BigBasket", r(d("2026-05"), d("2026-08"))),
        ),
        Spec(
            "t3-fee-total",
            0,
            lambda k, u: fee_total(
                k, u, "late_fee", r(d("2025-10"), d("2026-08")), with_gst=True, one_card=False
            ),
        ),
        Spec(
            "t3-fee-total",
            1,
            lambda k, u: fee_total(
                k, u, "finance_charge", r(d("2026-01"), d("2026-06")), with_gst=False, one_card=True
            ),
        ),
        Spec(
            "t3-fee-total",
            0,
            lambda k, u: fee_total(
                k, u, "finance_charge", r(d("2025-10"), d("2026-03")), with_gst=True, one_card=False
            ),
        ),
        Spec(
            "t3-fee-total",
            1,
            lambda k, u: fee_total(
                k, u, "annual_fee", r(d("2025-10"), d("2026-08")), with_gst=False, one_card=True
            ),
        ),
        Spec(
            "t3-fee-total",
            1,
            lambda k, u: fee_total(
                k, u, "forex_markup", r(d("2026-01"), d("2026-08")), with_gst=True, one_card=True
            ),
        ),
        Spec(
            "t3-fee-total",
            1,
            lambda k, u: fee_total(
                k, u, "late_fee", r(d("2025-10"), d("2026-08")), with_gst=False, one_card=True
            ),
        ),
        Spec("t3-count", 0, lambda k, u: count_above(k, u, 5000, M["2026-03"])),
        Spec("t3-count", 1, lambda k, u: count_brand(k, u, "Swiggy", Q1_26)),
        Spec("t3-count", 0, lambda k, u: count_above(k, u, 10000, Q4_25)),
        Spec("t3-count", 1, lambda k, u: count_brand(k, u, "Uber", M["2026-06"])),
        Spec("t3-count", 0, lambda k, u: count_above(k, u, 2000, M["2026-08"])),
        Spec("t3-top-category", 0, lambda k, u: top_category(k, u, Q1_26)),
        Spec("t3-top-category", 1, lambda k, u: top_category(k, u, M["2026-02"])),
        Spec("t3-top-category", 0, lambda k, u: top_category(k, u, Q2_26)),
        Spec("t3-top-category", 1, lambda k, u: top_category(k, u, M["2025-10"])),
        Spec("t3-top-category", 0, lambda k, u: top_category(k, u, Q4_25)),
        Spec(
            "t3-avg-monthly",
            0,
            lambda k, u: avg_monthly(k, u, "food_delivery", r(d("2026-01"), d("2026-06"))),
        ),
        Spec("t3-avg-monthly", 1, lambda k, u: avg_monthly(k, u, "fuel", Q2_26)),
        Spec(
            "t3-avg-monthly",
            0,
            lambda k, u: avg_monthly(k, u, "dining", r(d("2025-10"), d("2026-03"))),
        ),
        Spec("t3-avg-monthly", 1, lambda k, u: avg_monthly(k, u, "utilities", Q1_26)),
        Spec("t3-largest", 0, lambda k, u: largest(k, u, M["2026-04"], None)),
        Spec("t3-largest", 1, lambda k, u: largest(k, u, Q1_26, "dining")),
        Spec("t3-largest", 0, lambda k, u: largest(k, u, M["2025-12"], None)),
        Spec("t3-largest", 1, lambda k, u: largest(k, u, Q2_26, "grocery")),
        Spec("t3-share", 0, lambda k, u: share(k, u, "grocery", Q4_25)),
        Spec("t3-share", 1, lambda k, u: share(k, u, "dining", M["2026-06"])),
        Spec("t3-share", 0, lambda k, u: share(k, u, "fuel", Q2_26)),
        Spec("t3-share", 1, lambda k, u: share(k, u, "entertainment", M["2026-01"])),
        Spec("t3-international", 0, lambda k, u: international(k, u, Q1_26)),
        Spec("t3-international", 1, lambda k, u: international(k, u, M["2026-05"])),
        Spec("t3-international", 0, lambda k, u: international(k, u, Q4_25)),
        Spec("t3-gross", 0, lambda k, u: gross(k, u, "online_shopping", Q1_26)),
        Spec("t3-gross", 1, lambda k, u: gross(k, u, "grocery", Q4_25)),
        Spec("t3-gross", 0, lambda k, u: gross(k, u, "food_delivery", Q2_26)),
    ]
    return out


def make_candidates(kit: Kit) -> list[Candidate]:
    """One candidate per spec, each for the first fitting user in a per-spec shuffled order
    (users are not reused within T3)."""
    used: set[str] = set()
    out = []
    for n, spec in enumerate(specs(), 1):
        fam = FAMILY_BY_ID[spec.family]
        template = fam.template(fam.v1[spec.variant])
        order = list(kit.user_ids)
        picker(f"t3:{n}:{template.id}").shuffle(order)
        found = None
        for user in order:
            if user in used:
                continue
            res = spec.compute(kit, user)
            if res is not None:
                found = (user, res)
                break
        if found is None:
            log.warning("T3 spec %d (%s): no fitting user", n, template.id)
            continue
        user, res = found
        used.add(user)
        text = template.text.format(**res.slots)
        if (
            res.value_type == "number"
            and abs(money(kit.scalar(res.sql)) - float(res.value)) > 0.005
        ):
            raise AssertionError(f"T3 {template.id}: gold SQL does not reproduce {res.value}")
        cards_where = f"uc.user_id = {sql_str(user)}"
        if res.computation.get("user_card_id"):
            cards_where += f" AND uc.user_card_id = {sql_str(res.computation['user_card_id'])}"
        ev = evidence(kit, user, res.evidence_sql, cards_where)
        out.append(
            Candidate(
                local_id=f"t3-{n:03d}",
                type="T3",
                question=text,
                answer=res.answer,
                value=res.value,
                value_type=res.value_type,  # type: ignore[arg-type]
                evidence_ids=ev,
                stores=["sql"],
                template_id=template.id,
                meta={
                    "family": spec.family,
                    "user_id": user,
                    "template_text": text,
                    "template_intent": f"{fam.description}: {template.intent}",
                    "keep": list(dict.fromkeys(res.keep)),
                    "computation": res.computation,
                    "gold_sql": res.sql,
                    "evidence_sql": res.evidence_sql,
                    "gold_source": "data/processed/warehouse.duckdb (hand-written SQL)",
                },
            )
        )
    return out


def build_t3(
    client: LLMClient | None,
    kit: Kit,
    stats: CallStats | None = None,
    *,
    draft_dir: Any = None,
    critic: bool = True,
) -> DraftResult:
    stats = stats or CallStats()
    candidates = make_candidates(kit)
    refs = reference_questions(draft_dir, "T3")
    reject_reference_duplicates(candidates, refs)
    run_llm_steps(client, "T3", candidates, stats, critic=critic)
    reject_reference_duplicates(candidates, refs)
    return finish("T3", candidates, kit)
