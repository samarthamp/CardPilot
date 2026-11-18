"""Audit rules on small hand-built warehouses (in-memory DuckDB), plus facts, engine and eval."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any

import duckdb
import pytest

from cardpilot.audit import rules
from cardpilot.audit.engine import LABELS, TABLE, WAREHOUSE, run_audit, write_findings
from cardpilot.audit.evaluate import Label, evaluate, load_findings, load_labels
from cardpilot.audit.facts import (
    CardFacts,
    card_facts,
    coverage,
    excluded_categories,
    load_card_facts,
    parse_slabs,
)
from cardpilot.audit.model import Finding, fmt_inr
from cardpilot.catalog.build import CARDS_YAML, load_catalog

D = Decimal
CARD = "test-card"
SLABS = [
    {"min_due_inr": 0, "max_due_inr": 100, "fee_inr": 0},
    {"min_due_inr": 101, "max_due_inr": 500, "fee_inr": 100},
    {"min_due_inr": 501, "max_due_inr": 1000, "fee_inr": 500},
    {"min_due_inr": 1001, "max_due_inr": 5000, "fee_inr": 600},
    {"min_due_inr": 5001, "max_due_inr": None, "fee_inr": 750},
]


def _fact(field: str, value: Any, conditions: str = "") -> dict[str, Any]:
    return {"field": field, "value": value, "conditions": conditions, "verified": False}


def _facts(*, slabs: bool = True, waiver: bool = True) -> dict[str, CardFacts]:
    facts = []
    if slabs:
        facts.append(_fact("late_payment_fee_slabs", SLABS))
    if waiver:
        facts.append(
            _fact(
                "annual_fee_waiver",
                {"spend_inr": 10000, "period": "card anniversary year"},
                "Rent (MCC 6513) and wallet load spends do not count. Applies to all customers.",
            )
        )
    return {CARD: card_facts({"card_id": CARD, "facts": facts})}


class Warehouse:
    """Just enough of the warehouse schema contract to exercise the rules."""

    def __init__(self) -> None:
        self.con = duckdb.connect(":memory:")
        self.con.execute(
            """
            CREATE TABLE user_cards (user_card_id VARCHAR PRIMARY KEY, user_id VARCHAR,
                card_id VARCHAR, last4 VARCHAR, opened_on DATE, credit_limit_inr DECIMAL(12,2),
                billing_day INTEGER, payment_due_days INTEGER, payment_habit VARCHAR);
            CREATE TABLE merchants (merchant_id VARCHAR PRIMARY KEY, name VARCHAR,
                category VARCHAR, mcc VARCHAR, is_online BOOLEAN, city VARCHAR);
            CREATE TABLE statements (statement_id VARCHAR PRIMARY KEY, user_card_id VARCHAR,
                period_start DATE, period_end DATE, statement_date DATE, due_date DATE,
                opening_balance_inr DECIMAL(12,2), purchases_inr DECIMAL(12,2),
                payments_inr DECIMAL(12,2), credits_inr DECIMAL(12,2), fees_inr DECIMAL(12,2),
                interest_inr DECIMAL(12,2), gst_inr DECIMAL(12,2), total_due_inr DECIMAL(12,2),
                minimum_due_inr DECIMAL(12,2), reward_points INTEGER);
            CREATE TABLE transactions (txn_id VARCHAR PRIMARY KEY, user_card_id VARCHAR,
                merchant_id VARCHAR, txn_at TIMESTAMP, descriptor VARCHAR,
                amount_inr DECIMAL(12,2), original_currency VARCHAR,
                original_amount DECIMAL(12,2), is_international BOOLEAN, channel VARCHAR,
                statement_id VARCHAR);
            CREATE TABLE statement_lines (line_id VARCHAR PRIMARY KEY, statement_id VARCHAR,
                line_type VARCHAR, txn_id VARCHAR, posted_on DATE, description VARCHAR,
                amount_inr DECIMAL(12,2), related_line_id VARCHAR);
            CREATE TABLE payments (payment_id VARCHAR PRIMARY KEY, user_card_id VARCHAR,
                statement_id VARCHAR, paid_on DATE, amount_inr DECIMAL(12,2), method VARCHAR);
            INSERT INTO merchants VALUES
                ('m0001', 'Cafe', 'dining', '5812', false, 'Pune'),
                ('m0002', 'Landlord', 'rent', '6513', true, NULL);
            """
        )
        self.n = {"txn": 0, "line": 0, "pay": 0}

    def _id(self, kind: str, prefix: str, width: int) -> str:
        self.n[kind] += 1
        return f"{prefix}{self.n[kind]:0{width}d}"

    def card(self, uc: str = "uc00001", opened_on: date = date(2020, 1, 15)) -> None:
        self.con.execute(
            "INSERT INTO user_cards VALUES (?, 'u0001', ?, '1234', ?, 100000, 1, 20, 'full')",
            [uc, CARD, opened_on],
        )

    def statement(
        self,
        sid: str,
        start: date,
        end: date,
        *,
        total: str = "0",
        mad: str = "0",
        opening: str = "0",
        uc: str = "uc00001",
    ) -> None:
        self.con.execute(
            "INSERT INTO statements VALUES (?, ?, ?, ?, ?, ?, ?, 0, 0, 0, 0, 0, 0, ?, ?, 0)",
            [sid, uc, start, end, end, end + timedelta(days=20), D(opening), D(total), D(mad)],
        )

    def line(
        self,
        sid: str,
        line_type: str,
        amount: str,
        posted_on: date,
        *,
        txn_id: str | None = None,
        related: str | None = None,
    ) -> str:
        line_id = self._id("line", "l", 7)
        self.con.execute(
            "INSERT INTO statement_lines VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [line_id, sid, line_type, txn_id, posted_on, line_type.upper(), D(amount), related],
        )
        return line_id

    def purchase(
        self,
        sid: str,
        amount: str,
        at: datetime,
        *,
        merchant: str = "m0001",
        international: bool = False,
        uc: str = "uc00001",
    ) -> str:
        txn_id = self._id("txn", "t", 7)
        kind = "refund" if D(amount) < 0 else "purchase"
        self.con.execute(
            "INSERT INTO transactions VALUES (?, ?, ?, ?, 'CAFE PUNE', ?, 'INR', ?, ?, 'pos', ?)",
            [txn_id, uc, merchant, at, D(amount), D(amount), international, sid],
        )
        return self.line(sid, kind, amount, at.date(), txn_id=txn_id)

    def payment(self, sid: str, paid_on: date, amount: str, uc: str = "uc00001") -> None:
        self.con.execute(
            "INSERT INTO payments VALUES (?, ?, ?, ?, ?, 'upi')",
            [self._id("pay", "p", 6), uc, sid, paid_on, D(amount)],
        )
        self.line(sid, "payment", f"-{amount}", paid_on)


def _late_fee_case(
    paid_on: date | None, paid: str, fee: str | None, *, total: str = "4000", mad: str = "200"
) -> Warehouse:
    """s1 (due 20 Feb 2026) is paid as given; s2 carries the late fee (if any)."""
    wh = Warehouse()
    wh.card()
    wh.statement("s000001", date(2026, 1, 1), date(2026, 1, 31), total=total, mad=mad)
    wh.statement("s000002", date(2026, 2, 1), date(2026, 2, 28), total=total, mad=mad)
    if paid_on is not None:
        wh.payment("s000001", paid_on, paid)
    if fee is not None:
        wh.line("s000002", "late_fee", fee, date(2026, 2, 28))
    return wh


DUE = date(2026, 2, 20)


# --- late fees -----------------------------------------------------------------------------


@pytest.mark.parametrize("days_late", [0, 1, 2, 3])
def test_late_fee_within_grace_is_flagged(days_late: int) -> None:
    wh = _late_fee_case(DUE + timedelta(days=days_late), "200", "600")
    result = rules.late_fee_despite_on_time_payment(wh.con, _facts())
    assert [(f.anomaly_type, f.charged_inr, f.expected_inr) for f in result.findings] == [
        ("late_fee_despite_on_time_payment", D("600.00"), D("0.00"))
    ]
    assert result.findings[0].clause_id == "rbi-cc-dc-directions-2025#23(5)"
    assert rules.wrong_late_fee_slab(wh.con, _facts()).findings == []


@pytest.mark.parametrize("days_late", [1, 2, 3])
def test_payment_one_to_three_days_late_without_fee_gives_no_finding(days_late: int) -> None:
    wh = _late_fee_case(DUE + timedelta(days=days_late), "4000", None)
    assert run_audit(wh.con, _facts()).findings == []


def test_late_fee_after_grace_with_right_slab_is_clean() -> None:
    wh = _late_fee_case(DUE + timedelta(days=4), "200", "600")  # outstanding 4000 → ₹600
    assert run_audit(wh.con, _facts()).findings == []


def test_late_fee_with_nothing_paid_and_right_slab_is_clean() -> None:
    wh = _late_fee_case(None, "0", "600")
    assert run_audit(wh.con, _facts()).findings == []


def test_late_fee_on_total_due_instead_of_outstanding_is_wrong_slab() -> None:
    # Total due 5200 (slab ₹750); ₹250 paid by the due date leaves 4950 (slab ₹600); MAD unpaid.
    wh = _late_fee_case(DUE, "250", "750", total="5200", mad="260")
    result = rules.wrong_late_fee_slab(wh.con, _facts())
    assert [(f.charged_inr, f.expected_inr, f.difference_inr) for f in result.findings] == [
        (D("750.00"), D("600.00"), D("150.00"))
    ]
    assert result.findings[0].rule_id == f"{CARD}:late_payment_fee_slabs"
    assert rules.late_fee_despite_on_time_payment(wh.con, _facts()).findings == []


def test_wrong_slab_not_checkable_without_slab_fact() -> None:
    wh = _late_fee_case(DUE, "250", "750", total="5200", mad="260")
    result = rules.wrong_late_fee_slab(wh.con, _facts(slabs=False))
    assert result.findings == []
    assert [s.kind for s in result.skipped] == ["not checkable: missing card fact"]


def test_slab_gaps_and_overlaps_accept_either_reading() -> None:
    gap = _facts()[CARD]  # 0-100 → 0, 101-500 → 100
    assert gap.slab_fees(D("100.50")) == [D(0), D(100)]
    assert gap.slab_fees(D("100")) == [D(0)]
    assert gap.slab_fees(D("99999")) == [D(750)]
    overlap = card_facts(
        {
            "card_id": "x",
            "facts": [
                _fact(
                    "late_payment_fee_slabs",
                    [
                        {"min_due_inr": 0, "max_due_inr": 100, "fee_inr": 0},
                        {"min_due_inr": 100, "max_due_inr": 500, "fee_inr": 100},
                        {"min_due_inr": 500, "max_due_inr": None, "fee_inr": 500},
                    ],
                )
            ],
        }
    )
    assert overlap.slab_fees(D("500")) == [D(100), D(500)]


# --- interest ------------------------------------------------------------------------------


def _interest_case(paid_on: date, paid: str) -> Warehouse:
    wh = _late_fee_case(paid_on, paid, None)
    wh.line("s000002", "finance_charge", "150", date(2026, 2, 28))
    return wh


def test_interest_after_full_payment_on_due_date_is_flagged() -> None:
    result = rules.interest_despite_full_payment(_interest_case(DUE, "4000").con, _facts())
    assert [(f.charged_inr, f.expected_inr) for f in result.findings] == [(D("150.00"), D(0))]
    assert result.findings[0].clause_id == "rbi-cc-dc-directions-2025#23(6)"


@pytest.mark.parametrize(("paid_on", "paid"), [(DUE + timedelta(days=2), "4000"), (DUE, "3999")])
def test_interest_after_late_or_partial_payment_is_clean(paid_on: date, paid: str) -> None:
    assert (
        rules.interest_despite_full_payment(_interest_case(paid_on, paid).con, _facts()).findings
        == []
    )


# --- duplicates ----------------------------------------------------------------------------


def test_duplicate_minutes_apart_is_flagged_on_the_second_posting() -> None:
    wh = Warehouse()
    wh.card()
    wh.statement("s000001", date(2026, 1, 1), date(2026, 1, 31))
    first = wh.purchase("s000001", "499.00", datetime(2026, 1, 10, 10, 0))
    second = wh.purchase("s000001", "499.00", datetime(2026, 1, 10, 10, 7))
    result = rules.duplicate_charge(wh.con, _facts())
    assert [(f.line_id, f.charged_inr) for f in result.findings] == [(second, D("499.00"))]
    assert result.findings[0].evidence_line_ids == (first, second)


def test_repeat_purchase_next_day_or_other_amount_is_not_a_duplicate() -> None:
    wh = Warehouse()
    wh.card()
    wh.statement("s000001", date(2026, 1, 1), date(2026, 1, 31))
    wh.purchase("s000001", "499.00", datetime(2026, 1, 10, 10, 0))
    wh.purchase("s000001", "499.00", datetime(2026, 1, 11, 9, 30))
    wh.purchase("s000001", "499.50", datetime(2026, 1, 11, 9, 35))
    wh.purchase("s000001", "499.00", datetime(2026, 1, 11, 9, 40), merchant="m0002")
    assert rules.duplicate_charge(wh.con, _facts()).findings == []


def test_duplicate_reversed_by_refund_is_not_flagged() -> None:
    wh = Warehouse()
    wh.card()
    wh.statement("s000001", date(2026, 1, 1), date(2026, 1, 31))
    wh.purchase("s000001", "499.00", datetime(2026, 1, 10, 10, 0))
    wh.purchase("s000001", "499.00", datetime(2026, 1, 10, 10, 2))
    wh.purchase("s000001", "-499.00", datetime(2026, 1, 14, 12, 0))
    result = rules.duplicate_charge(wh.con, _facts())
    assert result.findings == []
    assert [s.kind for s in result.skipped] == ["reversed by a refund"]


# --- forex markup --------------------------------------------------------------------------


def test_markup_on_domestic_purchase_is_flagged_but_not_on_international_inr() -> None:
    wh = Warehouse()
    wh.card()
    wh.statement("s000001", date(2026, 1, 1), date(2026, 1, 31))
    domestic = wh.purchase("s000001", "1000", datetime(2026, 1, 5, 12))
    intl = wh.purchase("s000001", "2000", datetime(2026, 1, 6, 12), international=True)
    bad = wh.line("s000001", "forex_markup", "35", date(2026, 1, 5), related=domestic)
    wh.line("s000001", "forex_markup", "70", date(2026, 1, 6), related=intl)
    result = rules.forex_markup_on_domestic(wh.con, _facts())
    assert [(f.line_id, f.charged_inr, f.expected_inr) for f in result.findings] == [
        (bad, D("35.00"), D(0))
    ]


# --- GST -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fee", "gst", "flagged"),
    [
        ("500", "90", False),  # exactly 18%
        ("3.23", "0.58", False),  # 0.5814 rounded half up
        ("3.23", "0.59", False),  # rounded up: still within a paisa
        ("500", "60", True),  # 12%
        ("500", "140", True),  # 28%
        ("3.23", "0.39", True),
    ],
)
def test_gst_must_be_18_percent_of_its_fee(fee: str, gst: str, flagged: bool) -> None:
    wh = Warehouse()
    wh.card()
    wh.statement("s000001", date(2026, 1, 1), date(2026, 1, 31))
    fee_line = wh.line("s000001", "annual_fee", fee, date(2026, 1, 31))
    wh.line("s000001", "gst", gst, date(2026, 1, 31), related=fee_line)
    findings = rules.wrong_gst_on_fee(wh.con, _facts()).findings
    assert bool(findings) is flagged
    if flagged:
        assert findings[0].expected_inr == (D(fee) * D("0.18")).quantize(D("0.01"))


# --- annual fee ----------------------------------------------------------------------------


def _annual_fee_case(
    spends: list[tuple[str, str]], *, opened_on: date = date(2025, 1, 10)
) -> Warehouse:
    """The warehouse starts at the card's opening (or on 1 Mar 2025 for an older card); the fee
    bills on the 10 Jan 2026 anniversary statement. ``spends`` are (amount, merchant), June 2025."""
    wh = Warehouse()
    wh.card(opened_on=opened_on)
    data_start = date(2025, 3, 1) if opened_on < date(2025, 1, 1) else opened_on
    wh.statement("s000001", data_start, date(2025, 3, 31))
    wh.statement("s000002", date(2026, 1, 1), date(2026, 1, 31))
    for i, (amount, merchant) in enumerate(spends):
        wh.purchase("s000001", amount, datetime(2025, 6, 1 + i, 12), merchant=merchant)
    wh.line("s000002", "annual_fee", "500", date(2026, 1, 31))
    return wh


def test_annual_fee_after_waiver_spend_is_flagged() -> None:
    wh = _annual_fee_case([("8000", "m0001"), ("2500", "m0001")])
    result = rules.annual_fee_despite_waiver(wh.con, _facts())
    assert [(f.charged_inr, f.expected_inr, f.rule_id) for f in result.findings] == [
        (D("500.00"), D(0), f"{CARD}:annual_fee_waiver")
    ]


def test_annual_fee_waiver_ignores_excluded_categories() -> None:
    wh = _annual_fee_case([("8000", "m0001"), ("3000", "m0002")])  # rent does not count
    assert rules.annual_fee_despite_waiver(wh.con, _facts()).findings == []


def test_annual_fee_waiver_met_only_before_refunds_is_undecidable() -> None:
    wh = _annual_fee_case([("8000", "m0001"), ("2500", "m0001"), ("-1000", "m0001")])
    result = rules.annual_fee_despite_waiver(wh.con, _facts())
    assert result.findings == []
    assert [s.kind for s in result.skipped] == [
        "undecidable: waiver met only before netting refunds"
    ]


def test_annual_fee_with_incomplete_history() -> None:
    low = _annual_fee_case([("5000", "m0001")], opened_on=date(2020, 1, 10))
    result = rules.annual_fee_despite_waiver(low.con, _facts())
    assert result.findings == []
    assert [s.kind for s in result.skipped] == [
        "undecidable: spend history before the warehouse window"
    ]
    high = _annual_fee_case([("12000", "m0001")], opened_on=date(2020, 1, 10))
    assert len(rules.annual_fee_despite_waiver(high.con, _facts()).findings) == 1


def test_annual_fee_not_checkable_without_waiver_fact() -> None:
    wh = _annual_fee_case([("20000", "m0001")])
    result = rules.annual_fee_despite_waiver(wh.con, _facts(waiver=False))
    assert result.findings == []
    assert [s.kind for s in result.skipped] == ["not checkable: missing card fact"]


# --- facts and coverage --------------------------------------------------------------------


def test_excluded_categories_come_from_exclusion_sentences_only() -> None:
    text = (
        "Spends that do not count: EMI, rent, government and education payments, fees. "
        "Fuel spends count toward the waiver."
    )
    assert excluded_categories(text) == {"emi", "rent", "government", "education"}
    assert excluded_categories("Cash on Call and Cash Withdrawal do not count.") == set()


def test_bad_or_conflicting_facts_are_not_checkable() -> None:
    with pytest.raises(ValueError, match="upper bound"):
        parse_slabs([{"min_due_inr": 0, "max_due_inr": 100, "fee_inr": 0}])
    cf = card_facts(
        {
            "card_id": "x",
            "facts": [
                _fact("late_payment_fee_slabs", SLABS),
                _fact("late_payment_fee_slabs", SLABS[:-1]),
                _fact("annual_fee_waiver", {"spend_inr": 1000, "period": "per quarter"}),
            ],
        }
    )
    assert cf.late_fee_slabs is None
    assert "conflicting" in (cf.late_fee_slabs_problem or "")
    assert cf.annual_fee_waiver is None
    assert "period" in (cf.annual_fee_waiver_problem or "")
    rows = {r["anomaly_type"]: r for r in coverage({"x": cf})}
    assert not rows["wrong_late_fee_slab"]["checkable"]
    assert not rows["annual_fee_despite_waiver"]["checkable"]
    assert rows["duplicate_charge"]["checkable"]


def test_fmt_inr_uses_indian_grouping() -> None:
    assert fmt_inr(D("1234567.8")) == "₹12,34,567.80"
    assert fmt_inr(D("999")) == "₹999.00"


# --- engine and evaluation -----------------------------------------------------------------


def test_engine_writes_and_replaces_audit_findings() -> None:
    wh = _late_fee_case(DUE, "200", "600")
    run = run_audit(wh.con, _facts())
    assert [f.finding_id for f in run.findings] == ["af000001"]
    write_findings(wh.con, run.findings)
    write_findings(wh.con, run.findings)  # replace, not append
    rows = wh.con.execute(f"SELECT finding_id, card_id, difference_inr FROM {TABLE}").fetchall()
    assert rows == [("af000001", CARD, D("600.00"))]
    assert load_findings(wh.con)[0].explanation == run.findings[0].explanation


def test_evaluate_counts_tp_fp_fn() -> None:
    def finding(sid: str, kind: str) -> Finding:
        return Finding(sid, "l1", kind, D(1), D(0), "r", None, "x", (), f"af-{sid}")

    def label(sid: str, kind: str) -> Label:
        return Label(f"a-{sid}", sid, "l1", kind, D(1), D(0), "")

    report = evaluate(
        [finding("s1", "duplicate_charge"), finding("s2", "duplicate_charge")],
        [label("s1", "duplicate_charge"), label("s3", "wrong_gst_on_fee")],
    )
    dup = report["per_type"]["duplicate_charge"]
    assert (dup["tp"], dup["fp"], dup["fn"], dup["precision"]) == (1, 1, 0, 0.5)
    assert report["overall"]["findings_on_clean_statements"] == 1
    assert [x["statement_id"] for x in report["false_negatives"]] == ["s3"]


@pytest.mark.skipif(
    not (WAREHOUSE.exists() and LABELS.exists() and CARDS_YAML.exists()),
    reason="needs `make synth` (warehouse and labels)",
)
def test_engine_on_the_real_warehouse() -> None:
    try:
        con = duckdb.connect(str(WAREHOUSE), read_only=True)
    except duckdb.IOException:
        pytest.skip("warehouse is locked by another process")
    with con:
        run = run_audit(con, load_card_facts(load_catalog()))
    report = evaluate(run.findings, load_labels(LABELS), run.results)
    assert report["overall"]["findings_on_clean_statements"] == 0
    assert report["overall"]["f1"] >= 0.95
    assert run.runtime_s < 30
