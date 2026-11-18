"""Synthetic warehouse: billing rules, determinism, label isolation, vocabulary."""

from __future__ import annotations

import copy
import dataclasses
import json
from datetime import date, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pytest
import yaml

from cardpilot.catalog.build import load_catalog
from cardpilot.catalog.schema import CATEGORIES, TargetCard, load_target_cards
from cardpilot.config import Settings, SynthSettings
from cardpilot.synth.anomalies import select_injections
from cardpilot.synth.build import (
    README_BEGIN,
    README_END,
    build_warehouse,
    update_readme,
    window_end,
)
from cardpilot.synth.checks import (
    ANOMALY_CHECK,
    Card,
    Line,
    Stmt,
    Txn,
    Warehouse,
    check_duplicate_charges,
    check_joining_and_annual_fees,
    check_rewards,
    compare_with_labels,
    load_warehouse,
    run_all_checks,
)
from cardpilot.synth.merchants import Merchant, build_merchants
from cardpilot.synth.rules import (
    ANOMALY_TYPES,
    LINE_TYPES,
    Assumption,
    CardRules,
    build_card_rules,
    merchant_brand,
    round_half_up,
)
from cardpilot.synth.statements import (
    LINE_CODE,
    STATEMENT_FIELDS,
    Biller,
    Ledger,
    TxnArrays,
    statement_periods,
)

SMALL = SynthSettings(n_users=30, months=3)
WAREHOUSE_TABLES = {
    "users", "cards", "user_cards", "merchants", "transactions", "statements",
    "statement_lines", "payments",
}  # fmt: skip


def _build(tmp: Path, settings: SynthSettings) -> Path:
    build_warehouse(settings, tmp)
    return tmp


@pytest.fixture(scope="module")
def small(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _build(tmp_path_factory.mktemp("small"), SMALL)


@pytest.fixture(scope="module")
def anomalous(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small warehouse with a high anomaly rate, so every type is injected."""
    return _build(
        tmp_path_factory.mktemp("anomalous"), SynthSettings(n_users=60, months=6, anomaly_rate=0.12)
    )


@pytest.fixture(scope="module")
def card_rules() -> dict[str, CardRules]:
    return build_card_rules(load_catalog(), load_target_cards())[0]


def _manifest(path: Path) -> dict[str, Any]:
    result: dict[str, Any] = json.loads((path / "warehouse.manifest.json").read_text())
    return result


def _query(path: Path, sql: str) -> list[tuple[Any, ...]]:
    con = duckdb.connect(str(path), read_only=True)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


# --- outputs and contracts -------------------------------------------------------------------


def test_writes_every_output(small: Path) -> None:
    for name in ("warehouse.duckdb", "labels.duckdb", "warehouse.manifest.json"):
        assert (small / name).is_file()
    assert {p.stem for p in (small / "parquet").glob("*.parquet")} == WAREHOUSE_TABLES
    manifest = _manifest(small)
    assert set(manifest["tables"]) == WAREHOUSE_TABLES
    assert manifest["seed"] == SMALL.seed
    assert len(manifest["catalog"]["sha256"]) == 64
    rows = _query(small / "warehouse.duckdb", "SELECT count(*) FROM statement_lines")[0][0]
    assert manifest["tables"]["statement_lines"]["rows"] == rows > 0


def test_no_labels_in_the_warehouse(small: Path) -> None:
    tables = {r[0] for r in _query(small / "warehouse.duckdb", "SHOW TABLES")}
    assert tables == WAREHOUSE_TABLES
    columns = _query(
        small / "warehouse.duckdb", "SELECT table_name, column_name FROM information_schema.columns"
    )
    leaky = [c for c in columns if any(w in c[1].lower() for w in ("anomal", "label", "inject"))]
    assert leaky == []
    label_tables = {r[0] for r in _query(small / "labels.duckdb", "SHOW TABLES")}
    assert label_tables == {"injected_anomalies", "generator_assumptions"}


def test_vocabularies(small: Path) -> None:
    db = small / "warehouse.duckdb"
    categories = {r[0] for r in _query(db, "SELECT DISTINCT category FROM merchants")}
    assert categories <= set(CATEGORIES)
    assert categories == set(CATEGORIES) - {"partner_merchant"}
    targets = {c.card_id for c in load_target_cards()}
    assert {r[0] for r in _query(db, "SELECT card_id FROM cards")} <= targets
    assert {r[0] for r in _query(db, "SELECT DISTINCT card_id FROM user_cards")} <= targets
    assert {r[0] for r in _query(db, "SELECT DISTINCT line_type FROM statement_lines")} <= set(
        LINE_TYPES
    )
    orphans = _query(
        db,
        """
        SELECT count(*) FROM statement_lines l
        LEFT JOIN transactions t USING (txn_id)
        WHERE l.txn_id IS NOT NULL AND t.txn_id IS NULL""",
    )
    assert orphans[0][0] == 0


def test_merchants_cover_every_category_and_names_are_unique() -> None:
    merchants = build_merchants()
    assert 250 <= len(merchants) <= 350
    assert len({m.name for m in merchants}) == len(merchants)
    assert merchant_brand("Swiggy - Instamart") == "swiggy"
    assert merchant_brand("Tata CLiQ") == "tatacliq"


# --- billing rules ---------------------------------------------------------------------------


def test_clean_statements_satisfy_every_rule(small: Path, card_rules: dict[str, CardRules]) -> None:
    results = run_all_checks(load_warehouse(small / "warehouse.duckdb"), card_rules, SMALL.start)
    injected = {
        r[0] for r in _query(small / "labels.duckdb", "SELECT statement_id FROM injected_anomalies")
    }
    for name, violations in results.items():
        clean_failures = [v for v in violations if v.statement_id not in injected]
        assert clean_failures == [], name


def test_each_anomaly_fails_exactly_its_own_check(
    anomalous: Path, card_rules: dict[str, CardRules]
) -> None:
    results = run_all_checks(
        load_warehouse(anomalous / "warehouse.duckdb"), card_rules, SMALL.start
    )
    verdict = compare_with_labels(results, anomalous / "labels.duckdb")
    assert all(not unexpected and not missed for unexpected, missed in verdict.values()), verdict
    kinds = {
        r[0]
        for r in _query(
            anomalous / "labels.duckdb", "SELECT DISTINCT anomaly_type FROM injected_anomalies"
        )
    }
    assert kinds == set(ANOMALY_TYPES)
    assert set(ANOMALY_CHECK) == set(ANOMALY_TYPES)


def test_anomalous_statements_still_reconcile(anomalous: Path) -> None:
    bad = _query(
        anomalous / "warehouse.duckdb",
        """
        SELECT s.statement_id FROM statements s JOIN statement_lines l USING (statement_id)
        GROUP BY ALL HAVING sum(l.amount_inr) != any_value(s.total_due_inr - s.opening_balance_inr)
    """,
    )
    assert bad == []


def test_labels_point_at_real_lines(anomalous: Path) -> None:
    con = duckdb.connect(str(anomalous / "warehouse.duckdb"), read_only=True)
    try:
        con.execute(f"ATTACH '{anomalous / 'labels.duckdb'}' AS labels (READ_ONLY)")
        rows = con.execute("""
            SELECT a.anomaly_type, l.line_type, a.charged_inr, l.amount_inr
            FROM labels.injected_anomalies a JOIN statement_lines l USING (line_id, statement_id)
        """).fetchall()
        n_labels = con.execute("SELECT count(*) FROM labels.injected_anomalies").fetchone()
    finally:
        con.close()
    assert n_labels is not None
    assert len(rows) == n_labels[0]
    expected_type = {
        "duplicate_charge": "purchase", "late_fee_despite_on_time_payment": "late_fee",
        "wrong_late_fee_slab": "late_fee", "forex_markup_on_domestic": "forex_markup",
        "annual_fee_despite_waiver": "annual_fee", "interest_despite_full_payment":
        "finance_charge", "wrong_gst_on_fee": "gst",
    }  # fmt: skip
    for kind, line_type, charged, amount in rows:
        assert line_type == expected_type[kind]
        assert charged == amount


# --- determinism -----------------------------------------------------------------------------


def test_same_seed_same_tables_other_seed_differs(small: Path, tmp_path: Path) -> None:
    again = _manifest(_build(tmp_path / "again", SMALL))
    other = _manifest(_build(tmp_path / "other", SMALL.model_copy(update={"seed": 7})))
    first = _manifest(small)
    assert again["tables"] == first["tables"]
    assert again["labels"] == first["labels"]
    for table in ("users", "transactions", "statements", "statement_lines", "payments"):
        assert other["tables"][table]["sha256"] != first["tables"][table]["sha256"], table


# --- anomaly selection -----------------------------------------------------------------------


def test_selection_fills_equal_quotas_one_per_card() -> None:
    rng = np.random.default_rng(0)
    eligibility = [
        [frozenset(t for t in ANOMALY_TYPES if rng.random() < 0.5) for _ in range(12)]
        for _ in range(1000)
    ]
    chosen, counts = select_injections(eligibility, 0.04, np.random.default_rng(1))
    assert sum(counts.values()) == len(chosen) == round(0.04 * 12000)
    assert min(counts.values()) >= 20
    assert max(counts.values()) - min(counts.values()) <= 1
    for uc, (k, kind) in chosen.items():
        assert kind in eligibility[uc][k]


def test_selection_moves_a_scarce_types_quota_to_the_others() -> None:
    eligibility = [[frozenset(ANOMALY_TYPES[1:])] * 10 for _ in range(500)]
    eligibility[0][0] = frozenset(ANOMALY_TYPES)  # only one statement can take type 0
    _, counts = select_injections(eligibility, 0.07, np.random.default_rng(2))
    assert counts[ANOMALY_TYPES[0]] == 1
    assert sum(counts.values()) == 350


# --- rules and catalog parsing ---------------------------------------------------------------


def test_round_half_up() -> None:
    assert round_half_up(Fraction(5, 2)) == 3
    assert round_half_up(Fraction(-5, 2)) == -3
    assert round_half_up(Fraction(249, 100)) == 2


def test_slab_minimum_due_and_due_days(card_rules: dict[str, CardRules]) -> None:
    hdfc = card_rules["hdfc-millennia"]  # slabs 0-100: 0, 101-500: 100, 501-1000: 500, ...
    assert hdfc.late_fee_for(10000) == 0
    assert hdfc.late_fee_for(10001) == 10000
    assert hdfc.late_fee_for(50000) == 10000
    assert hdfc.late_fee_for(10**9) == 130000
    assert hdfc.payment_due_days == 20
    assert card_rules["icici-coral"].payment_due_days == 18
    # 5% of the non-charge part, rounded up to the rupee, plus the charges in full, floor ₹200
    assert hdfc.minimum_due(1_000_000, 11_800) == 11_800 + 49_500
    assert hdfc.minimum_due(10_000, 0) == 10_000  # never above the total
    assert hdfc.minimum_due(-500, 0) == 0


def _facts(card_id: str, *facts: tuple[str, Any, str]) -> dict[str, Any]:
    return {
        "card_id": card_id,
        "facts": [
            {"field": f, "value": v, "conditions": "", "source": {"id": src, "page": 1}}
            for f, v, src in facts
        ],
    }


def test_parsing_never_crashes_and_records_every_choice() -> None:
    cards = [
        TargetCard(card_id="a-one", name="One", issuer="a", segment="entry"),
        TargetCard(card_id="a-two", name="Two", issuer="a", segment="cashback"),
        TargetCard(card_id="b-three", name="Three", issuer="b", segment="entry"),
    ]
    catalog = [
        _facts(
            "a-one",
            ("forex_markup_pct", "3.5%", "a-mitc"),
            ("forex_markup_pct", 1.99, "a-one-page"),  # card-specific source wins
            ("finance_charge_monthly_pct", None, "a-mitc"),  # malformed
            (
                "late_payment_fee_slabs",
                [{"min_due_inr": "0", "max_due_inr": None, "fee_inr": "500"}],
                "a-mitc",
            ),
            (
                "reward_rule",
                {"category": "dining", "earn_type": "cashback", "rate": 5, "merchants": []},
                "a-one-page",
            ),
            (
                "reward_rule",
                {"category": "dining", "earn_type": "cashback", "rate": 3, "merchants": []},
                "a-one-page",
            ),
            (
                "reward_rule",
                {"category": "not-a-category", "earn_type": "cashback", "rate": 3},
                "a-one-page",
            ),
            ("reward_exclusion", ["fuel"], "a-one-page"),
            ("min_amount_due", "five percent", "a-mitc"),
        ),
        _facts("a-two", ("finance_charge_monthly_pct", 3.6, "a-mitc")),
        _facts("b-three", ("joining_fee_inr", {"oops": 1}, "b-mitc")),
    ]
    rules, assumptions = build_card_rules(catalog, cards)
    one = rules["a-one"]
    assert one.forex_markup_pct == Fraction(199, 100)
    assert one.finance_charge_monthly_pct == Fraction(36, 10)  # issuer fallback
    assert [r.rate for r in one.reward_rules] == [Fraction(3)]  # lowest of the conflict
    assert one.reward_exclusions == frozenset({"fuel"})
    assert rules["a-two"].late_fee_slabs == one.late_fee_slabs  # issuer fallback
    assert rules["b-three"].joining_fee_paise == 0  # default
    kinds = {(a.card_id, a.field, a.kind) for a in assumptions}
    assert ("a-one", "forex_markup_pct", "conflict_choice") in kinds
    assert ("a-one", "finance_charge_monthly_pct", "malformed_skipped") in kinds
    assert ("a-one", "finance_charge_monthly_pct", "fallback_issuer") in kinds
    assert ("a-one", "reward_rule", "conflict_choice") in kinds
    assert ("a-one", "reward_rule", "malformed_skipped") in kinds
    assert ("a-one", "min_amount_due", "malformed_skipped") in kinds
    assert ("b-three", "joining_fee_inr", "default") in kinds


def test_generator_survives_a_damaged_catalog(tmp_path: Path) -> None:
    catalog = copy.deepcopy(load_catalog())
    for entry in catalog:
        for fact in entry["facts"]:
            if fact["field"] == "late_payment_fee_slabs" and entry["issuer"] == "axis":
                fact["value"] = "see MITC"
            if fact["field"] == "forex_markup_pct":
                fact["value"] = str(fact["value"]) + " %"
        entry["facts"] = [
            f
            for f in entry["facts"]
            if f["field"] != "interest_free_period_days" or entry["card_id"] != "sbi-bpcl"
        ]
    path = tmp_path / "cards.yaml"
    path.write_text(yaml.safe_dump(catalog), encoding="utf-8")
    settings = SynthSettings(n_users=8, months=2, anomaly_rate=0.0)
    result = build_warehouse(settings, tmp_path / "out", catalog_path=path)
    assert result.row_counts["statements"] > 0
    rules = build_card_rules(catalog, load_target_cards())[0]
    results = run_all_checks(
        load_warehouse(tmp_path / "out" / "warehouse.duckdb"), rules, settings.start
    )
    assert all(not v for v in results.values())


# --- small pieces ----------------------------------------------------------------------------


def test_statement_periods_follow_the_billing_day() -> None:
    periods = statement_periods(date(2024, 3, 9), 15, date(2025, 10, 1), date(2025, 12, 31))
    assert periods[0] == (date(2025, 10, 1), date(2025, 10, 15))
    assert periods[1] == (date(2025, 10, 16), date(2025, 11, 15))
    assert periods[-1][1] == date(2025, 12, 15)
    opened_inside = statement_periods(date(2025, 10, 15), 15, date(2025, 10, 1), date(2025, 12, 31))
    assert opened_inside[0] == (date(2025, 10, 15), date(2025, 11, 15))


def test_window_end_and_config_defaults() -> None:
    assert window_end(SynthSettings()) == date(2026, 9, 30)
    synth = Settings().synth
    assert (synth.seed, synth.n_users, synth.start, synth.months, synth.anomaly_rate) == (
        20261121, 500, date(2025, 10, 1), 12, 0.04,
    )  # fmt: skip


def test_readme_block_is_replaced_in_place(tmp_path: Path, small: Path) -> None:
    con = duckdb.connect(str(small / "labels.duckdb"), read_only=True)
    try:
        frame = con.execute("SELECT * FROM generator_assumptions ORDER BY assumption_id").df()
    finally:
        con.close()
    readme = tmp_path / "README.md"
    readme.write_text(f"# Data\n\n{README_BEGIN}\nold\n{README_END}\n\nAfter.\n")
    update_readme(readme, frame)
    update_readme(readme, frame)
    text = readme.read_text()
    assert text.count(README_BEGIN) == 1
    assert "\nold\n" not in text
    assert text.endswith("After.\n")
    assert "| g001 |" in text


# --- calibration (spend, limits, payment methods) ---------------------------------------------


def test_credit_limits_hold(small: Path) -> None:
    worst = _query(
        small / "warehouse.duckdb",
        """
        SELECT max(s.total_due_inr / uc.credit_limit_inr)::DOUBLE
        FROM statements s JOIN user_cards uc USING (user_card_id)""",
    )[0][0]
    assert worst <= 1.1  # purchases are declined at the limit; statement fees may add a little


def test_payment_methods_follow_the_habit(small: Path) -> None:
    db = small / "warehouse.duckdb"
    methods = {r[0] for r in _query(db, "SELECT DISTINCT method FROM payments")}
    assert methods <= {"upi", "netbanking", "autopay", "neft_imps"}
    autopay = _query(
        db,
        """
        SELECT uc.payment_habit, p.paid_on = s.due_date,
               p.amount_inr IN (s.total_due_inr, s.minimum_due_inr)
        FROM payments p JOIN statements s USING (statement_id)
        JOIN user_cards uc ON uc.user_card_id = p.user_card_id
        WHERE p.method = 'autopay'""",
    )
    assert all(habit in ("full", "minimum") for habit, _, _ in autopay)
    assert all(on_due and amount_ok for _, on_due, amount_ok in autopay)


def test_card_spend_is_a_fraction_of_income(small: Path) -> None:
    ratio = _query(
        small / "warehouse.duckdb",
        """
        WITH spend AS (
            SELECT uc.user_id, sum(t.amount_inr) AS s FROM transactions t
            JOIN user_cards uc USING (user_card_id) WHERE t.amount_inr > 0 GROUP BY 1)
        SELECT median(s / 3 / u.monthly_income_inr)::DOUBLE
        FROM spend JOIN users u USING (user_id)""",
    )[0][0]
    assert 0.1 <= ratio <= 0.6


# --- waiver spend is net of refunds; duplicated purchases are never refunded ------------------

_WIN_START, _WIN_END = date(2025, 10, 1), date(2026, 1, 31)
_OPENED = date(2024, 11, 15)  # anniversary 2025-11-15, inside the second statement period
_WAIVER = 100_000  # paise: a ₹1,000 waiver threshold for these small scenarios


def _hotel(merchants: list[Merchant]) -> int:
    return next(i for i, m in enumerate(merchants) if m.category == "hotel" and m.currency == "INR")


def _biller(
    card_rules: dict[str, CardRules], rows: list[tuple[datetime, int, int]], seed: int = 1
) -> Biller:
    """One card (icici-sapphiro with a ₹1,000 waiver) billed over Oct 2025-Jan 2026.
    ``rows`` = (time, amount in paise, refunded row or -1 for a purchase) at a hotel."""
    merchants = build_merchants()
    rules = dataclasses.replace(card_rules["icici-sapphiro"], waiver_spend_paise=_WAIVER)
    assert rules.annual_fee_paise > 0
    assert rules.counts_for_waiver("hotel")
    frame = pd.DataFrame(
        {
            "ts": pd.to_datetime([r[0] for r in rows]),
            "uc_idx": 0,
            "amount_paise": [r[1] for r in rows],
            "is_refund": [r[2] >= 0 for r in rows],
            "is_international": False,
            "merchant_idx": _hotel(merchants),
            "refund_src": [r[2] for r in rows],
        }
    )
    user_cards = pd.DataFrame(
        {
            "card_id": ["icici-sapphiro"],
            "opened_on": [_OPENED],
            "billing_day": [20],
            "payment_habit": ["full"],
            "credit_limit_paise": [100_000_000],
        }
    )
    return Biller(
        TxnArrays.from_frame(frame, 1),
        merchants,
        user_cards,
        {"icici-sapphiro": rules},
        _WIN_START,
        _WIN_END,
        seed,
    )


@pytest.mark.parametrize(("refund", "waived"), [(20_000, True), (20_001, False)])
def test_annual_fee_waiver_uses_spend_net_of_refunds(
    card_rules: dict[str, CardRules], refund: int, waived: bool
) -> None:
    """₹1,200 of purchases before the anniversary; a refund leaving exactly ₹1,000 meets the
    ₹1,000 waiver, one paisa more does not (gross spend would meet it either way)."""
    rows = [
        (datetime(2025, 10, 5, 10), 70_000, -1),
        (datetime(2025, 10, 6, 11), 50_000, -1),
        (datetime(2025, 10, 12, 12), -refund, 0),
    ]
    biller = _biller(card_rules, rows)
    ledger = Ledger(n_base_txns=len(rows))
    eligibility = biller.simulate(0, None, ledger)
    anniversary_stmt = 1  # period 2025-10-21..2025-11-20
    fees = [
        a
        for st, c, a in zip(ledger.l_stmt, ledger.l_code, ledger.l_amount, strict=True)
        if st == anniversary_stmt and c == LINE_CODE["annual_fee"]
    ]
    assert fees == ([] if waived else [biller.cards[0].rules.annual_fee_paise])
    assert ("annual_fee_despite_waiver" in eligibility[anniversary_stmt]) is waived


def _stmt(statement_id: str, start: date, end: date) -> Stmt:
    return Stmt(
        statement_id, "uc1", start.toordinal(), end.toordinal(), end.toordinal(),
        end.toordinal() + 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    )  # fmt: skip


@pytest.mark.parametrize(("refund", "fee_charged", "flagged"), [
    (20_000, False, False), (20_000, True, True), (20_001, True, False), (20_001, False, True),
])  # fmt: skip
def test_waiver_check_uses_spend_net_of_refunds(
    card_rules: dict[str, CardRules], refund: int, fee_charged: bool, flagged: bool
) -> None:
    rules = dataclasses.replace(card_rules["icici-sapphiro"], waiver_spend_paise=_WAIVER)
    ts = int(datetime(2025, 11, 1, 10).timestamp())
    lines = [
        Line("l1", "purchase", "t1", date(2025, 11, 1).toordinal(), 120_000, None),
        Line("l2", "refund", "t2", date(2025, 11, 10).toordinal(), -refund, None),
    ]
    if fee_charged:
        lines.append(
            Line("l3", "annual_fee", None, date(2025, 11, 20).toordinal(), rules.annual_fee_paise,
                 None)
        )  # fmt: skip
    w = Warehouse(
        cards={"uc1": Card("uc1", "icici-sapphiro", _OPENED.toordinal(), 20, 20)},
        statements=[_stmt("s1", date(2025, 10, 21), date(2025, 11, 20))],
        lines={"s1": lines},
        payments={},
        txns={
            "t1": Txn("t1", "uc1", "m1", ts, 120_000, False, "hotel", "x"),
            "t2": Txn("t2", "uc1", "m1", ts + 9 * 86400, -refund, False, "hotel", "x"),
        },
    )
    found = check_joining_and_annual_fees(w, {"icici-sapphiro": rules})
    assert bool(found) is flagged


@pytest.mark.parametrize("seed", range(12))
def test_a_refunded_purchase_is_never_duplicated(
    card_rules: dict[str, CardRules], seed: int
) -> None:
    rows = [
        (datetime(2025, 10, 3, 10), 87_000, -1),  # refunded below
        (datetime(2025, 10, 4, 15), 64_000, -1),
        (datetime(2025, 10, 8, 9), 33_300, -1),  # refunded below
        (datetime(2025, 10, 9, 9), -87_000, 0),
        (datetime(2025, 10, 25, 9), -10_000, 2),  # in the next statement period
    ]
    biller = _biller(card_rules, rows, seed)
    assert "duplicate_charge" in biller.simulate(0)[0]
    ledger = Ledger(n_base_txns=len(rows))
    biller.simulate(0, (0, "duplicate_charge"), ledger)
    assert ledger.extra_src == [1]
    # the copy is a new transaction and no refund points at it or its original
    assert {r[2] for r in rows if r[2] >= 0}.isdisjoint(ledger.extra_src)


def test_no_duplicate_possible_when_every_purchase_is_refunded(
    card_rules: dict[str, CardRules],
) -> None:
    rows = [(datetime(2025, 10, 3, 10), 87_000, -1), (datetime(2025, 10, 9, 9), -87_000, 0)]
    assert "duplicate_charge" not in _biller(card_rules, rows).simulate(0)[0]


@pytest.mark.parametrize("refunded", [False, True])
def test_duplicate_check_skips_a_refunded_repeat(refunded: bool) -> None:
    ts = int(datetime(2025, 10, 3, 10).timestamp())
    day = date(2025, 10, 3).toordinal()
    lines = [
        Line("l1", "purchase", "t1", day, 870_690, None),
        Line("l2", "purchase", "t2", day, 870_690, None),
    ]
    txns = {
        "t1": Txn("t1", "uc1", "m1", ts, 870_690, False, "hotel", "x"),
        "t2": Txn("t2", "uc1", "m1", ts + 360, 870_690, False, "hotel", "x"),
    }
    if refunded:
        lines.append(Line("l3", "refund", "t3", day + 6, -870_690, None))
        txns["t3"] = Txn("t3", "uc1", "m1", ts + 6 * 86400, -870_690, False, "hotel", "x")
    w = Warehouse(
        cards={"uc1": Card("uc1", "icici-sapphiro", _OPENED.toordinal(), 20, 20)},
        statements=[_stmt("s1", date(2025, 9, 21), date(2025, 10, 20))],
        lines={"s1": lines},
        payments={},
        txns=txns,
    )
    assert len(check_duplicate_charges(w, {})) == (0 if refunded else 1)


def test_injected_duplicates_have_no_refund(anomalous: Path) -> None:
    """No refund on the card at the merchant of an injected duplicate carries its descriptor
    (a refund carries its purchase's descriptor; the copy shares the original's)."""
    dup_lines = [
        r[0]
        for r in _query(
            anomalous / "labels.duckdb",
            "SELECT line_id FROM injected_anomalies WHERE anomaly_type = 'duplicate_charge'",
        )
    ]
    assert dup_lines
    con = duckdb.connect(str(anomalous / "warehouse.duckdb"), read_only=True)
    try:
        refunded = con.execute(
            """
            SELECT count(*)
            FROM statement_lines l
            JOIN transactions d USING (txn_id)
            JOIN transactions r
              ON r.user_card_id = d.user_card_id AND r.merchant_id = d.merchant_id
             AND r.descriptor = d.descriptor AND r.amount_inr < 0
            WHERE list_contains(?, l.line_id)
            """,
            [dup_lines],
        ).fetchone()
    finally:
        con.close()
    assert refunded == (0,)


# --- shared reward caps (cap_group) -----------------------------------------------------------

_SHARED = TargetCard(card_id="t-shared", name="Shared Cap", issuer="t", segment="rewards")


def _reward(
    category: str, cap: int | None, group: str | None = None, *, period: str = "statement cycle"
) -> tuple[str, Any, str]:
    """10 points per ₹100 in ``category``, capped at ``cap`` points per ``period``."""
    value = {
        "category": category, "merchants": [], "earn_type": "points", "rate": 10,
        "per_inr": 100, "cap": cap, "cap_unit": "points", "cap_period": period,
    }  # fmt: skip
    if group is not None:
        value["cap_group"] = group
    return ("reward_rule", value, "t-shared-page")


def _shared_rules(*facts: tuple[str, Any, str]) -> tuple[CardRules, list[Assumption]]:
    rules, assumptions = build_card_rules([_facts("t-shared", *facts)], [_SHARED])
    return rules["t-shared"], assumptions


def _ungrouped(rules: CardRules) -> CardRules:
    alone = tuple(dataclasses.replace(r, cap_group=None) for r in rules.reward_rules)
    return dataclasses.replace(rules, reward_rules=alone)


# dining ₹800 (80 points), grocery ₹500 (50), entertainment ₹500 (50), all in statement 0
_PURCHASES = [
    (datetime(2025, 10, 3, 10), 80_000, "dining"),
    (datetime(2025, 10, 5, 11), 50_000, "grocery"),
    (datetime(2025, 10, 6, 12), 50_000, "entertainment"),
]


def _points_billed(rules: CardRules, rows: list[tuple[datetime, int, str]]) -> list[int]:
    """Reward points per statement when the generator bills ``rows`` on one card."""
    merchants = build_merchants()
    pick = {
        c: next(i for i, m in enumerate(merchants) if m.category == c and m.currency == "INR")
        for c in {r[2] for r in rows}
    }
    frame = pd.DataFrame(
        {
            "ts": pd.to_datetime([r[0] for r in rows]),
            "uc_idx": 0,
            "amount_paise": [r[1] for r in rows],
            "is_refund": False,
            "is_international": False,
            "merchant_idx": [pick[r[2]] for r in rows],
            "refund_src": -1,
        }
    )
    user_cards = pd.DataFrame(
        {
            "card_id": ["t-shared"],
            "opened_on": [_OPENED],
            "billing_day": [20],
            "payment_habit": ["full"],
            "credit_limit_paise": [100_000_000],
        }
    )
    biller = Biller(
        TxnArrays.from_frame(frame, 1), merchants, user_cards, {"t-shared": rules},
        _WIN_START, _WIN_END, 1,
    )  # fmt: skip
    ledger = Ledger(n_base_txns=len(rows))
    biller.simulate(0, None, ledger)
    at = STATEMENT_FIELDS.index("reward_points")
    return [values[at] for values in ledger.s_values]


def test_grouped_rules_share_one_cap() -> None:
    """Dining and grocery share 100 points a cycle: dining takes 80, grocery gets the 20 left.
    Entertainment keeps its own 100-point cap. Per-rule caps would give 80 + 50 + 50."""
    rules, assumptions = _shared_rules(
        _reward("dining", 100, "t:daily"),
        _reward("grocery", 100, "t:daily"),
        _reward("entertainment", 100),
    )
    assert [r.cap_group for r in rules.reward_rules] == ["t:daily", "t:daily", None]
    assert ("t-shared", "reward_rule", "interpretation", "t:daily") in {
        (a.card_id, a.field, a.kind, a.value) for a in assumptions
    }
    assert _points_billed(rules, _PURCHASES)[0] == 80 + 20 + 50
    assert _points_billed(_ungrouped(rules), _PURCHASES)[0] == 80 + 50 + 50
    # the shared total resets with the cap period: the next cycle earns in full again
    later = [*_PURCHASES, (datetime(2025, 10, 25, 9), 50_000, "grocery")]
    assert _points_billed(rules, later)[:2] == [150, 50]


def test_ungrouped_rules_cap_separately() -> None:
    rules, _ = _shared_rules(
        _reward("dining", 60), _reward("grocery", 60), _reward("entertainment", 60)
    )
    assert all(r.cap_group is None for r in rules.reward_rules)
    assert _points_billed(rules, _PURCHASES)[0] == 60 + 50 + 50


def test_a_mismatched_group_falls_back_to_per_rule_caps() -> None:
    rules, assumptions = _shared_rules(
        _reward("dining", 100, "t:daily"),
        _reward("grocery", 40, "t:daily"),  # a different cap value
        _reward("entertainment", 100, "t:monthly"),
        _reward("travel", 100, "t:monthly", period="calendar month"),  # a different period
        _reward("hotel", None, "t:none"),  # no cap at all: the group is ignored
    )
    assert all(r.cap_group is None for r in rules.reward_rules)
    found = {(a.kind, a.value) for a in assumptions if a.field == "reward_rule"}
    assert {("conflict_choice", "t:daily"), ("conflict_choice", "t:monthly")} <= found
    assert ("interpretation", "t:none") in found
    assert _points_billed(rules, _PURCHASES)[0] == 80 + 40 + 50


def test_a_spend_cap_is_shared_too() -> None:
    """₹1,000 of eligible spend per cycle shared by dining and grocery (10 points per ₹100):
    dining's ₹800 uses ₹800 of it, so grocery earns on the remaining ₹200 only."""
    facts = [_reward("dining", 1000, "t:spend"), _reward("grocery", 1000, "t:spend")]
    for _, value, _ in facts:
        value["cap_unit"] = "INR spend"
    rules, _ = _shared_rules(*facts)
    assert {r.cap_kind for r in rules.reward_rules} == {"spend"}
    assert _points_billed(rules, _PURCHASES[:2])[0] == 80 + 20


def _rewards_warehouse(points: int) -> Warehouse:
    """One statement of the three purchases above, claiming ``points`` reward points."""
    start, end = date(2025, 9, 21), date(2025, 10, 20)
    ts = [int(r[0].timestamp()) for r in _PURCHASES]
    txns = {
        f"t{i}": Txn(f"t{i}", "uc1", f"m{i}", ts[i], amount, False, category, f"b{i}")
        for i, (_, amount, category) in enumerate(_PURCHASES)
    }
    lines = [
        Line(f"l{i}", "purchase", t.txn_id, date.fromtimestamp(t.ts).toordinal(), t.amount, None)
        for i, t in enumerate(txns.values())
    ]
    stmt = Stmt(
        "s1", "uc1", start.toordinal(), end.toordinal(), end.toordinal(), end.toordinal() + 20,
        0, 0, 0, 0, 0, 0, 0, 0, 0, points,
    )  # fmt: skip
    return Warehouse(
        cards={"uc1": Card("uc1", "t-shared", _OPENED.toordinal(), 20, 20)},
        statements=[stmt],
        lines={"s1": lines},
        payments={},
        txns=txns,
    )


def test_the_rewards_check_replays_shared_caps() -> None:
    rules, _ = _shared_rules(
        _reward("dining", 100, "t:daily"),
        _reward("grocery", 100, "t:daily"),
        _reward("entertainment", 100),
    )
    grouped = {"t-shared": rules}
    assert check_rewards(_rewards_warehouse(150), grouped) == []
    assert len(check_rewards(_rewards_warehouse(180), grouped)) == 1  # per-rule caps
    assert check_rewards(_rewards_warehouse(180), {"t-shared": _ungrouped(rules)}) == []


def test_check_agrees_with_the_generator_on_binding_shared_caps(tmp_path: Path) -> None:
    """The real catalog with every shared cap cut to 2%, so the groups bind: the generator's
    statements pass the independent rewards check, and the same statements fail it when the
    check is given per-rule caps (the shared caps changed real statements)."""
    catalog = copy.deepcopy(load_catalog())
    grouped_cards = set()
    for entry in catalog:
        for fact in entry["facts"]:
            if fact["field"] == "reward_rule" and fact["value"].get("cap_group"):
                fact["value"]["cap"] = max(1, round(fact["value"]["cap"] * 0.02))
                grouped_cards.add(entry["card_id"])
    assert len(grouped_cards) == 5
    path = tmp_path / "cards.yaml"
    path.write_text(yaml.safe_dump(catalog), encoding="utf-8")
    settings = SynthSettings(n_users=40, months=3, anomaly_rate=0.0)
    build_warehouse(settings, tmp_path / "out", catalog_path=path)
    rules = build_card_rules(catalog, load_target_cards())[0]
    w = load_warehouse(tmp_path / "out" / "warehouse.duckdb")
    assert {c.card_id for c in w.cards.values()} & grouped_cards
    results = run_all_checks(w, rules, settings.start)
    assert all(not v for v in results.values()), {k: v[:3] for k, v in results.items() if v}
    per_rule = {cid: (_ungrouped(r) if cid in grouped_cards else r) for cid, r in rules.items()}
    assert check_rewards(w, per_rule)
