"""Templated golden-set builders T2/T3/T5: computed gold on tiny fixtures, no live calls.

A miniature catalog (three cards) and a miniature warehouse (DuckDB in ``tmp_path``) stand in
for the real data, so every gold rule the builders encode is pinned by a test: closed-world fee
thresholds, merchant-scoped rules and exclusions, rupee values of points, the complete-month
window, GST-explicit fee totals, late-fee slabs and the what-if robustness checks.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import pytest

from cardpilot.evaluation.golden import t2, t3, t5
from cardpilot.evaluation.golden.corpus import Corpus
from cardpilot.evaluation.golden.draft import Candidate
from cardpilot.evaluation.golden.report import write_readme
from cardpilot.evaluation.golden.templated import (
    Family,
    Kit,
    Period,
    Template,
    apply_paraphrases,
    check_period,
    check_sql_evidence,
    family_report,
    inr,
    month_period,
    reject_reference_duplicates,
)

# ---------------------------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------------------------


def _fact(field: str, value: Any, quote: str = "q") -> dict[str, Any]:
    return {
        "field": field,
        "value": value,
        "unit": "",
        "conditions": "",
        "verified": True,
        "source": {"id": "doc", "page": 1, "quote": f"{field} {quote}"},
    }


def _rule(
    category: str, rate: float, *, merchants: list[str] | None = None, **kw: Any
) -> dict[str, Any]:
    value = {
        "category": category,
        "merchants": merchants or [],
        "earn_type": kw.get("earn_type", "cashback"),
        "rate": rate,
        "per_inr": kw.get("per_inr"),
        "cap": kw.get("cap"),
        "cap_unit": kw.get("cap_unit"),
        "cap_period": kw.get("cap_period"),
    }
    if "cap_group" in kw:
        value["cap_group"] = kw["cap_group"]
    return _fact("reward_rule", value, quote=f"{category}{rate}{merchants}")


CATALOG: list[dict[str, Any]] = [
    {
        "card_id": "hdfc-millennia",
        "name": "HDFC Bank Millennia Credit Card",
        "issuer": "hdfc",
        "segment": "cashback",
        "facts": [
            _fact("annual_fee_inr", 1000),
            _fact("forex_markup_pct", 3.5),
            _fact("reward_exclusion", "fuel"),
            _rule("all_other", 1),
            _rule("partner_merchant", 5, merchants=["Swiggy", "Amazon"]),
            _fact("domestic_lounge_access", {"visits": 0, "period": "year"}),
        ],
    },
    {
        "card_id": "axis-ace",
        "name": "Axis Bank ACE Credit Card",
        "issuer": "axis",
        "segment": "cashback",
        "facts": [
            _fact("annual_fee_inr", 499),
            _fact("domestic_lounge_access", {"visits": 4, "period": "year"}),
            _fact("reward_exclusion", "fuel"),
            _fact("reward_exclusion", "utilities"),
            _rule("all_other", 1.5),
            _rule(
                "food_delivery",
                4,
                merchants=["Swiggy", "Zomato"],
                cap=500,
                cap_unit="INR",
                cap_period="statement cycle",
                cap_group="axis-ace:accelerated",
            ),
            _rule(
                "utilities",
                5,
                merchants=["Google Pay"],
                cap=500,
                cap_unit="INR",
                cap_period="statement cycle",
                cap_group="axis-ace:accelerated",
            ),
            _fact(
                "late_payment_fee_slabs",
                [
                    {"min_due_inr": 0, "max_due_inr": 500, "fee_inr": 0},
                    {"min_due_inr": 501, "max_due_inr": 5000, "fee_inr": 500},
                    {"min_due_inr": 5001, "max_due_inr": None, "fee_inr": 750},
                ],
            ),
        ],
    },
    {
        "card_id": "sbi-bpcl",
        "name": "BPCL SBI Card",
        "issuer": "sbi-card",
        "segment": "fuel",
        "facts": [
            _fact("reward_point_value_inr", 0.25),
            _fact("reward_exclusion", "fuel"),
            _rule("all_other", 1, earn_type="points", per_inr=100),
            _rule(
                "dining",
                5,
                earn_type="points",
                per_inr=100,
                cap=5000,
                cap_unit="points",
                cap_period="month",
                cap_group="sbi-bpcl:5x",
            ),
            _rule(
                "grocery",
                5,
                earn_type="points",
                per_inr=100,
                cap=5000,
                cap_unit="points",
                cap_period="month",
                cap_group="sbi-bpcl:5x",
            ),
            _rule("fuel", 13, merchants=["BPCL"], earn_type="points", per_inr=100),
            _rule("partner_merchant", 2, merchants=["Amazon Pay partner merchants"]),
        ],
    },
]

MERCHANTS = [
    {
        "merchant_id": "m1",
        "name": "Swiggy",
        "category": "food_delivery",
        "mcc": "5814",
        "is_online": True,
        "city": None,
    },
    {
        "merchant_id": "m2",
        "name": "Swiggy - Instamart",
        "category": "grocery",
        "mcc": "5411",
        "is_online": True,
        "city": None,
    },
    {
        "merchant_id": "m3",
        "name": "Box8",
        "category": "food_delivery",
        "mcc": "5814",
        "is_online": True,
        "city": None,
    },
    {
        "merchant_id": "m4",
        "name": "BPCL - Baner",
        "category": "fuel",
        "mcc": "5541",
        "is_online": False,
        "city": "Pune",
    },
    {
        "merchant_id": "m5",
        "name": "Truffles",
        "category": "dining",
        "mcc": "5812",
        "is_online": False,
        "city": "Bengaluru",
    },
    {
        "merchant_id": "m6",
        "name": "Amazon",
        "category": "online_shopping",
        "mcc": "5399",
        "is_online": True,
        "city": None,
    },
]


def _warehouse(path: Path) -> None:
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE users (user_id VARCHAR)")
    con.execute("INSERT INTO users VALUES ('u1'), ('u2')")
    con.execute(
        "CREATE TABLE user_cards (user_card_id VARCHAR, user_id VARCHAR, card_id VARCHAR, "
        "opened_on DATE, billing_day INTEGER)"
    )
    con.execute(
        "INSERT INTO user_cards VALUES ('uc1','u1','hdfc-millennia','2024-01-05',5), "
        "('uc2','u1','axis-ace','2024-02-05',5), ('uc3','u2','sbi-bpcl','2024-03-05',5)"
    )
    con.execute(
        "CREATE TABLE merchants (merchant_id VARCHAR, name VARCHAR, category VARCHAR, "
        "mcc VARCHAR, is_online BOOLEAN, city VARCHAR)"
    )
    for m in MERCHANTS:
        con.execute("INSERT INTO merchants VALUES (?,?,?,?,?,?)", list(m.values()))
    con.execute(
        "CREATE TABLE transactions (txn_id VARCHAR, user_card_id VARCHAR, merchant_id VARCHAR, "
        "txn_at TIMESTAMP, amount_inr DECIMAL(12,2), is_international BOOLEAN, "
        "statement_id VARCHAR)"
    )
    rows = [
        ("t1", "uc1", "m1", "2026-03-03 10:00", 400.00),
        ("t2", "uc2", "m1", "2026-03-10 10:00", 600.00),
        ("t3", "uc2", "m3", "2026-03-11 10:00", 300.00),
        ("t4", "uc1", "m2", "2026-03-12 10:00", 1000.00),
        ("t5", "uc1", "m2", "2026-03-13 10:00", -200.00),  # refund
        ("t6", "uc1", "m1", "2026-09-02 10:00", 9999.00),  # partial month: never counted
        ("t7", "uc3", "m4", "2026-03-04 10:00", 2000.00),
        ("t8", "uc3", "m5", "2026-03-05 10:00", 150.00),
    ]
    for r in rows:
        con.execute("INSERT INTO transactions VALUES (?,?,?,?,?,false,'s1')", list(r))
    con.execute(
        "CREATE TABLE statements (statement_id VARCHAR, user_card_id VARCHAR, statement_date DATE)"
    )
    con.execute(
        "INSERT INTO statements VALUES ('s1','uc2','2026-03-05'), ('s2','uc2','2026-04-05')"
    )
    con.execute(
        "CREATE TABLE statement_lines (line_id VARCHAR, statement_id VARCHAR, line_type VARCHAR, "
        "amount_inr DECIMAL(12,2), related_line_id VARCHAR)"
    )
    con.execute(
        "INSERT INTO statement_lines VALUES ('l1','s1','late_fee',500,NULL), "
        "('l2','s1','gst',90,'l1'), ('l3','s2','late_fee',750,NULL), ('l4','s2','gst',135,'l3')"
    )
    con.close()


@pytest.fixture
def kit(tmp_path: Path) -> Kit:
    wh = tmp_path / "warehouse.duckdb"
    _warehouse(wh)
    return Kit(
        catalog=CATALOG,
        merchants=MERCHANTS,
        warehouse_path=wh,
        labels_path=tmp_path / "labels.duckdb",
        corpus=Corpus(structural=[]),
        clauses={},
    )


# ---------------------------------------------------------------------------------------------
# Families and shared helpers
# ---------------------------------------------------------------------------------------------


def test_families_have_variants_reserved_for_the_router_train_split() -> None:
    ids: set[str] = set()
    for fam in (*t2.FAMILIES, *t3.FAMILIES, *t5.FAMILIES):
        assert len(fam.templates) >= 2
        assert fam.reserved, f"{fam.id}: nothing left for the router-train split"
        assert set(fam.v1).isdisjoint(fam.reserved)
        for t in fam.templates:
            assert t.id not in ids
            ids.add(t.id)
    with pytest.raises(ValueError, match="two variants"):
        Family("x", "T2", "d", (Template("x.a", "q", "i"),), ("x.a",))


def test_inr_groups_digits_the_indian_way() -> None:
    assert inr(148273.31) == "₹1,48,273.31"
    assert inr(500) == "₹500"
    assert inr(1000, paise=True) == "₹1,000.00"
    assert inr(12345678) == "₹1,23,45,678"


def test_only_complete_months_are_allowed() -> None:
    check_period(month_period(date(2026, 8, 1)))
    with pytest.raises(ValueError, match="complete months"):
        check_period(month_period(date(2026, 9, 1)))
    with pytest.raises(ValueError, match="complete months"):
        check_period(Period(date(2025, 9, 1), date(2025, 11, 1), "x", "x"))


def _cand(local_id: str, question: str, keep: list[str], **meta: Any) -> Candidate:
    return Candidate(
        local_id=local_id,
        type="T3",
        question=question,
        answer="a",
        value=1.0,
        value_type="number",
        evidence_ids=["sql:transactions:t1"],
        stores=["sql"],
        meta={"keep": keep, "template_text": question, **meta},
    )


def test_paraphrase_must_keep_amounts_dates_and_gst_wording() -> None:
    good = _cand("a", "How much did I spend on fuel in March 2026?", ["March 2026"])
    bad = _cand("b", "What did late fees cost me, including GST?", ["including GST"])
    apply_paraphrases(
        [good, bad],
        [
            {"id": "a", "question": "My fuel spend in March 2026, please?"},
            {"id": "b", "question": "What did late fees cost me?"},
        ],
    )
    assert good.question == "My fuel spend in March 2026, please?"
    assert bad.question == "What did late fees cost me, including GST?"
    assert "paraphrase_fallback" in bad.meta["flags"]


def test_few_shot_twins_are_rejected() -> None:
    twin = _cand("a", "What is my average monthly grocery spend?", [])
    fresh = _cand("b", "How many purchases above ₹5,000 did I make in March 2026?", [])
    refs = [("sql_examples[8]", "What is my average monthly grocery spend?")]
    reject_reference_duplicates([twin, fresh], refs)
    assert twin.rejection is not None
    assert twin.rejection.reason_code == "DUPLICATE"
    assert fresh.rejection is None


def test_unknown_warehouse_records_are_rejected(kit: Kit) -> None:
    ok = _cand("a", "q?", [])
    missing = _cand("b", "q?", [])
    missing.evidence_ids = ["sql:transactions:t999"]
    check_sql_evidence([ok, missing], kit)
    assert ok.rejection is None
    assert missing.rejection is not None
    assert "t999" in missing.rejection.note


# ---------------------------------------------------------------------------------------------
# T2
# ---------------------------------------------------------------------------------------------


def test_merchant_names_follow_the_brand_convention() -> None:
    assert t2.names_brand("Amazon.in", "Amazon")
    assert t2.names_brand("Swiggy", "Swiggy")
    assert not t2.names_brand("Amazon Pay partner merchants", "Amazon")  # generic word
    assert not t2.names_brand("Google Pay", "Google Play")
    assert t2.names_brand("IndianOil (IOCL) fuel pumps & outlets", "IndianOil")


def test_fee_threshold_is_closed_world_and_inclusive(kit: Kit) -> None:
    inst = t2.inst_fee_cap(kit, "t2-fee-cap.a", "annual_fee_inr", 499)
    assert inst.value == ["axis-ace"]  # inclusive; BPCL states no annual fee -> unknown, left out
    assert "Not stated for" in inst.answer
    assert inst.evidence_ids == [f"kg:Fee:{kit.cards['axis-ace'].one('annual_fee_inr').fact_id}"]  # type: ignore[union-attr]


def test_lounge_benefits_need_at_least_one_visit(kit: Kit) -> None:
    inst = t2.inst_benefit(kit, "t2-benefit.a", "domestic_lounge_access", "lounge")
    assert inst.value == ["axis-ace"]  # Millennia's 0-visit fact does not count


def test_merchant_rules_win_over_exclusions_and_points_need_a_rupee_value(kit: Kit) -> None:
    bpcl = kit.cards["sbi-bpcl"]
    rates = t2.rates_at_brand(kit, "BPCL", "fuel")
    # 13 points per ₹100 at ₹0.25 each, despite the card's fuel exclusion
    assert rates["sbi-bpcl"][0] == pytest.approx(3.25)
    assert rates["axis-ace"][0] == 0.0  # excluded, no merchant rule
    assert t2.category_rule(bpcl, "dining")[0] == "category"
    assert t2.category_rule(kit.cards["axis-ace"], "utilities")[0] == "excluded"
    best = t2.inst_best_merchant(kit, "t2-best-merchant.a", "Swiggy")
    assert best.value == "hdfc-millennia"  # 5% at every Swiggy merchant, food or Instamart


def test_exclusion_exceptions_and_cap_groups(kit: Kit) -> None:
    exc = t2.inst_exclusion_exception(kit, "t2-exclusion-exception.a", "fuel")
    assert exc.value == ["sbi-bpcl"]
    ace = t2.inst_cap_group(kit, "t2-cap-group.a", "axis-ace")
    assert ace.value == ["Google Pay", "Swiggy", "Zomato"]  # merchant-scoped group: merchants
    bpcl = t2.inst_cap_group(kit, "t2-cap-group.a", "sbi-bpcl")
    assert bpcl.value == ["dining", "grocery"]
    with pytest.raises(ValueError, match="merchant exceptions"):
        t2.inst_exclusion(kit, "t2-exclusion.a", "utilities")  # ACE earns at Google Pay


def test_graph_rows_are_read_like_the_gold() -> None:
    rows = [
        {"card_id": "a", "scope": "merchants", "effective_pct": 5.0},
        {"card_id": "b", "scope": "category", "effective_pct": 10.0},
        {"card_id": "c", "scope": "base_rate", "effective_pct": None},
    ]
    assert t2._from_rows(
        {"template": "cards_rewarding_merchant", "filter": "scope=merchants"}, rows
    ) == ["a"]
    assert t2._from_rows({"template": "cards_rewarding_merchant", "filter": "best"}, rows) == "b"
    assert (
        t2._from_rows({"template": "best_cards_for_category", "filter": "best_wide"}, rows) == "b"
    )


# ---------------------------------------------------------------------------------------------
# T3
# ---------------------------------------------------------------------------------------------


def test_spend_is_net_of_refunds_and_reproducible(kit: Kit) -> None:
    march = month_period(date(2026, 3, 1))
    res = t3.cat_spend(kit, "u1", "grocery", march)
    assert res is not None
    assert res.value == 800.00  # 1000 purchase - 200 refund
    assert kit.scalar(res.sql) == pytest.approx(800.00)
    gross = t3.gross(kit, "u1", "grocery", march)
    assert gross is not None
    assert gross.value == 1000.00
    assert t3.cat_spend(kit, "u1", "dining", march) is None  # too small / none


def test_card_scoped_spend_and_brand_spend(kit: Kit) -> None:
    march = month_period(date(2026, 3, 1))
    assert t3.brand_spend(kit, "u1", "Swiggy", march) is not None
    res = t3.brand_spend(kit, "u1", "Swiggy", march)
    assert res is not None
    assert res.value == 1800.00  # 400 + 600 food + 1000 - 200 Instamart
    assert res.computation["categories"] == ["food_delivery", "grocery"]
    food = t3.card_cat_spend(kit, "u1", "food_delivery", march)
    assert food is not None
    assert food.value == 900.00  # ACE: 600 Swiggy + 300 Box8


def test_fee_totals_state_gst(kit: Kit) -> None:
    period = t3.range_period(date(2026, 3, 1), date(2026, 4, 1))
    incl = t3.fee_total(kit, "u1", "late_fee", period, with_gst=True, one_card=False)
    excl = t3.fee_total(kit, "u1", "late_fee", period, with_gst=False, one_card=True)
    assert incl is not None
    assert incl.value == 1475.00  # 500 + 750 + GST 90 + 135
    assert excl is not None
    assert excl.value == 1250.00
    assert "including GST" in incl.keep
    assert "excluding GST" in excl.keep
    assert kit.scalar(incl.sql) == pytest.approx(1475.00)


# ---------------------------------------------------------------------------------------------
# T5
# ---------------------------------------------------------------------------------------------


def test_late_fee_slabs_cover_their_maximum() -> None:
    slabs = CATALOG[1]["facts"][7]["value"]
    assert t5.slab_fee(slabs, 500)[0] == 0
    assert t5.slab_fee(slabs, 500.5)[0] == 500  # first slab whose max covers the amount
    assert t5.slab_fee(slabs, 5000)[0] == 500
    assert t5.slab_fee(slabs, 7000)[0] == 750
    assert t5.slab_fee(slabs, 0)[0] == 0
    assert t5.slab_fee(slabs, 4999.5)[1] == pytest.approx(0.5)  # near a boundary


def test_whatif_earnings_floor_points_and_detect_binding_caps(kit: Kit) -> None:
    txns = [
        {"amount_inr": 250, "name": "Truffles", "category": "dining"},
        {"amount_inr": 150, "name": "Truffles", "category": "dining"},
    ]
    bpcl = t5.card_earn(kit.cards["sbi-bpcl"], txns)
    assert bpcl.problem is None
    assert bpcl.exact == pytest.approx((2 * 5 + 1 * 5) * 0.25)  # points floored per purchase
    assert bpcl.simple == pytest.approx(400 / 100 * 5 * 0.25)
    assert bpcl.term is not None
    ace = t5.card_earn(
        kit.cards["axis-ace"],
        [{"amount_inr": 20000, "name": "Swiggy", "category": "food_delivery"}],
    )
    assert ace.problem is not None
    assert "cap could bind" in ace.problem
    millennia = t5.card_earn(
        kit.cards["hdfc-millennia"],
        [{"amount_inr": 101.99, "name": "Swiggy", "category": "food_delivery"}],
    )
    assert millennia.exact == 5.09
    assert millennia.cashback_only


def test_anniversary_lookup() -> None:
    assert t5.anniversary_in(date(2024, 1, 5), date(2026, 1, 1), date(2026, 1, 31)) == date(
        2026, 1, 5
    )
    assert t5.anniversary_in(date(2024, 1, 5), date(2026, 2, 1), date(2026, 2, 28)) is None


# ---------------------------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------------------------


def test_readme_lists_families_and_graph_check(tmp_path: Path) -> None:
    entry = {
        "drafted": 3,
        "kept": 2,
        "rejected": 1,
        "reject_reasons": {"critic:AMBIGUOUS": 1},
        "run_id": "golden-t2-x",
        "ledger": {"live_calls": 2, "notional_usd": 0.1},
        "prompts": {},
        "roles": {},
        "families": family_report(t2.FAMILIES),
        "kept_by_family": {"t2-fee-cap": 2},
        "graph_check": {
            "checked": 2,
            "agree": 1,
            "no_template": 0,
            "disagreements": [
                {"qid": "t2-x", "template": "cards_by_network", "gold": ["a"], "graph": ["b"]}
            ],
        },
    }
    write_readme(tmp_path, {"T2": entry})
    text = (tmp_path / "README.md").read_text()
    assert "## Template families (T2, T3, T5)" in text
    assert "`t2-fee-cap.c`" in text  # the reserved variant is listed
    assert "1 disagree" in text
    assert "t2-x" in text


def test_kit_resolves_graph_keys(kit: Kit) -> None:
    fid = kit.cards["sbi-bpcl"].of("reward_rule")[0].fact_id
    assert f"RewardRule:{fid}" in kit.graph_keys
    assert "Card:axis-ace" in kit.graph_keys
    assert "Category:dining" in kit.graph_keys
