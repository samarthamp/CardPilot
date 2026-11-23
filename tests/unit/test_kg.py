"""Knowledge-graph building blocks without Neo4j or the LLM: keys, clause parsing, amendment
versions, quote verification of extracted links, and the catalog -> graph mapping."""

from __future__ import annotations

import json
from datetime import date
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from cardpilot.catalog.schema import CATEGORIES, FIELDS
from cardpilot.ingest.chunk import Chunk
from cardpilot.ingest.manifest import Source
from cardpilot.kg import locator
from cardpilot.kg.build import apply_amendments_2024, governed_by_rows, new_since_2022
from cardpilot.kg.extract import (
    Batch,
    Link,
    RawExtraction,
    flag_rate,
    links_from_extractions,
    migrate_to_locators,
    output_schema,
    quote_in,
    review_sample,
    save_extractions,
    save_links,
    system_prompt,
    to_locators,
)
from cardpilot.kg.locator import LocatorError, SourceTexts
from cardpilot.kg.product import _GENERIC_MERCHANT_WORDS as _GRAPH_GENERIC
from cardpilot.kg.product import FIELD_MAPPING, build_product_graph, rule_matches_brand
from cardpilot.kg.regulation import (
    build_regulation_graph,
    change_note,
    parse_clauses,
)
from cardpilot.kg.schema import (
    CHARGE_KINDS,
    FEE_FIELD_KIND,
    ISSUER_ENTITY_TYPES,
    ISSUER_NAMES,
    TERM_FIELD_KIND,
    clause_key,
    para_parent,
    parse_clause_key,
)
from cardpilot.stores.neo4j import KEY_PROPERTY, evidence_id, schema_statements
from cardpilot.synth import rules as synth_rules


def chunk(source: str, ordinal: int, text: str, section: str | None = None) -> Chunk:
    return Chunk(
        chunk_id=f"{source}:structural:{ordinal:04d}",
        source_id=source,
        strategy="structural",
        ordinal=ordinal,
        text=text,
        page_start=1,
        page_end=1,
        section=section,
    )


def source(sid: str, **extra: Any) -> Source:
    return Source(
        id=sid,
        title=sid,
        kind="regulation",
        publisher="Reserve Bank of India",
        url=f"https://example.org/{sid}",
        format="html",
        licence_note="test",
        **extra,
    )


D25, A26, MD22, A24 = (
    "rbi-cc-dc-directions-2025",
    "rbi-cc-dc-amendment-2026",
    "rbi-cc-dc-master-direction-2022",
    "rbi-cc-dc-md-2022-amendment-2024",
)

DIRECTIONS = [
    chunk(D25, 0, "Table of Contents\nPreamble text without a number."),
    chunk(
        D25,
        1,
        "22. Card-issuers shall close a card within seven working days.\n"
        "23. Further, the card-issuers shall adhere to the following:\n"
        "(1) Card-issuers shall quote APR on credit cards.\n"
        "(5) Card-issuers shall levy late payment charges only when past due for more than three "
        "days, as specified under the Income Recognition Directions, 2025\n"
        "amended from time to time.",
    ),
    chunk(
        D25,
        2,
        "(6) Interest shall be levied only on the outstanding amount.\n"
        "(i) first roman item under six\n"
        "(ii) second roman item\n"
        "(7) Changes in charges shall be prospective.\n"
        "36.\n"
        "4\n"
        "Before reporting default status to a Credit Information Company, intimate the "
        "cardholder.\n"
        "1. a numbered list line inside paragraph 36 that must not open paragraph 1",
    ),
]
AMENDMENT = [
    chunk(A26, 0, "Please refer to the Directions."),
    chunk(
        A26,
        1,
        "3. The Amendment Directions shall modify the paragraph 23(5) as below:\n"
        '"Card-issuers shall levy late payment charges only when past due for more than three '
        "days, as specified under the Asset Classification Directions, 2026\n"
        'amended from time to time."',
    ),
    chunk(A26, 2, "4. The above amendments shall come into force from April 01, 2027."),
]
MASTER = [
    chunk(
        MD22,
        0,
        "8. Closure of Credit Card\n"
        "(a) Any request for closure shall be honoured within seven working days.\n"
        "(b) A card not used for one year may be closed after notice.\n"
        "9. Interest rates\n"
        "(a) Interest charged shall be justifiable.\n"
        "(h) eighth letter item\n"
        "(i) ninth letter item, not a roman numeral\n"
        "iii\n"
        "Annex\n"
        "Illustration on calculation of the minimum amount due",
    )
]
AMENDMENT_24 = [
    chunk(
        A24,
        0,
        "2. The amended provisions are enclosed in the\nAnnex\nto this circular.\n"
        "3. Commencement from March 07, 2024.",
    ),
    chunk(
        A24,
        1,
        "Para of MD\nExisting Provision\nAmended Provision\n8(a)\n"
        "Failure to close within seven working days shall result in a penalty of ₹500 per day.\n"
        "Failure to close within seven working days shall result in a penalty of ₹500 per "
        "calendar day.",
    ),
]

SOURCES = [
    source(D25, effective_from=date(2025, 11, 28), supersedes=[MD22]),
    source(A26, effective_from=date(2027, 4, 1), amends=[D25]),
    source(MD22, effective_from=date(2022, 7, 1)),
    source(A24, effective_from=date(2024, 3, 7), amends=[MD22]),
]


@pytest.fixture
def graph() -> Any:
    chunks = {D25: DIRECTIONS, A26: AMENDMENT, MD22: MASTER, A24: AMENDMENT_24}
    return build_regulation_graph(SOURCES, chunks)


# --- keys -------------------------------------------------------------------------------------


def test_clause_keys_round_trip_and_match_the_audit_format() -> None:
    assert clause_key(D25, "23(5)") == "rbi-cc-dc-directions-2025#23(5)"
    key = clause_key(D25, "23(5)", date(2027, 4, 1))
    assert key == "rbi-cc-dc-directions-2025#23(5)@2027-04-01"
    assert parse_clause_key(key) == (D25, "23(5)", date(2027, 4, 1))
    assert para_parent("91(6)(i)") == "91(6)"
    assert para_parent("23") is None
    with pytest.raises(ValueError, match="malformed"):
        clause_key(D25, "23 (5)")


def test_evidence_ids_and_schema_cover_every_label() -> None:
    assert evidence_id("Clause", f"{D25}#23(5)") == f"kg:Clause:{D25}#23(5)"
    statements = schema_statements()
    assert all("IF NOT EXISTS" in s for s in statements)
    assert sum("IS UNIQUE" in s for s in statements) == len(KEY_PROPERTY)
    with pytest.raises(KeyError):
        evidence_id("Nope", "x")


# --- clause parsing ---------------------------------------------------------------------------


def test_parse_clauses_follows_numbering_nesting_and_chunks() -> None:
    clauses = {c.para: c for c in parse_clauses(D25, DIRECTIONS)}
    assert list(clauses) == ["22", "23", "23(1)", "23(5)", "23(6)", "23(6)(i)", "23(6)(ii)",
                             "23(7)", "36"]  # fmt: skip
    # The parent's text includes its sub-items and cites every chunk that holds them.
    assert "levy late payment charges" in clauses["23"].text
    assert clauses["23"].chunk_ids == [f"{D25}:structural:0001", f"{D25}:structural:0002"]
    assert clauses["23(5)"].chunk_ids == [f"{D25}:structural:0001"]
    assert clauses["23(6)"].own_text.startswith("(6) Interest")
    # A bare "36." line opens the paragraph; the lone footnote digit is dropped; a lower
    # number ("1. ...") stays inside paragraph 36.
    assert clauses["36"].text.startswith("36.\nBefore reporting")
    assert "\n4\n" not in clauses["36"].text
    assert "numbered list line" in clauses["36"].text


def test_letter_i_after_h_is_a_letter_and_annex_ends_the_clauses() -> None:
    clauses = {c.para: c for c in parse_clauses(MD22, MASTER)}
    assert "9(i)" in clauses
    assert "9(h)(i)" not in clauses
    assert clauses["8"].title == "Closure of Credit Card"
    assert all("Illustration" not in c.text for c in clauses.values())
    # An inline "... enclosed in the / Annex / to this circular." does not stop parsing.
    amendment = {c.para for c in parse_clauses(A24, AMENDMENT_24)}
    assert amendment == {"2", "3"}


def test_dates_supersession_and_the_2026_substitution(graph: Any) -> None:
    old = graph.clauses[f"{D25}#23(5)"]
    new = graph.clauses[f"{D25}#23(5)@2027-04-01"]
    assert (old.effective_from, old.effective_to) == (date(2025, 11, 28), date(2027, 3, 31))
    assert new.effective_from == date(2027, 4, 1)
    assert new.effective_to is None
    assert new.version_of == old.key
    assert new.text_source_id == A26
    assert new.chunk_ids == [f"{A26}:structural:0001"]
    assert "Asset Classification Directions, 2026" in new.text
    (link,) = graph.versions
    assert (link.old_key, link.new_key, link.effective_from) == (old.key, new.key, date(2027, 4, 1))
    assert "2025" in link.note
    assert "2026" in link.note
    md = graph.clauses[f"{MD22}#8(a)"]
    assert md.effective_to == date(2025, 11, 27)
    assert md.effective_to_scope == "commercial banks"


def test_change_note_ignores_labels_and_dash_styles() -> None:
    note = change_note("(5) Directions – 2025 apply", "Directions - 2026 apply")
    assert note == "'2025' -> '2026'"
    assert change_note("same text", "same text") == "no textual change"


def test_stated_commencement_must_match_the_manifest() -> None:
    wrong = [*SOURCES[:1], source(A26, effective_from=date(2027, 5, 1), amends=[D25])]
    with pytest.raises(ValueError, match="comes into force"):
        build_regulation_graph(wrong, {D25: DIRECTIONS, A26: AMENDMENT})


# --- extraction verification ------------------------------------------------------------------


def raw(task: str, output: dict[str, Any]) -> RawExtraction:
    empty: dict[str, Any] = {
        "correspondences": [],
        "topics": [],
        "charge_links": [],
        "amendments_2024": [],
    }
    return RawExtraction(
        task=task,
        batch_id=f"{task}-00",
        items=[],
        prompt_version="kg-links-v1",
        requested_model="claude-opus-5-5",
        effort="medium",
        model="claude-opus-5-5",
        cache_key="k",
        cache_hit=False,
        usage={"input": 1, "output": 1, "cache_read": 0, "cache_creation": 0},
        notional_usd=0.1,
        output=empty | output,
    )


def test_quote_matching_is_robust_to_layout_but_not_to_paraphrase() -> None:
    text = "Card-issuers shall levy late\npayment charges – only when ‘past due’"
    assert quote_in("levy late payment charges - only when 'past due'", text)
    assert not quote_in("charge a late fee only when overdue", text)
    assert not quote_in("late", text)  # too short to verify anything


def test_links_are_verified_and_flagged(graph: Any) -> None:
    raws = [
        raw(
            "correspondence",
            {
                "correspondences": [
                    {
                        "old_para": "8(a)",
                        "new_paras": ["22"],
                        "change": "same",
                        "note": "closure within seven working days",
                        "quote_old": "request for closure shall be honoured within seven",
                        "quote_new": "shall close a card within seven working days",
                    },
                    {
                        "old_para": "8(b)",
                        "new_paras": [],
                        "change": "removed",
                        "note": "dropped",
                        "quote_old": "this text is not in the clause at all",
                        "quote_new": "",
                    },
                    {
                        "old_para": "99(z)",
                        "new_paras": ["22"],
                        "change": "same",
                        "note": "",
                        "quote_old": "",
                        "quote_new": "",
                    },
                ]
            },
        ),
        raw(
            "topics",
            {
                "topics": [
                    {"doc": "B", "para": "23(5)", "topic": "late_fee",
                     "quote": "levy late payment charges only when past due"},
                    {"doc": "B", "para": "[23(6)]", "topic": "interest",
                     "quote": "Interest shall be levied only on the outstanding amount"},
                ]
            },
        ),
        raw(
            "charges",
            {
                "charge_links": [
                    {"charge_kind": "late_payment_fee", "doc": "B", "para": "23(5)",
                     "role": "primary", "quote": "levy late payment charges only when past due"}
                ]
            },
        ),
        raw(
            "amendments_2024",
            {
                "amendments_2024": [
                    {"para": "8(a)", "amended_ref": "8(a)", "kind": "amended",
                     "existing_text": "Failure to close within seven working days shall result "
                     "in a penalty of ₹500 per day.", "note": "per day -> per calendar day"}
                ]
            },
        ),
    ]  # fmt: skip
    links = links_from_extractions(raws, graph, AMENDMENT_24)
    by_rel = {lk.rel: lk for lk in links}
    assert by_rel["SUCCEEDED_BY"].quote_ok
    assert by_rel["SUCCEEDED_BY"].dst == f"{D25}#22"
    removed = by_rel["REMOVED"]
    assert removed.src == f"{MD22}#8(b)"
    assert not removed.quote_ok
    assert removed.flags == ["quote_old not found in the 2022 clause"]
    assert by_rel["UNRESOLVED"].flags[0].startswith("unknown Document A clause")
    assert {lk.dst for lk in links if lk.rel == "ABOUT"} == {"late_fee", "interest"}
    amended = by_rel["AMENDED_BY"]
    assert amended.quote_ok
    assert amended.props["chunk_ids"] == [f"{A24}:structural:0001"]
    assert 0 < flag_rate(links)["all"] < 1

    # The 2024 amendment yields an earlier version, and the 2022 clause starts on 7 March 2024.
    (old,) = apply_amendments_2024(graph, links)
    assert old.key == f"{MD22}#8(a)@2022-07-01"
    assert (old.effective_from, old.effective_to) == (date(2022, 7, 1), date(2024, 3, 6))
    assert graph.clauses[f"{MD22}#8(a)"].effective_from == date(2024, 3, 7)

    # GOVERNED_BY rows reach every version of the governing clause.
    rows = governed_by_rows(graph, links)
    assert {r["key"] for r in rows} == {f"{D25}#23(5)", f"{D25}#23(5)@2027-04-01"}

    # 2025 clauses without a 2022 predecessor in their family are new.
    new = new_since_2022(graph, links)
    assert new[f"{D25}#22"] is False
    assert new[f"{D25}#23(5)"] is True

    sample = review_sample(links, graph, n=3)
    assert len(sample) == 3
    assert all(row["verdict"] is None for row in sample)


def test_prompt_and_schema_are_static_across_batches(graph: Any) -> None:
    system = system_prompt(graph, AMENDMENT_24)
    assert "[23(5)]" in system
    assert "[8(a)]" in system
    assert "late_fee" in system
    assert "Existing Provision" in system
    schema = output_schema()
    assert set(schema["required"]) == {
        "correspondences", "topics", "charge_links", "amendments_2024",
    }  # fmt: skip
    assert "8(a)" in Batch("correspondence", "c-00", ("A:8(a)",)).user_prompt()
    with pytest.raises(ValueError, match="unknown task"):
        Batch("nope", "x", ()).user_prompt()


# --- product subgraph -------------------------------------------------------------------------


def fact(field: str, value: Any, **extra: Any) -> dict[str, Any]:
    return {
        "field": field,
        "value": value,
        "unit": extra.get("unit", ""),
        "conditions": extra.get("conditions", ""),
        "verified": extra.get("verified", False),
        "source": {"id": "doc", "page": 3, "quote": f"quote for {field}"},
    }


CATALOG = [
    {
        "card_id": "test-card",
        "name": "Test Bank Shop Credit Card",
        "issuer": "hdfc",
        "segment": "cashback",
        "facts": [
            fact("network", ["Visa", "RuPay"]),
            fact("annual_fee_inr", 500),
            fact("annual_fee_waiver", {"spend_inr": 150000, "period": "year"}),
            fact("forex_markup_pct", 3.5),
            fact("late_payment_fee_slabs", [{"min_due_inr": 0, "max_due_inr": 500, "fee_inr": 0}]),
            fact("reward_rule", {"category": "online_shopping", "merchants": ["Amazon.in"],
                                 "earn_type": "cashback", "rate": 5, "per_inr": None, "cap": None,
                                 "cap_unit": None, "cap_period": None}, conditions="Prime only"),
            fact("reward_rule", {"category": "online_shopping", "merchants": ["Amazon.in"],
                                 "earn_type": "cashback", "rate": 3, "per_inr": None, "cap": None,
                                 "cap_unit": None, "cap_period": None}, conditions="non-Prime"),
            fact("reward_exclusion", "fuel"),
            fact("reward_exclusion", "not_a_category"),
            fact("domestic_lounge_access", {"visits": 4, "period": "year",
                                            "spend_condition_inr": 50000}),
            fact("min_amount_due", {"pct_of_outstanding": 5, "floor_inr": None, "plus": "EMIs"}),
            fact("welcome_benefit", "1000 points"),
        ],
    }
]  # fmt: skip
MERCHANTS = [
    {"merchant_id": "m1", "name": "Amazon", "category": "online_shopping", "mcc": "5311",
     "is_online": True, "city": None},
    {"merchant_id": "m2", "name": "Swiggy - Instamart", "category": "grocery", "mcc": "5411",
     "is_online": True, "city": None},
]  # fmt: skip


def test_every_catalog_field_has_a_graph_mapping() -> None:
    assert set(FIELD_MAPPING) == set(FIELDS)
    mapped = set(FEE_FIELD_KIND) | set(TERM_FIELD_KIND)
    assert set(FEE_FIELD_KIND.values()) <= set(CHARGE_KINDS)
    assert mapped < set(FIELDS)


def test_catalog_to_graph_keeps_every_fact_with_provenance() -> None:
    graph = build_product_graph(CATALOG, MERCHANTS)
    assert [c["name"] for c in graph.categories] == list(CATEGORIES)
    assert {e["network"] for e in graph.on_network} == {"Visa", "RuPay"}
    # Two conditional rules for one category stay two nodes, each with its condition.
    rules = sorted(graph.reward_rules, key=lambda r: r["rate"])
    assert [(r["rate"], r["conditions"]) for r in rules] == [(3, "non-Prime"), (5, "Prime only")]
    assert len({r["fact_id"] for r in rules}) == 2
    assert all(r["fact_id"].startswith("test-card:reward_rule:") for r in rules)
    # Named merchants match by brand (Amazon.in names Amazon), not Swiggy.
    assert {(m["merchant_id"]) for m in graph.rule_merchants} == {"m1"}
    # The single waiver is attached to the annual fee node, with its own provenance.
    (annual,) = [f for f in graph.fees if f["kind"] == "annual_fee"]
    assert annual["amount_inr"] == 500
    assert annual["waiver_spend_inr"] == 150000
    assert annual["waiver_quote"] == "quote for annual_fee_waiver"
    (forex,) = [f for f in graph.fees if f["kind"] == "forex_markup"]
    assert forex["pct"] == 3.5
    assert forex["source_id"] == "doc"
    assert forex["page"] == 3
    (slabs,) = [f for f in graph.fees if f["kind"] == "late_payment_fee"]
    assert slabs["slabs"].startswith("[{")
    assert graph.exclusions[0]["category"] == "fuel"
    assert len(graph.skipped) == 1
    assert graph.skipped[0].endswith("unknown category 'not_a_category'")
    (lounge,) = graph.benefits[:1]
    assert (lounge["kind"], lounge["visits"], lounge["spend_condition_inr"]) == (
        "domestic_lounge_access", 4, 50000,
    )  # fmt: skip
    (term,) = graph.terms
    assert term["kind"] == "minimum_amount_due"
    assert term["pct_of_outstanding"] == 5
    assert {m["brand"] for m in graph.merchants} == {"Amazon", "Swiggy"}


def test_reward_rule_nodes_carry_their_cap_group() -> None:
    shared = {"category": "dining", "merchants": [], "earn_type": "points", "rate": 5,
              "per_inr": 100, "cap": 5000, "cap_unit": "points", "cap_period": "month",
              "cap_group": "test-card:5x"}  # fmt: skip
    card = {**CATALOG[0], "facts": [
        fact("reward_rule", shared),
        fact("reward_rule", {**shared, "category": "grocery"}),
        fact("reward_rule", {**shared, "category": "all_other", "cap": None, "cap_unit": None,
                             "cap_period": None, "cap_group": None}),
    ]}  # fmt: skip
    graph = build_product_graph([card], MERCHANTS)
    groups = {r["category"]: r["cap_group"] for r in graph.reward_rules}
    assert groups == {"dining": "test-card:5x", "grocery": "test-card:5x", "all_other": None}
    # the CATALOG rules have no cap_group key at all
    assert {r["cap_group"] for r in build_product_graph(CATALOG, MERCHANTS).reward_rules} == {None}


def test_two_waivers_are_kept_as_separate_fee_nodes() -> None:
    card = {**CATALOG[0], "facts": [
        fact("annual_fee_inr", 500),
        fact("annual_fee_waiver", {"spend_inr": 100000, "period": "year"}),
        fact("annual_fee_waiver", {"spend_inr": 200000, "period": "year"}, conditions="tier 2"),
    ]}  # fmt: skip
    graph = build_product_graph([card])
    waivers = [f for f in graph.fees if f["field"] == "annual_fee_waiver"]
    assert sorted(f["waiver_spend_inr"] for f in waivers) == [100000, 200000]
    assert all(f["kind"] == "annual_fee" for f in waivers)


def test_identical_facts_get_distinct_ids() -> None:
    card = {**CATALOG[0], "facts": [fact("reward_exclusion", "fuel")] * 2}
    graph = build_product_graph([card])
    ids = [e["fact_id"] for e in graph.exclusions]
    assert len(set(ids)) == 2
    assert ids[1].endswith("#2")


def test_brand_matching() -> None:
    assert rule_matches_brand("Amazon.in", "Amazon")
    assert rule_matches_brand("Swiggy", "Swiggy")
    assert not rule_matches_brand("partner merchants", "Partner")
    assert not rule_matches_brand("Flipkart", "Amazon")
    # a group of merchants, not Amazon itself (icici-amazon-pay's 2% partner rule)
    assert not rule_matches_brand("Amazon Pay partner merchants", "Amazon")


def test_brand_matching_agrees_with_the_synthetic_generator() -> None:
    # The graph's FOR_MERCHANT edges must say what the warehouse earns: a rule linked to a
    # merchant the generator never rewards there would make A2 and A3 disagree on one fact.
    names = [
        "Amazon Pay partner merchants",
        "Amazon.in",
        "Swiggy",
        "Swiggy & Zomato",
        "Tata CLiQ",
        "Cult.fit",
        "BookMyShow",
        "Axis Bank Travel EDGE Portal",
        "Google Pay",
        "HP Pay app",
        "GyFTR",
        "select brands",
        "Flipkart",
    ]
    brands = [
        "Amazon",
        "Swiggy",
        "Zomato",
        "Tata CLiQ",
        "Cult.fit",
        "Axis",
        "Google",
        "HP",
        "Partner",
        "Flipkart",
        "BookMyShow",
        "Myntra",
    ]
    assert _GRAPH_GENERIC == synth_rules._GENERIC_MERCHANT_WORDS

    def generator_matches(name: str, brand: str) -> bool:
        usable = not (synth_rules.merchant_match_key(name)[1] & synth_rules._GENERIC_MERCHANT_WORDS)
        rule = synth_rules.RewardRule(
            index=0,
            category="online_shopping",
            merchants=(name,) if usable else (),
            earn_type="cashback",
            rate=Fraction(1),
            per_inr=None,
            cap_kind=None,
            cap_value=0,
            cap_period="cycle",
            _match_keys=(synth_rules.merchant_match_key(name),) if usable else (),
        )
        return rule.matches_brand(synth_rules.merchant_brand(brand))

    for name in names:
        for brand in brands:
            assert rule_matches_brand(name, brand) == generator_matches(name, brand), (name, brand)


# --- issuers --------------------------------------------------------------------------------


def test_issuers_carry_an_entity_type() -> None:
    assert set(ISSUER_ENTITY_TYPES) == set(ISSUER_NAMES)
    assert ISSUER_ENTITY_TYPES["sbi-card"] == "nbfc"
    assert {ISSUER_ENTITY_TYPES[i] for i in ("hdfc", "icici", "axis")} == {"bank"}
    graph = build_product_graph(CATALOG, MERCHANTS)
    assert graph.issuers == [{"issuer_id": "hdfc", "name": "HDFC Bank", "entity_type": "bank"}]


# --- locators -------------------------------------------------------------------------------

PROVISION = "Failure to close within seven working days shall result in a penalty of ₹500 per day."
# The parsed amendment as the locator sees it: the provision broken across lines.
PARSED_A24 = (
    "Para of MD\nExisting Provision\nAmended Provision\n8(a)\n"
    "Failure to close within seven working days shall\nresult in a penalty of ₹500 per day.\n"
    "Failure to close within seven working days shall result in a penalty of ₹500 per "
    "calendar day.\n"
)


def test_locator_round_trip_and_whitespace_collapse() -> None:
    exact = "Failure to close within seven working days shall\nresult in a penalty of ₹500 per day."
    for text in (exact, PROVISION):  # the source's own span, and the same with spaces collapsed
        loc = locator.make(text, A24, PARSED_A24)
        assert set(loc) == {"source_id", "sha256", "prefix", "suffix"}
        assert len(loc["prefix"]) <= locator.ANCHOR_CHARS >= len(loc["suffix"])
        assert locator.resolve(loc, PARSED_A24) == text
    # Same anchors, other text in between: the hash tells them apart.
    loc = locator.make(PROVISION, A24, PARSED_A24)
    with pytest.raises(LocatorError, match="not found"):
        locator.resolve(loc, PARSED_A24.replace("₹500 per day", "₹600 per day"))
    with pytest.raises(LocatorError, match="not found"):
        locator.make("Failure to close within ten working days.", A24, PARSED_A24)
    with pytest.raises(LocatorError, match="incomplete"):
        locator.resolve({"source_id": A24}, PARSED_A24)
    with pytest.raises(LocatorError, match="missing"):
        locator.parsed_text("no-such-source", Path("/nonexistent"))


def test_saved_amendments_hold_locators_and_rebuild_the_same_version(
    graph: Any, tmp_path: Path
) -> None:
    item = {"para": "8(a)", "amended_ref": "8(a)", "kind": "amended",
            "existing_text": PROVISION, "note": "per day -> per calendar day"}  # fmt: skip
    inserted = {"para": "8(a)", "amended_ref": "8(a)(i)", "kind": "inserted",
                "existing_text": "", "note": "new sub-item"}  # fmt: skip
    legacy = raw("amendments_2024", {"amendments_2024": [item, inserted]})
    texts = SourceTexts.of({A24: PARSED_A24})
    located = to_locators(legacy, texts)
    saved_item = located.output["amendments_2024"][0]
    assert "existing_text" not in saved_item
    assert saved_item["existing_ref"]["source_id"] == A24
    assert legacy.output["amendments_2024"][0]["existing_text"] == PROVISION  # not mutated

    before = links_from_extractions([legacy], graph, AMENDMENT_24)
    after = links_from_extractions([located], graph, AMENDMENT_24, texts)
    (lb,) = [lk for lk in before if lk.props["kind"] == "amended"]
    (la,) = [lk for lk in after if lk.props["kind"] == "amended"]
    assert la.props["existing_text"] == lb.props["existing_text"] == PROVISION
    assert (la.link_id, la.quote_ok, la.props["chunk_ids"]) == (
        lb.link_id, lb.quote_ok, lb.props["chunk_ids"],
    )  # fmt: skip

    # links.jsonl keeps the locator, never the text.
    save_links(after, tmp_path / "links.jsonl")
    written = (tmp_path / "links.jsonl").read_text(encoding="utf-8")
    assert PROVISION not in written  # only the 60-character anchors
    assert "existing_text" not in written
    assert "existing_ref" in written

    # Links read back from links.jsonl resolve their locator when the version is built.
    read_back = [Link(**json.loads(line)) for line in written.splitlines()]
    (old,) = apply_amendments_2024(graph, read_back, texts)
    assert old.text == PROVISION

    # A locator that no longer resolves fails loudly.
    with pytest.raises(LocatorError):
        links_from_extractions([located], graph, AMENDMENT_24, SourceTexts.of({A24: "other"}))

    # A long passage that cannot be located is dropped (and so flagged), not saved verbatim.
    long_item = {**item, "existing_text": "x " * 200}
    dropped = to_locators(raw("amendments_2024", {"amendments_2024": [long_item]}), texts)
    assert dropped.output["amendments_2024"][0]["existing_text"] == ""
    with pytest.raises(LocatorError):
        to_locators(raw("amendments_2024", {"amendments_2024": [long_item]}), texts, strict=True)


def test_migration_rewrites_both_files_in_place(graph: Any, tmp_path: Path) -> None:
    item = {"para": "8(a)", "amended_ref": "8(a)", "kind": "amended",
            "existing_text": PROVISION, "note": "n"}  # fmt: skip
    legacy = raw("amendments_2024", {"amendments_2024": [item]})
    save_extractions([raw("topics", {}), legacy], tmp_path / "extractions.jsonl")
    links = links_from_extractions([legacy], graph, AMENDMENT_24)
    with (tmp_path / "links.jsonl").open("w", encoding="utf-8") as handle:  # the old format
        for link in links:
            handle.write(json.dumps({"props": link.props, "task": link.task}) + "\n")
    texts = SourceTexts.of({A24: PARSED_A24})
    assert migrate_to_locators(tmp_path, texts) == {"extractions.jsonl": 1, "links.jsonl": 1}
    assert migrate_to_locators(tmp_path, texts) == {"extractions.jsonl": 0, "links.jsonl": 0}
    for name in ("extractions.jsonl", "links.jsonl"):
        assert PROVISION[:80] not in (tmp_path / name).read_text(encoding="utf-8")
    lines = (tmp_path / "extractions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    migrated = RawExtraction(**json.loads(lines[1]))
    (link,) = links_from_extractions([migrated], graph, AMENDMENT_24, texts)
    assert link.props["existing_text"] == PROVISION
