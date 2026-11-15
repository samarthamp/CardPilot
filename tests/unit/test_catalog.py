from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cardpilot.catalog import extract
from cardpilot.catalog.cli import verified_facts
from cardpilot.catalog.extract import (
    CardExtraction,
    SupplementRequest,
    build_supplement_prompt,
    expand_indian_units,
    extract_all,
    extract_supplement,
    fact_id,
    load_extraction,
    load_supplement_plan,
    locate_number,
    parse_source_ref,
    render_pages,
    review_flags,
    save_extraction,
)
from cardpilot.catalog.schema import FIELDS, ExtractedFact, ReviewDecision, TargetCard
from cardpilot.config import LLMSettings, ModelRole
from cardpilot.ingest.manifest import Source
from cardpilot.ingest.parse import Page, ParsedDocument
from cardpilot.llm.client import QuotaPausedError
from helpers import FakeRunner, cli_payload, make_client

FACT = ExtractedFact(
    field="annual_fee_inr",
    value=499,
    unit="INR",
    conditions="",
    quote="Annual fee: Rs. 499",
    source_id="axis-mitc",
    page=3,
)


def _card(card_id: str, issuer: str) -> TargetCard:
    return TargetCard(card_id=card_id, name=card_id.upper(), issuer=issuer, segment="test")


def test_fact_ids_depend_on_content_not_position() -> None:
    same = FACT.model_copy()
    changed = FACT.model_copy(update={"value": 500})

    assert fact_id("axis-ace", FACT) == fact_id("axis-ace", same)
    assert fact_id("axis-ace", FACT) != fact_id("axis-ace", changed)
    assert fact_id("axis-ace", FACT).startswith("axis-ace:annual_fee_inr:")


def test_extraction_round_trips_through_disk(tmp_path: Path) -> None:
    card = _card("axis-ace", "axis")
    save_extraction(CardExtraction(card, [FACT], "notes", []), tmp_path)

    loaded = load_extraction(card, tmp_path)

    assert loaded is not None
    assert loaded.facts == [FACT]
    assert load_extraction(_card("missing", "axis"), tmp_path) is None


def test_one_failing_card_does_not_lose_the_others(
    llm_settings: LLMSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    cards = [_card("a1", "axis"), _card("a2", "axis"), _card("h1", "hdfc")]

    def fake_extract(client: Any, card: TargetCard, *args: Any) -> CardExtraction:
        if card.card_id == "a1":
            raise RuntimeError("bad output")
        return CardExtraction(card, [FACT], "", [])

    monkeypatch.setattr(extract, "extract_card", fake_extract)
    finished: list[str] = []

    done, failures = extract_all(
        make_client(llm_settings, FakeRunner()),
        cards,
        [],
        {},
        on_done=lambda e: finished.append(e.card.card_id),
    )

    assert [e.card.card_id for e in done] == ["a2", "h1"]
    assert sorted(finished) == ["a2", "h1"]
    assert set(failures) == {"a1"}


def test_a_quota_pause_skips_the_rest_of_that_issuer(
    llm_settings: LLMSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    cards = [_card("a1", "axis"), _card("a2", "axis"), _card("h1", "hdfc")]

    def fake_extract(client: Any, card: TargetCard, *args: Any) -> CardExtraction:
        if card.card_id == "a1":
            raise QuotaPausedError("usage limit reached")
        return CardExtraction(card, [FACT], "", [])

    monkeypatch.setattr(extract, "extract_card", fake_extract)

    done, failures = extract_all(make_client(llm_settings, FakeRunner()), cards, [], {})

    assert [e.card.card_id for e in done] == ["h1"]
    assert set(failures) == {"a1", "a2"}
    assert failures["a2"].startswith("paused")


# --- quote verification (regressions from the 2026-11-21 queue: 102 of 354 facts flagged) ------


def _doc_with_table() -> dict[str, ParsedDocument]:
    page = Page(
        number=3,
        text="Fee Waiver : Retail spends of ₹4 lakh within 12 billing cycles.",
        tables=[
            [
                ["Card", "Joining", "Annual"],
                ["ACE Credit Card", "499 (Waived on\nspends of INR10000)", "499"],
            ],
            [
                ["Total amount due", "Late fee"],
                ["INR 501 to INR 5,000", "INR 500"],
                ["above INR 50,000", "INR 1,300"],
            ],
        ],
    )
    return {
        "axis-mitc": ParsedDocument(source_id="axis-mitc", format="pdf", title="t", pages=[page])
    }


def _fact(field: str, value: object, quote: str) -> ExtractedFact:
    return ExtractedFact(field=field, value=value, quote=quote, source_id="axis-mitc", page=3)


def test_a_quote_from_a_multi_line_table_cell_is_found() -> None:
    fact = _fact(
        "joining_fee_inr", 499, "ACE Credit Card | 499 (Waived on spends of INR10000) | 499"
    )
    assert review_flags(fact, _doc_with_table(), {"axis-mitc"}) == []


def test_lakh_amounts_match_their_digits() -> None:
    fact = _fact(
        "annual_fee_waiver",
        {"spend_inr": 400000, "period": "card anniversary year"},
        "Retail spends of ₹4 lakh within 12 billing cycles",
    )
    assert review_flags(fact, _doc_with_table(), {"axis-mitc"}) == []
    assert expand_indian_units("₹1.5 lakh and 2 crore") == "₹150000 and 20000000"


def test_slab_numbers_are_checked_against_the_page() -> None:
    slabs = [
        {"min_due_inr": 501, "max_due_inr": 5000, "fee_inr": 500},
        {"min_due_inr": 50001, "max_due_inr": None, "fee_inr": 1300},  # "above 50,000"
    ]
    ok = _fact("late_payment_fee_slabs", slabs, "INR 501 to INR 5,000 | INR 500")
    assert review_flags(ok, _doc_with_table(), {"axis-mitc"}) == []

    invented = [*slabs, {"min_due_inr": 90000, "max_due_inr": None, "fee_inr": 1700}]
    bad = _fact("late_payment_fee_slabs", invented, "INR 501 to INR 5,000 | INR 500")
    flags = review_flags(bad, _doc_with_table(), {"axis-mitc"})
    assert flags == [
        "number not in quote: 1700 (not in this card's documents), "
        "90000 (not in this card's documents)"
    ]


def test_number_flags_say_where_else_in_the_cards_documents_a_number_appears() -> None:
    # H1 feedback (2026-11-22): a lounge fact quoted the product page ("4 visits a year") while
    # its ₹50,000 spend condition came from the card's T&C PDF; the reviewer couldn't see that.
    docs = _doc_with_table()
    tnc = Page(number=1, text="ACE Credit Card | 50,000 | Previous 3 calendar months")
    docs["axis-ace-tnc"] = ParsedDocument(
        source_id="axis-ace-tnc", format="pdf", title="t", pages=[tnc]
    )
    fact = _fact(
        "domestic_lounge_access",
        {"visits": 4, "period": "year", "spend_condition_inr": 50000},
        "Enjoy 4 complimentary lounge visits per calendar year at select domestic airports",
    )
    # quote isn't on the fixture page, so also "quote not found"; the number flag is what matters
    flags = review_flags(fact, docs, {"axis-mitc", "axis-ace-tnc"})
    number_flag = next(f for f in flags if f.startswith("number not in quote"))
    assert "axis-ace-tnc p1" in number_flag  # the T&C PDF, where the spend condition really is
    # a whole-token match only: 50000 must not be found inside 150000
    assert (
        locate_number(
            "50000",
            {
                "x": ParsedDocument(
                    source_id="x",
                    format="pdf",
                    title="t",
                    pages=[Page(number=1, text="Rs 1,50,000")],
                )
            },
            {"x"},
        )
        == []
    )
    assert locate_number(
        "3.5",
        {
            "x": ParsedDocument(
                source_id="x", format="pdf", title="t", pages=[Page(number=2, text="markup 3.50%")]
            )
        },
        {"x"},
    ) == ["x p2"]


# --- targeted extraction after H1 (2026-11-29) --------------------------------------------------


def test_source_refs_and_requests() -> None:
    assert parse_source_ref("axis-mitc") == ("axis-mitc", None)
    assert parse_source_ref("axis-mitc:45") == ("axis-mitc", {45})
    assert parse_source_ref("tnc:15-16") == ("tnc", {15, 16})
    with pytest.raises(ValueError, match="bad page range"):
        parse_source_ref("tnc:16-15")
    every = SupplementRequest(card_id="c", fields=["all"], sources=["s"], why="w")
    assert every.fields == list(FIELDS)
    with pytest.raises(ValueError, match="unknown or missing fields"):
        SupplementRequest(card_id="c", fields=["not_a_field"], sources=["s"], why="w")


def test_one_supplement_request_per_card(tmp_path: Path) -> None:
    plan = tmp_path / "plan.yaml"
    plan.write_text(
        "- {card_id: a, fields: [network], sources: [s], why: x}\n"
        "- {card_id: a, fields: [annual_fee_inr], sources: [s], why: y}\n"
    )
    with pytest.raises(ValueError, match="one supplement request per card"):
        load_supplement_plan(plan)
    assert load_supplement_plan(tmp_path / "missing.yaml") == []


def _source(source_id: str = "axis-mitc") -> Source:
    return Source(
        id=source_id,
        title="t",
        kind="mitc",
        publisher="p",
        url="https://x",
        format="pdf",
        issuer="axis",
        licence_note="n",
    )


def test_render_pages_keeps_only_the_named_pages_and_their_numbers() -> None:
    doc = ParsedDocument(
        source_id="axis-mitc",
        format="pdf",
        title="t",
        pages=[Page(number=n, text=f"page {n} text") for n in (44, 45, 46)],
    )
    text = render_pages(_source(), doc, {45})
    assert '<page n="45">' in text
    assert "page 45 text" in text
    assert "page 44 text" not in text
    assert "page 46 text" not in text
    with pytest.raises(ValueError, match="no page"):
        render_pages(_source(), doc, {99})


def test_supplement_asks_only_for_new_facts_and_drops_unrequested_ones(
    llm_settings: LLMSettings,
) -> None:
    card = _card("axis-myzone", "axis")
    existing = [_fact("network", "Visa", "Visa")]
    prompt = build_supplement_prompt(card, "<documents/>", ["reward_point_value_inr"], existing)
    assert 'network: "Visa"' in prompt
    assert "Do not return them again" in prompt

    payload = {
        "facts": [
            {
                "field": "reward_point_value_inr",
                "value_json": "0.2",
                "unit": "INR",
                "conditions": "From the negative-points conversion.",
                "quote": "1000 Negative Reward Points X INR 0.20 per Reward Point",
                "source_id": "axis-mitc",
                "page": 45,
            },
            {
                "field": "annual_fee_inr",
                "value_json": "500",
                "unit": "INR",
                "conditions": "",
                "quote": "q",
                "source_id": "axis-mitc",
                "page": 45,
            },
        ],
        "notes": "",
    }
    roles = {**llm_settings.roles, "extractor": ModelRole(model="claude-opus-5-5", effort="high")}
    with_extractor = llm_settings.model_copy(update={"roles": roles})
    runner = FakeRunner(
        [
            (
                0,
                cli_payload(
                    model="claude-opus-5-5", result=json.dumps(payload), structured_output=payload
                ),
            )
        ]
    )
    doc = ParsedDocument(
        source_id="axis-mitc",
        format="pdf",
        title="t",
        pages=[Page(number=45, text="1000 Negative Reward Points X INR 0.20 per Reward Point")],
    )
    request = SupplementRequest(
        card_id="axis-myzone", fields=["reward_point_value_inr"], sources=["axis-mitc:45"], why="w"
    )
    out = extract_supplement(
        make_client(with_extractor, runner),
        card,
        request,
        {"axis-mitc": _source()},
        {"axis-mitc": doc},
        existing,
    )
    assert [(f.field, f.value) for f in out.facts] == [("reward_point_value_inr", 0.2)]
    assert out.dropped == ["annual_fee_inr: not requested"]
    sent = runner.calls[0]["input"]
    assert '<page n="45">' in sent


def test_verified_facts_apply_h1_edits_and_drop_rejects() -> None:
    kept, edited, rejected = (
        _fact("network", "Visa", "Visa"),
        _fact("annual_fee_inr", 499, "Annual fee 499"),
        _fact("joining_fee_inr", 999, "Joining fee 999"),
    )
    base = CardExtraction(_card("c", "axis"), [kept, edited, rejected], "", [])
    decisions = {
        fact_id("c", edited): ReviewDecision(
            item_id=fact_id("c", edited), decision="edit", value=500, conditions="new", ts=1.0
        ),
        fact_id("c", rejected): ReviewDecision(
            item_id=fact_id("c", rejected), decision="reject", ts=1.0
        ),
    }
    facts = verified_facts("c", base, decisions)
    assert [(f.field, f.value, f.conditions) for f in facts] == [
        ("network", "Visa", ""),
        ("annual_fee_inr", 500, "new"),
    ]
