"""Entity linker: aliases, misspellings, overlaps, false positives, patterns and the lazy
embedding fallback (with a fake encoder; no model is loaded)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from cardpilot.kg.link import EntityLinker, EntitySpan, build_dictionary, tokenize

CARDS = [
    {"card_id": "hdfc-millennia", "name": "HDFC Bank Millennia Credit Card"},
    {"card_id": "axis-ace", "name": "Axis Bank ACE Credit Card"},
    {"card_id": "icici-amazon-pay", "name": "Amazon Pay ICICI Bank Credit Card"},
    {"card_id": "sbi-cashback", "name": "Cashback SBI Card"},
    {"card_id": "icici-sapphiro", "name": "ICICI Bank Sapphiro Credit Card"},
    {"card_id": "hdfc-swiggy", "name": "Swiggy HDFC Bank Credit Card"},
]
MERCHANTS = [
    {"merchant_id": "m1", "name": "Swiggy", "category": "food_delivery"},
    {"merchant_id": "m2", "name": "Swiggy - Instamart", "category": "grocery"},
    {"merchant_id": "m3", "name": "Zomato", "category": "food_delivery"},
    {"merchant_id": "m4", "name": "Amazon", "category": "online_shopping"},
    {"merchant_id": "m5", "name": "Vi", "category": "telecom"},
    {"merchant_id": "m6", "name": "Steam", "category": "international"},
]
CLAUSES = [
    "rbi-cc-dc-directions-2025#23",
    "rbi-cc-dc-directions-2025#23(5)",
    "rbi-cc-dc-master-direction-2022#8",
    "rbi-cc-dc-master-direction-2022#8(a)",
]


class FakeEncoder:
    """Bag-of-words vectors over a tiny vocabulary; counts how often it is used."""

    VOCAB = ("food", "delivery", "apps", "flights", "petrol", "fuel", "rent", "house")

    def __init__(self) -> None:
        self.calls = 0

    def _vec(self, text: str) -> np.ndarray[Any, Any]:
        words = text.lower().replace(",", " ").split()
        v = np.array([float(any(w.startswith(t) for w in words)) for t in self.VOCAB])
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray[Any, Any]:
        self.calls += 1
        return np.stack([self._vec(t) for t in texts])

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray[Any, Any]:
        return np.stack([self._vec(t) for t in texts])


@pytest.fixture(scope="module")
def linker() -> EntityLinker:
    dictionary = build_dictionary(cards=CARDS, merchants=MERCHANTS, clause_keys=CLAUSES)
    return EntityLinker(dictionary, encoder_factory=None)


def ids(spans: list[EntitySpan], kind: str | None = None) -> set[str]:
    return {s.id for s in spans if kind is None or s.kind == kind}


@pytest.mark.parametrize(
    ("text", "card"),
    [
        ("Millennia", "hdfc-millennia"),
        ("HDFC Millennia rewards", "hdfc-millennia"),
        ("HDFC Millenia rewards", "hdfc-millennia"),  # misspelt
        ("my millenia card", "hdfc-millennia"),
        ("Does the ACE card have lounge access", "axis-ace"),
        ("Axis Ace cashback", "axis-ace"),
        ("ACE vs Millennia", "axis-ace"),
        ("Amazon Pay card on Prime Day", "icici-amazon-pay"),
        ("SBI Cashback forex markup", "sbi-cashback"),
        ("Saphiro annual fee", "icici-sapphiro"),  # misspelt
        ("Swiggy HDFC card", "hdfc-swiggy"),
    ],
)
def test_card_aliases_and_misspellings(linker: EntityLinker, text: str, card: str) -> None:
    assert card in ids(linker.link(text), "card")


def test_fuzzy_spans_say_how_they_matched(linker: EntityLinker) -> None:
    (span,) = [s for s in linker.link("HDFC Millenia") if s.kind == "card"]
    assert span.method == "fuzzy"
    assert 0.88 <= span.score < 1.0
    assert span.text == "HDFC Millenia"
    assert span.meta["alias"] == "HDFC Millennia"
    assert span.evidence_id == "kg:Card:hdfc-millennia"


@pytest.mark.parametrize(
    "text",
    [
        "I want to replace my card",  # "ace" inside "replace"
        "ace the exam with a place in the race",  # lower-case "ace" is just a word
        "a sapphire ring",  # one letter from "Sapphiro" is still too far
        "the millennium bridge",
        "please advise via email",  # "Vi" only with its own capitalisation
        "steam ironing at home",  # a brand that is an ordinary word
    ],
)
def test_false_positives(linker: EntityLinker, text: str) -> None:
    assert not ids(linker.link(text), "card")
    assert not ids(linker.link(text), "merchant")


def test_brands_link_with_their_own_capitalisation(linker: EntityLinker) -> None:
    spans = linker.link("Vi recharge and Steam games")
    assert {"Vi", "Steam"} <= ids(spans, "merchant")
    (swiggy,) = [s for s in linker.link("orders on Swiggy") if s.kind == "merchant"]
    assert swiggy.meta["merchant_ids"] == ["m1", "m2"]  # brand = name before " - "


def test_longest_span_wins_overlaps(linker: EntityLinker) -> None:
    spans = linker.link("Is HDFC Millennia better than SBI Cashback?")
    assert ids(spans, "card") == {"hdfc-millennia", "sbi-cashback"}
    assert not ids(spans, "issuer")  # "HDFC" and "SBI" are inside the card spans
    assert "rewards_and_benefits" not in ids(spans, "topic")  # "Cashback" too
    # A merchant name inside a card alias is part of the card.
    assert ids(linker.link("Swiggy HDFC card"), "merchant") == set()


def test_category_synonyms(linker: EntityLinker) -> None:
    assert "food_delivery" in ids(linker.link("How much on food delivery last month?"))
    assert "food_delivery" in ids(linker.link("rewards on Swiggy/Zomato orders"))
    assert "airline" in ids(linker.link("best card for flights"))
    assert "fuel" in ids(linker.link("petrol spends"))


def test_same_extent_readings_are_all_kept(linker: EntityLinker) -> None:
    spans = [s for s in linker.link("late fee on my statement") if s.text == "late fee"]
    assert {(s.kind, s.id) for s in spans} == {("fee", "late_payment_fee"), ("topic", "late_fee")}
    lounge = ids([s for s in linker.link("lounge access") if s.kind == "benefit"])
    assert lounge == {"domestic_lounge_access", "international_lounge_access"}


def test_late_payment_with_hyphen(linker: EntityLinker) -> None:
    assert "late_fee" in ids(linker.link("late-payment rules"), "topic")


def test_paragraph_references_resolve_to_clause_keys(linker: EntityLinker) -> None:
    spans = linker.link("What does para 23(5) say?")
    (clause,) = [s for s in spans if s.kind == "clause"]
    assert clause.id == "rbi-cc-dc-directions-2025#23(5)"
    assert clause.meta["assumed_regulation"] is True
    assert clause.meta["exists"] is True
    assert clause.evidence_id == "kg:Clause:rbi-cc-dc-directions-2025#23(5)"

    spans = linker.link("closure in the 2022 master direction, paragraph 8 (a)")
    assert "rbi-cc-dc-master-direction-2022" in ids(spans, "regulation")
    assert "rbi-cc-dc-master-direction-2022#8(a)" in ids(spans, "clause")
    assert "closure" in ids(spans, "topic")
    assert not ids(spans, "date")  # "2022" belongs to the regulation's name

    (unknown,) = [s for s in linker.link("¶ 23(9)") if s.kind == "clause"]
    assert unknown.meta["exists"] is False
    assert unknown.meta["nearest"] == "rbi-cc-dc-directions-2025#23"


def test_dates_and_their_relation(linker: EntityLinker) -> None:
    spans = {s.id: s for s in linker.link("What changes from 1 April 2027?") if s.kind == "date"}
    assert spans["2027-04-01"].meta["relation"] == "from"
    found = ids(linker.link("on April 1, 2027 and until 2026-06-01, in Q3 2026 or March 2024"))
    assert {"2027-04-01", "2026-06-01", "2026-Q3", "2024-03"} <= found
    assert ids(linker.link("31/03/2027"), "date") == {"2027-03-31"}
    assert not ids(linker.link("31 February 2027"), "date")  # invalid: no partial date either


def test_embedding_fallback_is_lazy_and_only_used_when_nothing_matched() -> None:
    encoder = FakeEncoder()
    dictionary = build_dictionary(cards=CARDS, merchants=MERCHANTS)
    linker = EntityLinker(dictionary, encoder_factory=lambda: encoder, embedding_threshold=0.5)
    assert encoder.calls == 0  # nothing loaded at construction
    linker.link("HDFC Millennia")
    assert encoder.calls == 0  # the dictionary answered
    spans = linker.link("apps bringing food home")
    assert encoder.calls == 1
    span = next(s for s in spans if s.method == "embedding")  # the best match comes first
    assert (span.kind, span.id) == ("category", "food_delivery")
    assert (span.start, span.end) == (0, len("apps bringing food home"))
    assert linker.link("zzzz qqqq") == []  # below the threshold: nothing


def test_tokenizer_keeps_brand_punctuation() -> None:
    assert [t.norm for t in tokenize("Domino's on Booking.com, co-branded")] == [
        "dominos", "on", "bookingcom", "co", "branded",
    ]  # fmt: skip


# --- cardholder phrasings of charges and topics -----------------------------------------------


@pytest.mark.parametrize(
    ("text", "kind", "ident"),
    [
        ("What is the markup on foreign currency spends on Millennia?", "fee", "forex_markup"),
        ("forex charges on ACE", "fee", "forex_markup"),
        ("international transaction fee for Sapphiro", "fee", "forex_markup"),
        ("currency conversion markup", "fee", "forex_markup"),
        ("foreign exchange markup", "fee", "forex_markup"),
        ("cross-currency markup", "fee", "forex_markup"),
        ("mark-up charged on international transactions", "fee", "forex_markup"),
        ("markup for spending abroad", "fee", "forex_markup"),
        ("Closing a credit card: what are the rules?", "topic", "closure"),
        ("How do I close my card?", "topic", "closure"),
        ("card closure timeline", "topic", "closure"),
        ("Can I close my credit card?", "topic", "closure"),
        ("I want to cancel my credit card", "topic", "closure"),
        ("the bank closed my account", "topic", "closure"),
        ("close my HDFC Millennia card", "topic", "closure"),
        ("card account closure charges", "topic", "closure"),
        ("card account closure charges", "fee", "closure_charge"),
        ("What is the late payment charge?", "fee", "late_payment_fee"),
        ("What is the late payment charge?", "topic", "late_fee"),
        ("late fee on Millennia", "fee", "late_payment_fee"),
        ("renewal fee", "fee", "annual_fee"),
        ("membership fees of Sapphiro", "fee", "annual_fee"),
        ("annual fee", "fee", "annual_fee"),
        ("interest rate on Sapphiro", "fee", "finance_charge"),
        ("interest rate on Sapphiro", "topic", "interest"),
        ("finance charge", "fee", "finance_charge"),
        ("finance charge", "topic", "interest"),
        ("How is the minimum due calculated?", "fee", "minimum_amount_due"),
        ("How is the minimum due calculated?", "topic", "minimum_due"),
        ("minimum amount due", "fee", "minimum_amount_due"),
        ("airport lounges", "benefit", "domestic_lounge_access"),
        ("lounge visits", "benefit", "international_lounge_access"),
        ("reward points", "topic", "rewards_and_benefits"),
        ("cash back on Swiggy", "topic", "rewards_and_benefits"),
        ("credit score", "topic", "reporting_to_cic"),
        ("Will it hurt my CIBIL score?", "topic", "reporting_to_cic"),
        ("credit history", "topic", "reporting_to_cic"),
        ("what is the over limit charge", "fee", "over_limit_fee"),
        ("what is the over limit charge", "topic", "credit_limit"),
        ("cash withdrawal charges", "fee", "cash_advance_fee"),
        ("penal charges", "fee", "penal_charges"),
    ],
)
def test_cardholder_phrasings(linker: EntityLinker, text: str, kind: str, ident: str) -> None:
    assert ident in ids(linker.link(text, use_embedding=False), kind)


def test_markup_rule_leaves_the_category_its_words(linker: EntityLinker) -> None:
    spans = linker.link("What is the markup on foreign currency spends?", use_embedding=False)
    assert {(s.kind, s.id, s.text) for s in spans} == {
        ("fee", "forex_markup", "markup"),
        ("category", "international", "foreign currency spends"),
    }
    # A card named between the cues keeps its own span.
    spans = linker.link("markup on Millennia for foreign spends", use_embedding=False)
    assert ids(spans, "card") == {"hdfc-millennia"}
    assert ids(spans, "fee") == {"forex_markup"}
    # The closure rule does the same.
    spans = linker.link("close my HDFC Millennia card", use_embedding=False)
    assert ids(spans, "card") == {"hdfc-millennia"}
    assert next(s for s in spans if s.kind == "topic").meta == {"rule": "closure"}


@pytest.mark.parametrize(
    ("text", "kind", "ident"),
    [
        ("How close am I to my credit card limit?", "topic", "closure"),
        ("statement closing date for my card", "topic", "closure"),
        ("closed-loop card", "topic", "closure"),
        ("close the deal", "topic", "closure"),
        ("Should I cancel my Swiggy order with my card?", "topic", "closure"),
        ("annual fee for international lounge access", "fee", "forex_markup"),
        ("Is there a markup on EMI?", "fee", "forex_markup"),
        ("EMI conversion on international purchases", "fee", "forex_markup"),
        ("markup", "fee", "forex_markup"),
        ("foreign currency transactions", "fee", "forex_markup"),
        ("interest on my savings", "fee", "finance_charge"),
        ("points and miles", "topic", "rewards_and_benefits"),
    ],
)
def test_phrasing_false_positives(linker: EntityLinker, text: str, kind: str, ident: str) -> None:
    assert ident not in ids(linker.link(text, use_embedding=False), kind)
