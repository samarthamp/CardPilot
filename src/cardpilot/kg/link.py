"""Deterministic entity linker: question text -> typed, scored spans of graph entities.

Three stages, cheapest first:

1. **Dictionary**: exact token-sequence matches against aliases of cards, issuers, networks,
   spend categories (with synonyms), merchant brands, regulations, topics, fee and benefit
   kinds. Matching is on whole tokens, so "ace" inside "replace" never links. Aliases of three
   characters or fewer, and brands that are ordinary English words ("District", "Steam"), match
   only with their own capitalisation.
2. **Fuzzy** (rapidfuzz ``ratio``): token windows the dictionary did not cover are compared with
   aliases of the same length, for misspellings such as "Millenia" or "Saphiro". Only aliases of
   five or more characters take part.
3. **Embedding fallback**: only when stages 1-2 find no entity at all, the whole question is
   embedded (bge-base, loaded lazily on first use) and compared with short descriptions of every
   category, topic and charge kind. Cards are left out on purpose: a specific card should be
   named, not guessed from a paraphrase.

Two rules add cardholder phrasings no fixed alias list covers: "markup"/"mark-up" within a few
words of a foreign-currency cue ("markup on foreign currency spends", "mark-up charged on
international transactions") links the ``forex_markup`` charge kind, and a closing verb before
"card"/"account" ("closing a credit card", "cancel my HDFC card", "the bank closed my account")
links the ``closure`` topic.

Patterns add paragraph references ("para 23(5)", "¶ 23 (5)", "clause 8(a)") resolved to clause
keys, and dates ("1 April 2027", "April 1, 2027", "2027-04-01", "Q3 2026", "2022") with the
relation a nearby word implies ("from", "until", "on").

Overlaps: the longest span wins, then the higher score, then the kind priority; spans with
exactly the same extent and score but different kinds are all kept ("late fee" is both the
``late_payment_fee`` charge and the ``late_fee`` regulation topic).
"""

from __future__ import annotations

import calendar
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal, Protocol

import numpy as np
from pydantic import BaseModel, Field
from rapidfuzz import fuzz, process

from cardpilot.catalog.schema import CATEGORIES
from cardpilot.kg.schema import (
    AMENDMENT_2026,
    CHARGE_KINDS,
    DIRECTIONS_2025,
    ISSUER_NAMES,
    MASTER_DIRECTION_2022,
    MD_2022_AMENDMENT_2024,
    TOPICS,
    clause_key,
    para_parent,
)

EntityKind = Literal[
    "card",
    "issuer",
    "network",
    "category",
    "merchant",
    "regulation",
    "clause",
    "topic",
    "fee",
    "benefit",
    "date",
]
Method = Literal["exact", "fuzzy", "embedding", "pattern"]

KIND_PRIORITY: dict[str, int] = {
    k: i
    for i, k in enumerate(
        (
            "card",
            "clause",
            "regulation",
            "merchant",
            "issuer",
            "network",
            "fee",
            "benefit",
            "category",
            "topic",
            "date",
        )
    )
}
_EVIDENCE_LABEL = {
    "card": "Card",
    "issuer": "Issuer",
    "network": "Network",
    "category": "Category",
    "regulation": "Regulation",
    "clause": "Clause",
    "topic": "Topic",
}

FUZZY_CUTOFF_SINGLE = 88.0  # one-token windows: at most about one edit in 8 characters
FUZZY_CUTOFF_MULTI = 85.0
FUZZY_MIN_CHARS = 5
EMBEDDING_THRESHOLD = 0.60  # bge-base: unrelated questions peak near 0.46 (checked 2026-11-22)
MAX_WINDOW = 5


class EntitySpan(BaseModel):
    kind: EntityKind
    id: str
    text: str
    start: int
    end: int
    score: float = Field(ge=0.0, le=1.0)
    method: Method
    meta: dict[str, Any] = Field(default_factory=dict)

    @property
    def evidence_id(self) -> str | None:
        """``kg:<label>:<key>`` for entities that are single graph nodes."""
        label = _EVIDENCE_LABEL.get(self.kind)
        return f"kg:{label}:{self.id}" if label else None


@dataclass(frozen=True)
class Alias:
    text: str
    kind: EntityKind
    id: str
    case_sensitive: bool = False
    fuzzy: bool = True
    meta: tuple[tuple[str, Any], ...] = ()


# --- vocabulary ---------------------------------------------------------------------------------

CARD_ALIASES: dict[str, tuple[str, ...]] = {
    "icici-amazon-pay": (
        "Amazon Pay card",
        "Amazon Pay credit card",
        "Amazon Pay ICICI",
        "Amazon Pay ICICI card",
        "ICICI Amazon Pay",
        "Amazon ICICI card",
        "Amazon ICICI",
    ),
    "icici-coral": ("Coral", "ICICI Coral", "Coral card", "Coral credit card"),
    "icici-sapphiro": ("Sapphiro", "ICICI Sapphiro", "Sapphiro card"),
    "icici-hpcl-super-saver": (
        "HPCL Super Saver",
        "ICICI HPCL",
        "ICICI HPCL Super Saver",
        "HPCL card",
        "HPCL credit card",
        "Super Saver card",
    ),
    "hdfc-millennia": ("Millennia", "HDFC Millennia", "Millennia card", "Millennia credit card"),
    "hdfc-regalia-gold": ("Regalia Gold", "HDFC Regalia Gold", "Regalia", "HDFC Regalia"),
    "hdfc-swiggy": (
        "Swiggy card",
        "Swiggy credit card",
        "Swiggy HDFC",
        "Swiggy HDFC card",
        "HDFC Swiggy",
    ),
    "hdfc-indianoil": (
        "IndianOil HDFC",
        "Indian Oil HDFC",
        "HDFC IndianOil",
        "HDFC Indian Oil",
        "IndianOil card",
        "Indian Oil card",
        "IOCL HDFC",
    ),
    "axis-ace": ("ACE", "ACE card", "Axis ACE", "ACE credit card"),
    "axis-flipkart": (
        "Flipkart Axis",
        "Flipkart Axis card",
        "Axis Flipkart",
        "Flipkart card",
        "Flipkart credit card",
    ),
    "axis-atlas": ("Atlas", "Axis Atlas", "Atlas card"),
    "axis-myzone": ("MY Zone", "MyZone", "Axis My Zone", "Axis MyZone", "My Zone card"),
    "sbi-simplyclick": (
        "SimplyCLICK",
        "Simply Click",
        "SBI SimplyClick",
        "SimplyClick SBI",
        "SBI Simply Click",
    ),
    "sbi-cashback": (
        "SBI Cashback",
        "Cashback SBI",
        "SBI Cashback card",
        "Cashback SBI card",
        "SBI Card Cashback",
    ),
    "sbi-bpcl": ("BPCL SBI", "SBI BPCL", "BPCL card", "BPCL SBI card", "BPCL credit card"),
}

ISSUER_ALIASES: dict[str, tuple[str, ...]] = {
    "hdfc": ("HDFC", "HDFC Bank"),
    "icici": ("ICICI", "ICICI Bank"),
    "axis": ("Axis", "Axis Bank"),
    "sbi-card": ("SBI", "SBI Card", "SBI Cards", "State Bank"),
}

NETWORK_ALIASES: dict[str, tuple[str, ...]] = {
    "Visa": ("Visa",),
    "Mastercard": ("Mastercard", "Master Card"),
    "RuPay": ("RuPay",),
    "American Express": ("American Express", "Amex"),
    "Diners Club": ("Diners Club", "Diners"),
}

CATEGORY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "dining": ("dining", "restaurants", "restaurant", "eating out", "dining out", "dine out"),
    "food_delivery": (
        "food delivery",
        "food deliveries",
        "food orders",
        "food ordering",
        "ordering food",
        "swiggy orders",
        "zomato orders",
        "takeaway",
        "food delivery apps",
    ),
    "grocery": ("grocery", "groceries", "supermarket", "supermarkets", "quick commerce"),
    "online_shopping": (
        "online shopping",
        "e-commerce",
        "ecommerce",
        "online spends",
        "online spend",
        "shopping online",
        "online purchases",
    ),
    "partner_merchant": ("partner merchants", "partner merchant", "partner brands"),
    "travel": ("travel", "cabs", "cab rides", "trains", "train tickets", "bus tickets", "taxi"),
    "airline": (
        "flights",
        "flight",
        "airline",
        "airlines",
        "air tickets",
        "airfare",
        "flight tickets",
    ),
    "hotel": ("hotels", "hotel", "hotel stays", "hotel bookings"),
    "fuel": ("fuel", "petrol", "diesel", "fuel spends"),
    "utilities": (
        "utilities",
        "utility bills",
        "utility bill",
        "electricity bill",
        "electricity",
        "water bill",
        "gas bill",
        "bill payments",
    ),
    "telecom": (
        "telecom",
        "mobile recharge",
        "recharges",
        "phone bill",
        "broadband",
        "DTH",
        "postpaid",
    ),
    "entertainment": ("entertainment", "movies", "movie tickets", "cinema", "OTT", "streaming"),
    "insurance": ("insurance", "insurance premium", "insurance premiums"),
    "rent": ("rent", "house rent", "rent payment", "rent payments"),
    "wallet": ("wallet", "wallet loads", "wallet load", "wallet top-up", "wallet reload"),
    "government": ("government", "government payments", "taxes", "tax payments"),
    "education": ("education", "school fees", "tuition", "college fees", "tuition fees"),
    "emi": ("EMI", "EMIs", "EMI transactions", "EMI conversion"),
    "jewellery": ("jewellery", "jewelry", "gold jewellery"),
    "international": (
        "international",
        "international spends",
        "international transactions",
        "overseas",
        "abroad",
        "foreign currency spends",
        "foreign spends",
        "foreign currency transactions",
        "foreign transactions",
        "international spending",
    ),
    "all_other": ("all other", "all other spends", "other spends", "everything else", "base rate"),
}

TOPIC_SYNONYMS: dict[str, tuple[str, ...]] = {
    "late_fee": (
        "late fee",
        "late fees",
        "late payment",
        "late payment charges",
        "late payment charge",
        "late payment fee",
        "late charges",
        "past due",
    ),
    "interest": (
        "interest",
        "interest rate",
        "APR",
        "interest free period",
        "interest-free period",
        "interest charge",
        "interest charges",
        "finance charge",
        "finance charges",
    ),
    "minimum_due": (
        "minimum due",
        "minimum amount due",
        "MAD",
        "minimum payment",
        "minimum payment due",
        "min due",
    ),
    "closure": (
        "closure",
        "close my card",
        "closing my card",
        "card closure",
        "cancel my card",
        "account closure",
        "card cancellation",
        # Same words as the closure_charge kind (no Fee node has it): keep the topic too.
        "closure charge",
        "closure charges",
        "closure fee",
        "closing charges",
        "cancellation fee",
        "cancellation charges",
    ),
    "billing_statement": ("billing", "statement", "statements", "billing cycle", "bill"),
    "credit_limit": (
        "credit limit",
        "limit increase",
        "over-limit",
        "overlimit",
        # Same words as the over_limit_fee kind (no Fee node has it): keep the topic too.
        "over-limit fee",
        "overlimit fee",
        "over limit fee",
        "over-limit charges",
        "over limit charge",
        "over limit charges",
    ),
    "reporting_to_cic": (
        "CIBIL",
        "credit bureau",
        "credit bureaus",
        "credit score",
        "credit scores",
        "credit report",
        "credit history",
        "credit information company",
        "credit information companies",
        "CIC",
        "CICs",
        "Experian",
        "Equifax",
        "CRIF",
    ),
    "unsolicited_cards": ("unsolicited", "without consent", "without my consent"),
    "grievance_redressal": ("grievance", "complaint", "complaints", "ombudsman", "compensation"),
    "co_branding": ("co-branded", "cobranded", "co-brand", "co-branding"),
    "debt_collection": (
        "recovery agent",
        "recovery agents",
        "debt collection",
        "collection agents",
    ),
    "kyc_aml": ("KYC", "know your customer", "AML"),
    "card_activation": ("activation", "activate", "activated"),
    "fees_and_charges": (
        "charges",
        "fees",
        "hidden charges",
        "penal charges",
        "penal charge",
        "penalty charges",
    ),
    "rewards_and_benefits": (
        "reward points",
        "reward point",
        "rewards",
        "cashback",
        "cash back",
        "reward",
    ),
    "fraud_and_security": ("fraud", "lost card", "stolen card", "unauthorised transaction"),
    "insurance_cover": ("insurance cover",),
    "data_confidentiality": ("data sharing", "privacy", "confidentiality"),
    "mitc_disclosure": ("MITC", "most important terms and conditions", "most important terms"),
    "application_kfs": ("key fact statement", "KFS", "card application"),
    "card_types": ("add-on card", "add-on cards", "business card", "corporate card", "charge card"),
    "form_factor": ("wearable", "wearables", "form factor"),
    "debit_cards": ("debit card", "debit cards"),
    "outsourcing": ("outsourcing",),
    "mis_selling_and_conduct": ("mis-selling", "misselling"),
    "payments_and_refunds": ("refund", "refunds", "payment modes"),
    "eligibility_to_issue": ("eligible to issue",),
    "governance_policy": ("board approved policy", "board-approved policy"),
    "underwriting": ("underwriting", "credit assessment"),
    "applicability": ("applicability",),
    "repeal_and_exemptions": ("repeal", "repealed", "exemptions"),
}

FEE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "annual_fee": (
        "annual fee",
        "annual fees",
        "renewal fee",
        "renewal fees",
        "membership fee",
        "membership fees",
        "annual membership fee",
        "annual charges",
        "yearly fee",
    ),
    "joining_fee": ("joining fee", "joining fees", "joining charges"),
    "add_on_card_fee": ("add-on card fee", "add-on fee", "supplementary card fee"),
    "finance_charge": (
        "finance charge",
        "finance charges",
        "interest rate",
        "interest charge",
        "interest charges",
        "interest charged",
        "APR",
        "annual percentage rate",
    ),
    "late_payment_fee": (
        "late fee",
        "late fees",
        "late payment fee",
        "late payment charge",
        "late payment charges",
        "late charges",
        "late payment penalty",
    ),
    "cash_advance_fee": (
        "cash advance fee",
        "cash advance",
        "cash withdrawal fee",
        "cash withdrawal",
        "cash withdrawal charges",
        "cash advance charges",
        "ATM withdrawal fee",
    ),
    "forex_markup": (
        "forex markup",
        "forex mark-up",
        "foreign currency markup",
        "foreign exchange markup",
        "cross currency markup",
        "currency conversion markup",
        "currency conversion fee",
        "currency conversion charges",
        "conversion markup",
        "forex fee",
        "forex charges",
        "forex charge",
        "foreign transaction fee",
        "foreign transaction fees",
        "foreign transaction charges",
        "international transaction fee",
        "international transaction fees",
        "international transaction charges",
        "cross border transaction fee",
        "forex",
    ),
    "reward_redemption_fee": (
        "redemption fee",
        "reward redemption fee",
        "redemption fees",
        "redemption charges",
    ),
    "over_limit_fee": (
        "over-limit fee",
        "overlimit fee",
        "over limit fee",
        "over-limit charges",
        "over limit charge",
        "over limit charges",
    ),
    "gst_on_fees": ("GST", "GST on fees", "GST on interest", "goods and services tax"),
    "closure_charge": (
        "closure charge",
        "closure charges",
        "closure fee",
        "closing charges",
        "cancellation fee",
        "cancellation charges",
    ),
    "penal_charges": ("penal charges", "penal charge", "penalty charges"),
    "minimum_amount_due": (
        "minimum amount due",
        "minimum due",
        "minimum payment",
        "minimum payment due",
        "MAD",
    ),
    "interest_free_period": (
        "interest free period",
        "interest-free period",
        "grace period",
        "interest free days",
        "interest-free days",
    ),
}

BENEFIT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "domestic_lounge_access": ("domestic lounge", "domestic lounge access", "domestic lounges"),
    "international_lounge_access": (
        "international lounge",
        "international lounge access",
        "international lounges",
    ),
    "fuel_surcharge_waiver": ("fuel surcharge waiver", "fuel surcharge"),
    "welcome_benefit": ("welcome benefit", "welcome bonus", "welcome gift", "welcome vouchers"),
    "milestone_benefit": ("milestone benefit", "milestone benefits", "milestone bonus"),
}
# Generic lounge mentions link to both lounge kinds (two spans of the same extent).
GENERIC_LOUNGE = (
    "lounge",
    "lounge access",
    "airport lounge",
    "airport lounge access",
    "lounges",
    "airport lounges",
    "lounge visits",
)

REGULATION_ALIASES: dict[str, tuple[str, ...]] = {
    DIRECTIONS_2025: (
        "2025 directions",
        "the 2025 directions",
        "credit card directions 2025",
        "2025 credit card directions",
        "rbi directions 2025",
        "2025 rbi directions",
        "credit cards and debit cards directions 2025",
        "new directions",
        "issuance and conduct directions 2025",
        "current rbi directions",
    ),
    MASTER_DIRECTION_2022: (
        "2022 master direction",
        "master direction 2022",
        "the 2022 master direction",
        "2022 md",
        "md 2022",
        "old master direction",
        "2022 directions",
        "credit card master direction",
        "master direction on credit cards",
    ),
    AMENDMENT_2026: (
        "2026 amendment",
        "amendment directions 2026",
        "2026 amendment directions",
        "april 2027 amendment",
    ),
    MD_2022_AMENDMENT_2024: ("2024 amendment", "march 2024 amendment", "7 march 2024 amendment"),
    "rbi-digital-lending-directions": (
        "digital lending directions",
        "digital lending guidelines",
        "digital lending",
    ),
    "rbi-ppi-master-direction": (
        "ppi master direction",
        "ppi directions",
        "prepaid payment instruments",
    ),
    "rbi-kyc-master-direction": (
        "kyc master direction",
        "kyc direction",
        "know your customer direction",
    ),
}

# Single-word brands that are ordinary English words: link only with their own capitalisation.
_COMMON_WORDS = frozenset(
    {
        "district",
        "lifestyle",
        "boots",
        "steam",
        "truffles",
        "more",
        "central",
        "prime",
        "star",
        "royal",
        "grand",
        "modern",
        "urban",
        "transport",
        "yatra",
        "home",
        "play",
        "smart",
        "digital",
        "fresh",
        "basket",
        "gold",
    }
)

# Aliases one edit away from everyday words ("cash back" ~ "as back"): exact matches only.
_NO_FUZZY = frozenset({"cash back", "min due", "late charges", "interest charged"})

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "on",
        "in",
        "at",
        "to",
        "for",
        "my",
        "me",
        "i",
        "is",
        "are",
        "was",
        "and",
        "or",
        "with",
        "by",
        "from",
        "what",
        "which",
        "how",
        "do",
        "does",
        "card",
        "cards",
        "credit",
        "bank",
        "can",
        "will",
        "be",
        "it",
        "this",
        "that",
        "much",
        "many",
    }
)

DESCRIPTIONS_CATEGORY: dict[str, str] = {
    "dining": "eating at restaurants and cafes",
    "food_delivery": "ordering food for delivery from apps like Swiggy and Zomato",
    "grocery": "groceries, supermarkets and quick-commerce delivery",
    "online_shopping": "shopping on e-commerce websites and apps",
    "partner_merchant": "spends at the card's co-brand partner merchants",
    "travel": "travel bookings, cabs, trains and buses",
    "airline": "flight tickets and airlines",
    "hotel": "hotel stays and bookings",
    "fuel": "petrol and diesel at fuel stations",
    "utilities": "electricity, water and gas bill payments",
    "telecom": "mobile recharges, phone and broadband bills",
    "entertainment": "movies, streaming subscriptions and events",
    "insurance": "insurance premium payments",
    "rent": "paying house rent with a card",
    "wallet": "loading money into digital wallets",
    "government": "government and tax payments",
    "education": "school, college and course fees",
    "emi": "EMI and instalment transactions",
    "jewellery": "buying gold and jewellery",
    "international": "spending in foreign currency or abroad",
    "all_other": "all other everyday spends",
}


# --- tokens -------------------------------------------------------------------------------------

# Apostrophes, dots and ampersands stay inside a token (Domino's, Booking.com, AT&T); hyphens
# split ("late-payment" is "late payment"), in aliases and questions alike.
_TOKEN = re.compile(r"[A-Za-z0-9]+(?:['’.&][A-Za-z0-9]+)*")


@dataclass(frozen=True)
class Token:
    norm: str
    raw: str
    start: int
    end: int


def normalize_token(raw: str) -> str:
    return re.sub(r"[^a-z0-9]", "", raw.lower())


def tokenize(text: str) -> list[Token]:
    tokens = []
    for match in _TOKEN.finditer(text):
        raw = match.group(0)
        tokens.append(Token(normalize_token(raw), raw, match.start(), match.end()))
    return [t for t in tokens if t.norm]


# --- dictionary ---------------------------------------------------------------------------------


@dataclass
class EntityDictionary:
    aliases: list[Alias] = field(default_factory=list)
    clause_keys: frozenset[str] = frozenset()
    descriptions: list[tuple[EntityKind, str, str]] = field(default_factory=list)

    def add(self, alias: Alias) -> None:
        self.aliases.append(alias)


def _brand_alias(brand: str, ids: Sequence[str], categories: Sequence[str]) -> Alias:
    tokens = tokenize(brand)
    plain = len(tokens) == 1 and tokens[0].norm in _COMMON_WORDS
    short = len(normalize_token(brand)) <= 3
    meta = (("merchant_ids", tuple(ids)), ("categories", tuple(sorted(set(categories)))))
    return Alias(
        brand, "merchant", brand, case_sensitive=plain or short, fuzzy=not plain, meta=meta
    )


def _card_name_variants(name: str) -> list[str]:
    variants = {name}
    for drop in (" Credit Card", " Card"):
        if name.endswith(drop):
            variants.add(name[: -len(drop)])
    for value in list(variants):
        variants.add(value.replace(" Bank", ""))
    return sorted(v for v in variants if v.strip())


def build_dictionary(
    *,
    cards: Iterable[Mapping[str, Any]] = (),
    merchants: Iterable[Mapping[str, Any]] = (),
    regulation_titles: Mapping[str, str] | None = None,
    clause_keys: Iterable[str] = (),
) -> EntityDictionary:
    """The alias dictionary. ``cards`` need ``card_id`` and ``name``; merchants ``merchant_id``,
    ``name`` and ``category`` (the brand is the name before " - ")."""
    d = EntityDictionary(clause_keys=frozenset(clause_keys))

    def add_all(kind: EntityKind, ident: str, names: Iterable[str], *, fuzzy: bool = True) -> None:
        for name in names:
            short = len(normalize_token(name)) <= 3 and name.isupper()
            fuzzy_ok = fuzzy and not short and name not in _NO_FUZZY
            d.add(Alias(name, kind, ident, case_sensitive=short, fuzzy=fuzzy_ok))

    for card in cards:
        card_id, name = str(card["card_id"]), str(card.get("name", card["card_id"]))
        add_all("card", card_id, [*_card_name_variants(name), *CARD_ALIASES.get(card_id, ())])
    for issuer, names in ISSUER_ALIASES.items():
        add_all("issuer", issuer, [*names, ISSUER_NAMES.get(issuer, issuer)])
    for network, names in NETWORK_ALIASES.items():
        add_all("network", network, names)
    for category in CATEGORIES:
        add_all(
            "category", category, [category.replace("_", " "), *CATEGORY_SYNONYMS.get(category, ())]
        )
        d.descriptions.append(("category", category, DESCRIPTIONS_CATEGORY.get(category, category)))
    for topic, description in TOPICS.items():
        add_all("topic", topic, [topic.replace("_", " "), *TOPIC_SYNONYMS.get(topic, ())])
        d.descriptions.append(("topic", topic, description))
    for kind, description in CHARGE_KINDS.items():
        add_all("fee", kind, FEE_SYNONYMS.get(kind, ()))
        d.descriptions.append(("fee", kind, description))
    for kind, names in BENEFIT_SYNONYMS.items():
        add_all("benefit", kind, names)
    for name in GENERIC_LOUNGE:
        add_all("benefit", "domestic_lounge_access", [name])
        add_all("benefit", "international_lounge_access", [name])
    for reg, names in REGULATION_ALIASES.items():
        add_all("regulation", reg, names)
    for reg, title in (regulation_titles or {}).items():
        add_all("regulation", reg, [title], fuzzy=False)
    by_brand: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for merchant in merchants:
        by_brand[str(merchant["name"]).split(" - ")[0].strip()].append(merchant)
    for brand, rows in sorted(by_brand.items()):
        ids = [str(r["merchant_id"]) for r in rows]
        d.add(_brand_alias(brand, ids, [str(r.get("category", "")) for r in rows]))
    return d


# --- patterns -----------------------------------------------------------------------------------

_MONTH_NAMES = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
_MONTH_NAMES |= {m.lower(): i for i, m in enumerate(calendar.month_abbr) if m}
_MONTH_NAMES["sept"] = 9
_MONTH = (
    r"(?P<month>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
    r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_DAY = r"(?P<day>\d{1,2})(?:st|nd|rd|th)?"
_YEAR = r"(?P<year>\d{4})"
_DATE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(rf"\b{_DAY}\s+(?:of\s+)?{_MONTH}\.?,?\s+{_YEAR}\b", re.I), "dmy"),
    (re.compile(rf"\b{_MONTH}\.?\s+{_DAY},?\s+{_YEAR}\b", re.I), "dmy"),
    (re.compile(r"\b(?P<year>\d{4})-(?P<m>\d{2})-(?P<day>\d{2})\b"), "iso"),
    (re.compile(r"\b(?P<day>\d{1,2})[/.-](?P<m>\d{1,2})[/.-](?P<year>\d{4})\b"), "iso"),
    (re.compile(rf"\b{_MONTH}\.?,?\s+{_YEAR}\b", re.I), "month"),
    (re.compile(r"\bQ(?P<q>[1-4])\s*(?P<year>(?:19|20)\d{2})\b", re.I), "quarter"),
    (re.compile(r"(?<![\d(])\b(?P<year>(?:19|20)\d{2})\b(?![)\d])"), "year"),
)
_FROM_WORDS = r"from|since|effective|w\.?e\.?f\.?|with effect from|starting|after|beginning"
_RELATION = (
    ("from", re.compile(rf"(?:{_FROM_WORDS})\s*(?:on\s*)?$", re.I)),
    ("until", re.compile(r"(?:until|till|before|up to|upto|by)\s*$", re.I)),
    ("on", re.compile(r"(?:on|as of|as on|dated)\s*$", re.I)),
)
_PARA_REF = re.compile(
    r"(?:\b(?:para(?:graph)?s?|clause|section|sub-para(?:graph)?)\.?\s*|¶\s*)"
    r"(?P<para>\d{1,3}(?:\s*\(\s*[0-9a-z]{1,5}\s*\))*)",
    re.IGNORECASE,
)
_BARE_PARA = re.compile(r"(?<![\w(])(?P<para>\d{1,3}(?:\([0-9a-z]{1,5}\))+)")


# Rule: "markup" near a foreign-currency cue -> forex_markup (either order, a few words apart).
_MARKUP = frozenset({"markup", "markups"})
_FOREIGN = frozenset(
    {"forex", "foreign", "international", "overseas", "abroad", "currency", "currencies", "fx"}
)
FX_WINDOW = 4  # tokens between the two cues, at most
# Rule: closing verb, then (fillers or a named card/issuer), then "card"/"account" -> closure.
_CLOSE_VERBS = frozenset(
    {
        "close",
        "closes",
        "closing",
        "closed",
        "cancel",
        "cancels",
        "cancelling",
        "canceling",
        "cancelled",
        "canceled",
        "terminate",
        "terminating",
        "terminated",
        "surrender",
        "surrendering",
        "discontinue",
        "discontinuing",
    }
)
_CLOSE_OBJECTS = frozenset({"card", "cards", "account", "accounts"})
_CLOSE_FILLERS = frozenset(
    {
        "a",
        "an",
        "the",
        "my",
        "our",
        "your",
        "his",
        "her",
        "their",
        "this",
        "that",
        "credit",
        "debit",
        "add",
        "on",
        "old",
        "unused",
        "existing",
        "supplementary",
    }
)
CLOSE_WINDOW = 4
_ENTITY_KINDS_IN_RULES = frozenset({"card", "issuer", "network", "merchant", "benefit"})


def _rule_spans(
    text: str, tokens: Sequence[Token], found: Sequence[EntitySpan]
) -> list[EntitySpan]:
    """forex_markup and closure spans from the two cue rules (see the module docstring)."""
    named = [(s.start, s.end) for s in found if s.kind in _ENTITY_KINDS_IN_RULES]

    def inside_named(token: Token) -> bool:
        return any(s <= token.start and token.end <= e for s, e in named)

    def inside_found(token: Token) -> bool:
        return any(s.start <= token.start and token.end <= s.end for s in found)

    def span(first: int, last: int, kind: EntityKind, ident: str, rule: str) -> EntitySpan:
        # A named entity between the cues keeps its own span: the rule then covers the first cue.
        if any(inside_named(t) for t in tokens[first : last + 1]):
            last = first
        start, end = tokens[first].start, tokens[last].end
        return EntitySpan(
            kind=kind,
            id=ident,
            text=text[start:end],
            start=start,
            end=end,
            score=1.0,
            method="pattern",
            meta={"rule": rule},
        )

    norms = [t.norm for t in tokens]
    markups = [i for i, n in enumerate(norms) if n in _MARKUP]
    markups += [i for i in range(len(norms) - 1) if norms[i] == "mark" and norms[i + 1] == "up"]
    spans = []
    for i in markups:
        cue_end = i + 1 if norms[i] == "mark" else i
        near = [
            j
            for j, n in enumerate(norms)
            if n in _FOREIGN and (0 < i - j <= FX_WINDOW + 1 or 0 < j - cue_end <= FX_WINDOW + 1)
        ]
        if not near:
            continue
        if any(inside_found(tokens[j]) for j in near):
            # "markup on foreign currency spends": the category keeps its words, the rule the cue.
            first, last = i, cue_end
        else:
            first, last = min(i, *near), max(cue_end, *near)
        spans.append(span(first, last, "fee", "forex_markup", "forex_markup"))
    for i, norm in enumerate(norms):
        if norm not in _CLOSE_VERBS:
            continue
        for j in range(i + 1, min(len(tokens), i + CLOSE_WINDOW + 2)):
            if norms[j] in _CLOSE_OBJECTS and (j + 1 >= len(norms) or norms[j + 1] != "limit"):
                spans.append(span(i, j, "topic", "closure", "closure"))
                break
            if norms[j] not in _CLOSE_FILLERS and not inside_named(tokens[j]):
                break
    return spans


def _month(name: str) -> int:
    name = name.lower()
    return _MONTH_NAMES.get(name) or _MONTH_NAMES[name[:3]]


def _date_spans(text: str) -> list[EntitySpan]:
    spans = []
    invalid: list[tuple[int, int]] = []  # "31 February 2027" must not become "February 2027"
    for pattern, shape in _DATE_PATTERNS:
        for match in pattern.finditer(text):
            if any(s <= match.start() and match.end() <= e for s, e in invalid):
                continue
            groups = match.groupdict()
            try:
                year = int(groups["year"])
                if shape == "dmy":
                    ident = date(year, _month(groups["month"]), int(groups["day"])).isoformat()
                elif shape == "iso":
                    month = int(groups["m"])
                    ident = date(year, month, int(groups["day"])).isoformat()
                elif shape == "month":
                    ident = f"{year:04d}-{_month(groups['month']):02d}"
                elif shape == "quarter":
                    ident = f"{year:04d}-Q{groups['q']}"
                else:
                    ident = f"{year:04d}"
            except (ValueError, KeyError):
                invalid.append((match.start(), match.end()))
                continue
            before = text[max(0, match.start() - 30) : match.start()]
            relation = next((name for name, rx in _RELATION if rx.search(before)), None)
            meta: dict[str, Any] = {"granularity": shape if shape != "iso" else "dmy"}
            if relation:
                meta["relation"] = relation
            spans.append(
                EntitySpan(
                    kind="date",
                    id=ident,
                    text=match.group(0),
                    start=match.start(),
                    end=match.end(),
                    score=1.0,
                    method="pattern",
                    meta=meta,
                )
            )
    return spans


def _clause_spans(text: str, regulations: Sequence[str], known: frozenset[str]) -> list[EntitySpan]:
    regulation = regulations[0] if len(set(regulations)) == 1 else DIRECTIONS_2025
    assumed = len(set(regulations)) != 1
    spans = []
    seen: set[tuple[int, int]] = set()
    for pattern in (_PARA_REF, _BARE_PARA):
        for match in pattern.finditer(text):
            para = re.sub(r"\s+", "", match.group("para")).lower()
            extent = (match.start(), match.end())
            if any(s <= extent[0] < e or s < extent[1] <= e for s, e in seen):
                continue
            seen.add(extent)
            try:
                key = clause_key(regulation, para)
            except ValueError:
                continue
            meta: dict[str, Any] = {"para": para, "regulation": regulation}
            if assumed:
                meta["assumed_regulation"] = True
            if known:
                meta["exists"] = key in known
                if key not in known:
                    parent = para_parent(para)
                    while parent and clause_key(regulation, parent) not in known:
                        parent = para_parent(parent)
                    if parent:
                        meta["nearest"] = clause_key(regulation, parent)
            spans.append(
                EntitySpan(
                    kind="clause",
                    id=key,
                    text=match.group(0),
                    start=match.start(),
                    end=match.end(),
                    score=1.0 if not known or key in known else 0.8,
                    method="pattern",
                    meta=meta,
                )
            )
    return spans


# --- linker -------------------------------------------------------------------------------------


class QueryEncoder(Protocol):
    def encode_queries(self, texts: Sequence[str]) -> Any: ...

    def encode_documents(self, texts: Sequence[str]) -> Any: ...


def _default_encoder() -> QueryEncoder:
    from cardpilot.retrieval.embed import get_embedder

    return get_embedder("bge-base")


class EntityLinker:
    def __init__(
        self,
        dictionary: EntityDictionary,
        *,
        encoder_factory: Callable[[], QueryEncoder] | None = _default_encoder,
        embedding_threshold: float = EMBEDDING_THRESHOLD,
    ) -> None:
        self.dictionary = dictionary
        self._encoder_factory = encoder_factory
        self._encoder: QueryEncoder | None = None
        self._desc_matrix: np.ndarray[Any, Any] | None = None
        self.embedding_threshold = embedding_threshold
        self._index: dict[str, list[tuple[tuple[str, ...], Alias]]] = defaultdict(list)
        self._fuzzy: dict[int, list[tuple[str, Alias]]] = defaultdict(list)
        for alias in dictionary.aliases:
            tokens = tuple(t.norm for t in tokenize(alias.text))
            if not tokens:
                continue
            self._index[tokens[0]].append((tokens, alias))
            joined = " ".join(tokens)
            if alias.fuzzy and not alias.case_sensitive and len(joined) >= FUZZY_MIN_CHARS:
                self._fuzzy[len(tokens)].append((joined, alias))

    @classmethod
    def from_project(cls, **kwargs: Any) -> EntityLinker:
        """A linker over this project's cards, merchants, regulations and clause keys."""
        from cardpilot.catalog.schema import load_target_cards
        from cardpilot.ingest.manifest import load_manifest
        from cardpilot.kg.product import load_merchants
        from cardpilot.kg.regulation import build_regulation_graph, load_structural_chunks

        sources = load_manifest()
        graph = build_regulation_graph(sources, load_structural_chunks())
        dictionary = build_dictionary(
            cards=[c.model_dump() for c in load_target_cards()],
            merchants=load_merchants(),
            regulation_titles={s.id: s.title for s in sources if s.kind == "regulation"},
            clause_keys=graph.clauses.keys(),
        )
        return cls(dictionary, **kwargs)

    # stage 1
    def _exact(self, text: str, tokens: Sequence[Token]) -> list[EntitySpan]:
        spans = []
        for i, token in enumerate(tokens):
            for alias_tokens, alias in self._index.get(token.norm, []):
                n = len(alias_tokens)
                window = tokens[i : i + n]
                if len(window) != n or tuple(t.norm for t in window) != alias_tokens:
                    continue
                if alias.case_sensitive:
                    surface = [t.raw for t in window]
                    if surface != [t.raw for t in tokenize(alias.text)]:
                        continue
                spans.append(self._span(text, window, alias, 1.0, "exact"))
        return spans

    # stage 2
    def _fuzzy_spans(
        self, text: str, tokens: Sequence[Token], covered: Sequence[tuple[int, int]]
    ) -> list[EntitySpan]:
        spans = []
        for n in range(1, MAX_WINDOW + 1):
            choices = self._fuzzy.get(n)
            if not choices:
                continue
            strings = [c[0] for c in choices]
            cutoff = FUZZY_CUTOFF_SINGLE if n == 1 else FUZZY_CUTOFF_MULTI
            for i in range(len(tokens) - n + 1):
                window = tokens[i : i + n]
                start, end = window[0].start, window[-1].end
                if any(s <= start and end <= e for s, e in covered):
                    continue
                norms = [t.norm for t in window]
                if norms[0] in _STOPWORDS or norms[-1] in _STOPWORDS:
                    continue
                query = " ".join(norms)
                if len(query) < FUZZY_MIN_CHARS or any(t.norm.isdigit() for t in window):
                    continue
                for _, score, index in process.extract(
                    query, strings, scorer=fuzz.ratio, score_cutoff=cutoff, limit=3
                ):
                    alias = choices[index][1]
                    spans.append(self._span(text, window, alias, score / 100.0, "fuzzy"))
        return spans

    # stage 3
    def _embedding_spans(self, text: str) -> list[EntitySpan]:
        if self._encoder_factory is None or not self.dictionary.descriptions:
            return []
        if self._encoder is None:
            self._encoder = self._encoder_factory()
        if self._desc_matrix is None:
            docs = [d[2] for d in self.dictionary.descriptions]
            self._desc_matrix = np.asarray(self._encoder.encode_documents(docs), dtype=np.float32)
        query = np.asarray(self._encoder.encode_queries([text]), dtype=np.float32)[0]
        scores = self._desc_matrix @ query
        spans = []
        for index in np.argsort(-scores)[:3]:
            score = float(scores[index])
            if score < self.embedding_threshold:
                break
            kind, ident, description = self.dictionary.descriptions[int(index)]
            spans.append(
                EntitySpan(
                    kind=kind,
                    id=ident,
                    text=text,
                    start=0,
                    end=len(text),
                    score=min(1.0, max(0.0, score)),
                    method="embedding",
                    meta={"description": description},
                )
            )
        return spans

    @staticmethod
    def _span(
        text: str, window: Sequence[Token], alias: Alias, score: float, method: Method
    ) -> EntitySpan:
        start, end = window[0].start, window[-1].end
        return EntitySpan(
            kind=alias.kind,
            id=alias.id,
            text=text[start:end],
            start=start,
            end=end,
            score=score,
            method=method,
            meta={k: list(v) if isinstance(v, tuple) else v for k, v in alias.meta}
            | ({"alias": alias.text} if method == "fuzzy" else {}),
        )

    def link(self, text: str, *, use_embedding: bool = True) -> list[EntitySpan]:
        """Typed, scored, non-overlapping spans (same-extent spans of other kinds are kept)."""
        tokens = tokenize(text)
        exact = self._exact(text, tokens)
        fuzzy = self._fuzzy_spans(text, tokens, [(s.start, s.end) for s in exact])
        found = resolve_overlaps([*exact, *fuzzy])
        regulations = [s.id for s in found if s.kind == "regulation"]
        patterns = [
            *_rule_spans(text, tokens, found),
            *_date_spans(text),
            *_clause_spans(text, regulations, self.dictionary.clause_keys),
        ]
        spans = resolve_overlaps([*found, *patterns])
        if use_embedding and not any(s.kind not in ("date", "clause") for s in spans):
            spans += self._embedding_spans(text)
        return sorted(spans, key=lambda s: (s.start, s.end, KIND_PRIORITY[s.kind]))


def resolve_overlaps(spans: Iterable[EntitySpan]) -> list[EntitySpan]:
    ranked = sorted(
        spans,
        key=lambda s: (
            -(s.end - s.start),
            -s.score,
            0 if s.method in ("exact", "pattern") else 1,
            KIND_PRIORITY[s.kind],
        ),
    )
    chosen: list[EntitySpan] = []
    for span in ranked:
        if any(c.kind == span.kind and c.id == span.id and c.start == span.start for c in chosen):
            continue
        clash = [c for c in chosen if span.start < c.end and c.start < span.end]
        # Equally good readings of exactly the same words are all kept ("late fee": a charge
        # kind and a regulation topic; "lounge": domestic and international lounge access).
        if all(
            (c.start, c.end, c.score, c.method) == (span.start, span.end, span.score, span.method)
            for c in clash
        ):
            chosen.append(span)
    return chosen
