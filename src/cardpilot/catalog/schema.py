"""Vocabulary and data models for card facts.

The extractor may only use the fields in ``FIELDS`` and the spend categories in ``CATEGORIES``.
Every fact carries a verbatim quote and the page it came from, so a reviewer (task H1) can check
it in seconds and the graph can cite it later.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from cardpilot.paths import CATALOG_DIR

TARGET_CARDS = CATALOG_DIR / "target_cards.yaml"

CATEGORIES: tuple[str, ...] = (
    "dining",
    "food_delivery",
    "grocery",
    "online_shopping",
    "partner_merchant",  # a co-brand partner or named merchants (listed in the rule's "merchants")
    "travel",
    "airline",
    "hotel",
    "fuel",
    "utilities",
    "telecom",
    "entertainment",
    "insurance",
    "rent",
    "wallet",
    "government",
    "education",
    "emi",
    "jewellery",
    "international",
    "all_other",  # the base rate on spends no other rule covers
)

_LOUNGE = (
    'value: {"visits": number, "period": "quarter"|"year"|"month", '
    '"spend_condition_inr": number|null}'
)

# field -> what it means and the exact JSON shape of its value
FIELDS: dict[str, str] = {
    "network": 'Card network(s). value: list of strings, e.g. ["Visa", "RuPay"].',
    "joining_fee_inr": "One-time joining fee, excluding GST. value: number (0 if free).",
    "annual_fee_inr": "Annual (renewal) fee, excluding GST. value: number (0 if free).",
    "annual_fee_waiver": (
        'Spend that waives the renewal fee. value: {"spend_inr": number, "period": string} '
        'where period is e.g. "card anniversary year" or "previous 12 months".'
    ),
    "finance_charge_monthly_pct": (
        "Interest (finance charge) per month on revolving balances. value: number, e.g. 3.75."
    ),
    "late_payment_fee_slabs": (
        'Late payment charges by total amount due. value: list of {"min_due_inr": number, '
        '"max_due_inr": number|null, "fee_inr": number} covering every slab, in order.'
    ),
    "min_amount_due": (
        'How the minimum amount due is computed. value: {"pct_of_outstanding": number|null, '
        '"floor_inr": number|null, "plus": string}.'
    ),
    "interest_free_period_days": 'Interest-free period. value: {"min": number, "max": number}.',
    "cash_advance_fee": 'Cash withdrawal fee. value: {"pct": number, "min_inr": number|null}.',
    "forex_markup_pct": "Markup on foreign-currency transactions. value: number (percent).",
    "fuel_surcharge_waiver": (
        'value: {"pct": number, "min_txn_inr": number|null, "max_txn_inr": number|null, '
        '"cap_inr": number|null, "cap_period": string|null}.'
    ),
    "reward_rule": (
        "ONE earning rule per fact; emit one fact per rule. value: "
        '{"category": <one of the categories>, "merchants": [string] (empty unless the rule '
        'names merchants), "earn_type": "points"|"cashback"|"miles", "rate": number, '
        '"per_inr": number|null, "cap": number|null, "cap_unit": string|null, '
        '"cap_period": string|null, "cap_group": string|null}. Cashback: rate is a percent and '
        "per_inr is null. Points or miles: 4 points per Rs 150 means rate 4, per_inr 150. "
        "Rules that share one cap have the same cap_group (and the same cap, cap_unit and "
        "cap_period); null when the rule's cap is its own."
    ),
    "reward_exclusion": "ONE spend category that earns no rewards. value: <one of the categories>.",
    "reward_point_value_inr": (
        "Rupee value of one point or mile at the stated redemption rate (statement credit or "
        "similar). value: number."
    ),
    "domestic_lounge_access": f"Complimentary domestic airport lounge visits. {_LOUNGE}.",
    "international_lounge_access": f"Complimentary international lounge visits. {_LOUNGE}.",
    "welcome_benefit": "value: string.",
    "milestone_benefit": "ONE milestone benefit per fact. value: string.",
    "add_on_card_fee_inr": "Fee for an add-on card. value: number.",
    "reward_redemption_fee_inr": "Fee charged per redemption request. value: number.",
}

Decision = Literal["accept", "edit", "reject", "ambiguous"]


class TargetCard(BaseModel):
    card_id: str
    name: str
    issuer: str
    segment: str


class ExtractedFact(BaseModel):
    field: str
    value: Any
    unit: str = ""
    conditions: str = ""
    quote: str
    source_id: str
    page: int


class ReviewItem(BaseModel):
    """One fact waiting for (or past) human review. ``flags`` say why it deserves a closer look."""

    item_id: str
    card_id: str
    card_name: str
    field: str
    value: Any
    unit: str = ""
    conditions: str = ""
    quote: str
    source_id: str
    page: int
    url: str
    flags: list[str] = Field(default_factory=list)


class ReviewDecision(BaseModel):
    item_id: str
    decision: Decision
    value: Any = None  # replacement value for "edit"
    unit: str | None = None
    conditions: str | None = None
    note: str = ""
    ts: float
    reviewer: str = ""  # who decided; "" for decisions made before H1 was shared (2026-11-28)


def load_target_cards(path: Path = TARGET_CARDS) -> list[TargetCard]:
    return [TargetCard.model_validate(item) for item in yaml.safe_load(path.read_text())]
