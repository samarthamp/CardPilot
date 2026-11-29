"""T2 relational builder: templated questions across cards, gold computed from the verified catalog.

The gold is computed here, from ``data/catalog/cards.yaml`` (plus the warehouse ``merchants``
table for merchant-brand membership), by code written for the builder; it does not run the
graph templates the A2 arm uses (decision 9). :func:`graph_consistency` then runs the matching
graph template for each item, where one exists, and reports every disagreement.

Conventions:

* Closed world over the 15 catalog cards: a card whose documents do not state a fact is unknown
  for it and is not in the answer set ("unknown, not zero").
* Card fees in the catalog exclude GST; fee thresholds say "before GST".
* Lounge benefits count only with at least one visit.
* Reward rules: a rule naming merchants applies only at those merchants (brand = merchant name
  before " - "; an entry with a generic word such as "partner merchants" names no merchant),
  even where the card excludes the category; otherwise the category's own rule, else the card's
  ``all_other`` base rate unless it excludes the category. Points and miles are valued in
  rupees only with the card's ``reward_point_value_inr``; cards without one are left out of
  rupee comparisons, and those questions say so.

Gold values: sets of card ids (scored as sets after aliasing card names to ids), one card id
(categorical), or a set of category names.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Final

from cardpilot.evaluation.golden.draft import Candidate, DraftResult
from cardpilot.evaluation.golden.llm import CallStats
from cardpilot.evaluation.golden.templated import (
    ISSUER_LABELS,
    CardInfo,
    Fact,
    Family,
    Kit,
    Template,
    finish,
    inr,
    merchant_brand,
    reference_questions,
    reject_reference_duplicates,
    run_llm_steps,
)
from cardpilot.llm.client import LLMClient

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------------------------
# Families (v1 uses the first two variants of each; the third is reserved for router-train)
# ---------------------------------------------------------------------------------------------


def _fam(fid: str, desc: str, texts: Sequence[tuple[str, str]], v1: int = 2) -> Family:
    templates = tuple(
        Template(f"{fid}.{chr(97 + n)}", text, intent) for n, (text, intent) in enumerate(texts)
    )
    return Family(fid, "T2", desc, templates, tuple(t.id for t in templates[:v1]))


FAMILIES: Final[tuple[Family, ...]] = (
    _fam(
        "t2-fee-cap",
        "cards whose fee of one kind is at most a threshold",
        (
            ("Which cards have {fee} of {limit} or less{gst}?", "fee threshold, all cards"),
            (
                "I don't want to pay more than {limit} as {fee}{gst}. Which cards fit?",
                "fee threshold phrased as a budget",
            ),
            ("List every card whose {fee} is no higher than {limit}{gst}.", "fee threshold"),
        ),
    ),
    _fam(
        "t2-fee-and-benefit",
        "cards meeting a fee threshold that also offer a benefit",
        (
            (
                "Which cards with {fee} of at most {limit}{gst} also give {benefit}?",
                "fee threshold AND benefit (two hops)",
            ),
            (
                "I want {benefit} but {fee} no higher than {limit}{gst}. Which cards qualify?",
                "fee threshold AND benefit, phrased as a need",
            ),
            (
                "Show cards offering {benefit} whose {fee} is {limit} or less{gst}.",
                "fee threshold AND benefit",
            ),
        ),
    ),
    _fam(
        "t2-benefit",
        "cards offering a benefit, optionally with a condition on it",
        (
            ("Which cards give {benefit}?", "benefit filter"),
            ("If I want {benefit}, which cards should I look at?", "benefit filter as a need"),
            ("Name the cards that come with {benefit}.", "benefit filter"),
        ),
    ),
    _fam(
        "t2-network",
        "cards available on a card network",
        (
            ("Which cards are available on {network}?", "network membership"),
            ("I'd like a {network} credit card. Which cards can I get on {network}?", "network"),
            ("Which of the cards come in a {network} variant?", "network membership"),
        ),
    ),
    _fam(
        "t2-exclusion",
        "cards that exclude a spend category from rewards",
        (
            ("Which cards give no rewards on {category}?", "reward exclusion"),
            ("Which cards won't earn me anything on {category}?", "reward exclusion"),
            ("On which cards do {category} earn no reward points or cashback?", "exclusion"),
        ),
    ),
    _fam(
        "t2-exclusion-exception",
        "cards that exclude a category but still earn at named merchants in it",
        (
            (
                "Which cards exclude {category} from rewards in general but still reward it at "
                "a few named merchants?",
                "exclusion with merchant-scoped exception",
            ),
            (
                "Some cards give nothing on {category} except at certain brands. Which cards "
                "are like that?",
                "exclusion with merchant-scoped exception",
            ),
            (
                "Which cards have a merchant-specific reward on {category} even though they "
                "exclude {category} otherwise?",
                "exclusion with exception",
            ),
        ),
    ),
    _fam(
        "t2-merchant-rule",
        "cards with a reward rule naming a merchant brand",
        (
            ("Which cards have a special reward rate for {brand}?", "merchant-scoped rules"),
            ("Which cards give extra rewards specifically on {brand}?", "merchant-scoped rules"),
            ("Which cards name {brand} in their reward rules?", "merchant-scoped rules"),
        ),
    ),
    _fam(
        "t2-best-merchant",
        "the card with the highest rupee reward rate at a merchant brand",
        (
            (
                "Counting only cards whose rewards can be valued in rupees, which card gives "
                "the highest reward rate on {brand}?",
                "rank cards at a merchant (merchant rules, category rules, base rates)",
            ),
            (
                "Among the cards with a stated rupee value for their rewards, which one earns "
                "the most per rupee spent on {brand}?",
                "rank cards at a merchant",
            ),
            (
                "Which card would reward a {brand} order best, considering only cards whose "
                "points or cashback have a rupee value?",
                "rank cards at a merchant",
            ),
        ),
    ),
    _fam(
        "t2-best-category",
        "the card with the highest category-wide rupee reward rate",
        (
            (
                "Counting only cards whose rewards can be valued in rupees, which card gives "
                "the highest reward rate across all {category} (not just at specific "
                "merchants)?",
                "rank cards for a category, category-wide rates only",
            ),
            (
                "Ignoring merchant-specific offers and cards without a rupee value for their "
                "points, which card earns the most on {category} in general?",
                "rank cards for a category, category-wide rates only",
            ),
            (
                "Which card has the best category-wide reward rate for {category}, among cards "
                "whose rewards have a rupee value?",
                "rank cards for a category",
            ),
        ),
    ),
    _fam(
        "t2-compare",
        "which of two cards has the lower fee",
        (
            ("Which has the lower {fee}{gst}: the {a} or the {b}?", "compare two cards"),
            ("Between the {a} and the {b}, which one charges less {fee}{gst}?", "compare two"),
            ("Is the {fee} lower on the {a} or on the {b}{gst}?", "compare two cards"),
        ),
    ),
    _fam(
        "t2-issuer",
        "one issuer's cards that meet a condition",
        (
            ("Which {issuer} cards {condition}?", "issuer filter plus a fact condition"),
            ("Of the {issuer} cards, which ones {condition}?", "issuer filter plus a condition"),
            ("Among {issuer}'s cards, which {condition}?", "issuer filter plus a condition"),
        ),
    ),
    _fam(
        "t2-cap-group",
        "the spend categories that share one reward cap on a card",
        (
            ("On the {card}, which {members} share one reward cap?", "shared caps"),
            (
                "My {card} has a combined cap on its accelerated rewards. Which {members} "
                "count toward it?",
                "shared caps",
            ),
            ("Which {members} on the {card} draw from the same reward cap?", "shared caps"),
        ),
    ),
)
FAMILY_BY_ID: Final = {f.id: f for f in FAMILIES}

# ---------------------------------------------------------------------------------------------
# Catalog reading (written for the builder; independent of the graph templates)
# ---------------------------------------------------------------------------------------------

GENERIC_MERCHANT_WORDS: Final = frozenset(
    {"partner", "partners", "merchant", "merchants", "preferred", "portal", "brands", "select"}
)

FEE_FIELDS: Final[dict[str, tuple[str, str, bool]]] = {
    # catalog field -> (question label, graph Fee kind, is an INR amount)
    "annual_fee_inr": ("an annual fee", "annual_fee", True),
    "joining_fee_inr": ("a joining fee", "joining_fee", True),
    "forex_markup_pct": ("a forex markup", "forex_markup", False),
}
FEE_NOUNS: Final[dict[str, str]] = {
    "annual_fee_inr": "annual fee",
    "joining_fee_inr": "joining fee",
    "forex_markup_pct": "forex markup",
}

CATEGORY_LABELS: Final[dict[str, str]] = {
    "dining": "dining",
    "grocery": "groceries",
    "fuel": "fuel",
    "entertainment": "entertainment",
    "insurance": "insurance premiums",
    "utilities": "utility bills",
    "telecom": "mobile and DTH recharges",
    "international": "international spends",
    "jewellery": "jewellery purchases",
    "education": "education fees",
    "wallet": "wallet loads",
    "government": "government payments",
    "hotel": "hotel bookings",
    "airline": "airline tickets",
    "food_delivery": "food delivery",
    "online_shopping": "online shopping",
    "travel": "travel",
}


def number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float):
        return float(value)
    try:
        return float(str(value).replace(",", "").replace("₹", "").replace("%", "").strip())
    except ValueError:
        return None


def fee_facts(card: CardInfo, field_name: str) -> list[tuple[Fact, float]]:
    out = []
    for f in card.of(field_name):
        v = number(f.value)
        if v is not None:
            out.append((f, v))
    return out


def benefit_facts(card: CardInfo, kind: str) -> list[Fact]:
    """Benefit facts of one kind; lounge facts count only with at least one visit."""
    out = []
    for f in card.of(kind):
        if kind.endswith("lounge_access"):
            visits = number(f.value.get("visits")) if isinstance(f.value, dict) else None
            if visits is None or visits <= 0:
                continue
        out.append(f)
    return out


def networks(card: CardInfo) -> dict[str, list[Fact]]:
    out: dict[str, list[Fact]] = {}
    for f in card.of("network"):
        values = f.value if isinstance(f.value, list) else [f.value]
        for v in values:
            if v:
                out.setdefault(str(v).strip(), []).append(f)
    return out


def exclusions(card: CardInfo) -> set[str]:
    out = set()
    for f in card.of("reward_exclusion"):
        cat = f.value if isinstance(f.value, str) else (f.value or {}).get("category")
        if cat:
            out.add(str(cat))
    return out


@dataclass(frozen=True)
class Rule:
    fact: Fact
    category: str
    merchants: tuple[str, ...]
    earn_type: str
    rate: float
    per_inr: float | None
    cap: float | None
    cap_unit: str | None
    cap_period: str | None
    cap_group: str | None


def rules(card: CardInfo) -> list[Rule]:
    out = []
    for f in card.of("reward_rule"):
        v = f.value if isinstance(f.value, dict) else {}
        rate = number(v.get("rate"))
        if rate is None or not v.get("category"):
            continue
        out.append(
            Rule(
                fact=f,
                category=str(v["category"]),
                merchants=tuple(str(m) for m in v.get("merchants") or [] if m),
                earn_type=str(v.get("earn_type") or ""),
                rate=rate,
                per_inr=number(v.get("per_inr")),
                cap=number(v.get("cap")),
                cap_unit=v.get("cap_unit"),
                cap_period=v.get("cap_period"),
                cap_group=v.get("cap_group"),
            )
        )
    return out


def point_value(card: CardInfo) -> tuple[float | None, Fact | None]:
    facts = card.of("reward_point_value_inr")
    if len(facts) != 1:
        return None, None
    return number(facts[0].value), facts[0]


def effective_pct(card: CardInfo, rule: Rule) -> float | None:
    """The rupee value of a rule per ₹100 spent (a percentage), or None when not valuable."""
    if rule.earn_type == "cashback" and rule.per_inr is None:
        return rule.rate
    value, _ = point_value(card)
    if rule.per_inr and rule.per_inr > 0 and value is not None:
        return round(100.0 * rule.rate * value / rule.per_inr, 4)
    return None


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower().replace("&", " "))


def names_brand(rule_merchant: str, brand: str) -> bool:
    """Whether a rule's merchant entry names this brand: the whole entry, or one of its words,
    equals the brand; an entry with a generic word ("partner merchants") names no merchant."""
    words = _words(rule_merchant)
    if set(words) & GENERIC_MERCHANT_WORDS:
        return False
    key = "".join(_words(brand))
    return bool(key) and (key == "".join(words) or key in words)


def merchant_rules(card: CardInfo, brand: str) -> list[Rule]:
    return [
        r for r in rules(card) if r.merchants and any(names_brand(m, brand) for m in r.merchants)
    ]


def category_rule(card: CardInfo, category: str) -> tuple[str, list[Rule]]:
    """What a card earns across a category outside named merchants: ``("excluded", [])``,
    ``("category", rules)``, ``("base_rate", [all_other rule])`` or ``("none", [])``."""
    if category in exclusions(card):
        return "excluded", []
    own = [r for r in rules(card) if not r.merchants and r.category == category]
    if own:
        return "category", own
    base = [r for r in rules(card) if not r.merchants and r.category == "all_other"]
    return ("base_rate", base) if base else ("none", [])


def brand_categories(kit: Kit, brand: str) -> list[str]:
    return sorted({str(m["category"]) for m in kit.merchants if merchant_brand(m["name"]) == brand})


# ---------------------------------------------------------------------------------------------
# Instances
# ---------------------------------------------------------------------------------------------


@dataclass
class Instance:
    family: str
    template_id: str
    slots: dict[str, str]
    value: Any  # list of card ids / category names, or one card id
    value_type: str
    answer: str
    evidence_ids: list[str]
    keep: list[str]
    computation: dict[str, Any]
    check: dict[str, Any] | None = None  # graph template consistency spec
    labels: dict[str, str] = field(default_factory=dict)  # id -> display name


def _names(kit: Kit, ids: Sequence[str]) -> str:
    names = [kit.cards[i].short for i in ids]
    if not names:
        return "none"
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _fee_text(field_name: str, value: float) -> str:
    return f"{value:g}%" if field_name == "forex_markup_pct" else inr(value)


def fee_cap(
    kit: Kit, field_name: str, limit: float
) -> tuple[list[str], list[str], dict[str, float]]:
    """Cards whose fee is at most ``limit``: (card ids, evidence ids, values by card)."""
    hits: dict[str, float] = {}
    evidence: list[str] = []
    for card in kit.cards.values():
        facts = fee_facts(card, field_name)
        if len(facts) == 1 and facts[0][1] <= limit:
            hits[card.card_id] = facts[0][1]
            evidence.append(f"kg:Fee:{facts[0][0].fact_id}")
    ids = sorted(hits, key=lambda c: (hits[c], c))
    return ids, evidence, hits


def _gst(field_name: str) -> str:
    return " (before GST)" if FEE_FIELDS[field_name][2] else ""


def inst_fee_cap(kit: Kit, template_id: str, field_name: str, limit: float) -> Instance:
    ids, evidence, values = fee_cap(kit, field_name, limit)
    label = FEE_FIELDS[field_name][0]
    limit_text = _fee_text(field_name, limit)
    unknown = sorted(c for c in kit.cards if not fee_facts(kit.cards[c], field_name))
    answer = (
        f"{len(ids)} card(s): "
        + "; ".join(f"{kit.cards[c].short} ({_fee_text(field_name, values[c])})" for c in ids)
        + "."
    )
    if unknown:
        answer += f" Not stated for: {_names(kit, unknown)}."
    return Instance(
        "t2-fee-cap",
        template_id,
        {"fee": label, "limit": limit_text, "gst": _gst(field_name)},
        ids,
        "set",
        answer,
        evidence,
        [limit_text],
        {"rule": f"{field_name} <= {limit} (single stated fact per card)", "values": values},
        {
            "template": "cards_by_fee_max",
            "params": {"fee_kind": FEE_FIELDS[field_name][1], "max_value": limit},
        },
    )


BENEFIT_LABELS: Final[dict[str, str]] = {
    "domestic_lounge_access": "complimentary domestic airport lounge access",
    "international_lounge_access": "complimentary international airport lounge access",
    "fuel_surcharge_waiver": "a fuel surcharge waiver",
}


def inst_fee_and_benefit(
    kit: Kit, template_id: str, field_name: str, limit: float, benefit: str
) -> Instance:
    ids, _, values = fee_cap(kit, field_name, limit)
    hits, evidence = [], []
    for c in ids:
        facts = benefit_facts(kit.cards[c], benefit)
        if facts:
            hits.append(c)
            evidence.append(f"kg:Fee:{fee_facts(kit.cards[c], field_name)[0][0].fact_id}")
            evidence.extend(f"kg:Benefit:{f.fact_id}" for f in facts)
    label = FEE_FIELDS[field_name][0]
    limit_text = _fee_text(field_name, limit)
    answer = (
        f"{_names(kit, hits)}. Of the cards with {label} of at most {limit_text}"
        f" ({_names(kit, ids)}), only these state {BENEFIT_LABELS[benefit]}."
    )
    return Instance(
        "t2-fee-and-benefit",
        template_id,
        {
            "fee": label,
            "limit": limit_text,
            "gst": _gst(field_name),
            "benefit": BENEFIT_LABELS[benefit],
        },
        hits,
        "set",
        answer,
        evidence,
        [limit_text],
        {"rule": f"{field_name} <= {limit} AND has {benefit} (visits > 0)", "fee_values": values},
        {
            "template": "cards_by_fee_max_with_benefit",
            "params": {
                "fee_kind": FEE_FIELDS[field_name][1],
                "max_value": limit,
                "benefit_kind": benefit,
            },
        },
    )


def inst_benefit(
    kit: Kit,
    template_id: str,
    benefit: str,
    label: str,
    keep_fact: Callable[[Fact], bool] = lambda _f: True,
    rule: str = "",
) -> Instance:
    hits: list[str] = []
    evidence: list[str] = []
    detail: dict[str, Any] = {}
    for card in kit.cards.values():
        facts = [f for f in benefit_facts(card, benefit) if keep_fact(f)]
        if facts:
            hits.append(card.card_id)
            evidence.extend(f"kg:Benefit:{f.fact_id}" for f in facts)
            detail[card.card_id] = [f.value for f in facts]
    hits.sort()
    return Instance(
        "t2-benefit",
        template_id,
        {"benefit": label},
        hits,
        "set",
        f"{_names(kit, hits)}.",
        evidence,
        [],
        {"rule": rule or f"has {benefit}", "facts": detail},
        {
            "template": "cards_with_benefit",
            "params": {"benefit_kind": benefit, "min_visits": None},
            "filter": rule,
        },
    )


def inst_network(kit: Kit, template_id: str, network: str) -> Instance:
    hits = sorted(c for c, card in kit.cards.items() if network in networks(card))
    evidence = [f"kg:Card:{c}" for c in hits] + [f"kg:Network:{network}"]
    unknown = sorted(c for c, card in kit.cards.items() if not card.of("network"))
    answer = f"{_names(kit, hits)}."
    if unknown:
        answer += f" The documents name no network for {len(unknown)} other card(s)."
    return Instance(
        "t2-network",
        template_id,
        {"network": network},
        hits,
        "set",
        answer,
        evidence,
        [network],
        {"rule": f"network facts include {network}"},
        {"template": "cards_by_network", "params": {"network": network}},
    )


def inst_exclusion(kit: Kit, template_id: str, category: str) -> Instance:
    hits = sorted(c for c, card in kit.cards.items() if category in exclusions(card))
    exceptions = {
        c: [
            r.fact.fact_id
            for r in rules(kit.cards[c])
            if r.merchants and _rule_in_category(kit, r, category)
        ]
        for c in hits
    }
    if any(exceptions.values()):
        raise ValueError(f"{category}: excluded cards have merchant exceptions {exceptions}")
    evidence = [f"kg:Card:{c}" for c in hits] + [f"kg:Category:{category}"]
    return Instance(
        "t2-exclusion",
        template_id,
        {"category": CATEGORY_LABELS[category]},
        hits,
        "set",
        f"{_names(kit, hits)} {'excludes' if len(hits) == 1 else 'exclude'} "
        f"{CATEGORY_LABELS[category]} from rewards.",
        evidence,
        [],
        {"rule": f"reward_exclusion = {category}; no merchant-scoped exception in it"},
        {"template": "cards_excluding_category", "params": {"category": category}},
    )


def _rule_in_category(kit: Kit, rule: Rule, category: str) -> bool:
    """A merchant-scoped rule reaches a category if filed under it or one of its brands sits in
    it (warehouse merchants)."""
    if rule.category == category:
        return True
    return any(
        merchant_brand(m["name"])
        and any(names_brand(x, merchant_brand(m["name"])) for x in rule.merchants)
        for m in kit.merchants
        if m["category"] == category
    )


def inst_exclusion_exception(kit: Kit, template_id: str, category: str) -> Instance:
    hits: list[str] = []
    evidence: list[str] = []
    detail: dict[str, Any] = {}
    for c, card in sorted(kit.cards.items()):
        if category not in exclusions(card):
            continue
        scoped = [r for r in rules(card) if r.merchants and _rule_in_category(kit, r, category)]
        if scoped:
            hits.append(c)
            evidence.extend(f"kg:RewardRule:{r.fact.fact_id}" for r in scoped)
            detail[c] = [list(r.merchants) for r in scoped]
    evidence.append(f"kg:Category:{category}")
    answer = (
        f"{_names(kit, hits)}: {'it excludes' if len(hits) == 1 else 'they exclude'} "
        f"{CATEGORY_LABELS[category]} but still earn at named merchants ("
        + "; ".join(
            f"{kit.cards[c].short}: {', '.join(dict.fromkeys(m for ms in detail[c] for m in ms))}"
            for c in hits
        )
        + ")."
    )
    return Instance(
        "t2-exclusion-exception",
        template_id,
        {"category": CATEGORY_LABELS[category]},
        hits,
        "set",
        answer,
        evidence,
        [],
        {
            "rule": f"excludes {category} AND has a merchant-scoped rule reaching {category}",
            "merchants": detail,
        },
        {
            "template": "cards_excluding_category",
            "params": {"category": category},
            "filter": "exceptions",
        },
    )


def inst_merchant_rule(kit: Kit, template_id: str, brand: str) -> Instance:
    hits: list[str] = []
    evidence: list[str] = []
    detail: dict[str, Any] = {}
    for c, card in sorted(kit.cards.items()):
        found = merchant_rules(card, brand)
        if found:
            hits.append(c)
            evidence.extend(f"kg:RewardRule:{r.fact.fact_id}" for r in found)
            detail[c] = [
                {"rate": r.rate, "earn_type": r.earn_type, "per_inr": r.per_inr} for r in found
            ]
    return Instance(
        "t2-merchant-rule",
        template_id,
        {"brand": brand},
        hits,
        "set",
        f"{_names(kit, hits)} {'has a reward rule' if len(hits) == 1 else 'have reward rules'} "
        f"naming {brand}.",
        evidence,
        [brand],
        {"rule": f"reward_rule.merchants names brand {brand!r}", "rules": detail},
        {
            "template": "cards_rewarding_merchant",
            "params": {"merchant": brand},
            "filter": "scope=merchants",
        },
    )


def rates_at_brand(
    kit: Kit, brand: str, category: str
) -> dict[str, tuple[float | None, list[Rule], str]]:
    """Each card's effective rate at a brand inside one of its categories."""
    out: dict[str, tuple[float | None, list[Rule], str]] = {}
    for c, card in kit.cards.items():
        named = merchant_rules(card, brand)
        if named:
            pcts = {effective_pct(card, r) for r in named}
            if len(pcts) > 1:  # e.g. Prime / non-Prime rates for one merchant: no single rate
                out[c] = (None, named, "ambiguous")
            else:
                out[c] = (pcts.pop(), named, "merchants")
            continue
        scope, found = category_rule(card, category)
        if scope == "excluded":
            out[c] = (0.0, [], scope)
        elif found:
            vals = [effective_pct(card, r) for r in found]
            out[c] = (None if None in vals else max(p for p in vals if p is not None), found, scope)
        else:
            out[c] = (None, [], scope)
    return out


def _winner(rates: Mapping[str, float | None]) -> tuple[str, float, str, float] | None:
    valued = sorted(((p, c) for c, p in rates.items() if p is not None), reverse=True)
    if len(valued) < 2 or valued[0][0] <= valued[1][0]:
        return None
    return valued[0][1], valued[0][0], valued[1][1], valued[1][0]


def _rule_evidence(kit: Kit, card_id: str, found: Sequence[Rule]) -> list[str]:
    ids = [f"kg:RewardRule:{r.fact.fact_id}" for r in found]
    _, term = point_value(kit.cards[card_id])
    if term is not None and any(r.per_inr for r in found):
        ids.append(f"kg:Term:{term.fact_id}")
    return ids


def inst_best_merchant(kit: Kit, template_id: str, brand: str) -> Instance:
    cats = brand_categories(kit, brand)
    if not cats:
        raise ValueError(f"brand {brand!r} has no warehouse merchants")
    winners = set()
    table: dict[str, Any] = {}
    per_cat = []
    for cat in cats:
        rates = rates_at_brand(kit, brand, cat)
        w = _winner({c: r[0] for c, r in rates.items()})
        if w is None:
            raise ValueError(f"{brand}/{cat}: no unique winner")
        winners.add(w[0])
        table[cat] = {c: r[0] for c, r in rates.items()}
        per_cat.append((cat, w, rates))
    if len(winners) != 1:
        raise ValueError(f"{brand}: winner depends on the category {winners}")
    win, pct = per_cat[0][1][0], per_cat[0][1][1]
    evidence = _rule_evidence(kit, win, per_cat[0][2][win][1])
    seconds = []
    for cat, (_, _, second, pct2), rates in per_cat:
        evidence += _rule_evidence(kit, second, rates[second][1])
        where = f" for {cat} merchants" if len(per_cat) > 1 else ""
        seconds.append(f"the {kit.cards[second].short} ({pct2:g}%){where}")
    rates = per_cat[0][2]
    unvalued = sorted(c for c, r in rates.items() if r[0] is None)
    answer = f"{kit.cards[win].short}: {pct:g}% at {brand}, ahead of " + " and ".join(seconds) + "."
    if unvalued:
        answer += f" Left out (no rupee value): {_names(kit, unvalued)}."
    return Instance(
        "t2-best-merchant",
        template_id,
        {"brand": brand},
        win,
        "text",
        answer,
        evidence,
        [brand],
        {
            "rule": "max effective % at the brand (named rule, else category rule, else base rate)",
            "rates": table,
        },
        {"template": "cards_rewarding_merchant", "params": {"merchant": brand}, "filter": "best"},
    )


def inst_best_category(kit: Kit, template_id: str, category: str) -> Instance:
    rates: dict[str, float | None] = {}
    found: dict[str, list[Rule]] = {}
    for c, card in kit.cards.items():
        scope, rs = category_rule(card, category)
        found[c] = rs
        if scope == "excluded":
            rates[c] = 0.0
        elif rs:
            pcts = [effective_pct(card, r) for r in rs]
            rates[c] = None if None in pcts else max(p for p in pcts if p is not None)
        else:
            rates[c] = None
    w = _winner(rates)
    if w is None:
        raise ValueError(f"{category}: no unique winner")
    win, pct, second, pct2 = w
    evidence = _rule_evidence(kit, win, found[win]) + _rule_evidence(kit, second, found[second])
    unvalued = sorted(c for c, p in rates.items() if p is None)
    answer = (
        f"{kit.cards[win].short}: {pct:g}% across {CATEGORY_LABELS[category]}, ahead of the "
        f"{kit.cards[second].short} ({pct2:g}%). Left out (no rupee value): "
        f"{_names(kit, unvalued)}."
    )
    return Instance(
        "t2-best-category",
        template_id,
        {"category": CATEGORY_LABELS[category]},
        win,
        "text",
        answer,
        evidence,
        [],
        {
            "rule": "max category-wide effective % (category rule, else base rate; 0 if excluded)",
            "rates": rates,
        },
        {
            "template": "best_cards_for_category",
            "params": {"category": category},
            "filter": "best_wide",
        },
    )


def inst_compare(kit: Kit, template_id: str, field_name: str, a: str, b: str) -> Instance:
    fa, fb = fee_facts(kit.cards[a], field_name), fee_facts(kit.cards[b], field_name)
    if len(fa) != 1 or len(fb) != 1 or fa[0][1] == fb[0][1]:
        raise ValueError(f"compare {field_name} {a} {b}: not one distinct fact each")
    lower = a if fa[0][1] < fb[0][1] else b
    noun = FEE_NOUNS[field_name]
    answer = (
        f"The {kit.cards[lower].short}: {noun} {_fee_text(field_name, min(fa[0][1], fb[0][1]))} vs "
        f"{_fee_text(field_name, max(fa[0][1], fb[0][1]))}."
    )
    return Instance(
        "t2-compare",
        template_id,
        {"fee": noun, "gst": _gst(field_name), "a": kit.cards[a].short, "b": kit.cards[b].short},
        lower,
        "text",
        answer,
        [f"kg:Fee:{fa[0][0].fact_id}", f"kg:Fee:{fb[0][0].fact_id}"],
        [kit.cards[a].short, kit.cards[b].short],
        {"rule": f"min {field_name}", "values": {a: fa[0][1], b: fb[0][1]}},
        {
            "template": "compare_cards_fee",
            "params": {"card": a, "card_b": b, "fee_kind": FEE_FIELDS[field_name][1]},
        },
    )


def inst_issuer(
    kit: Kit,
    template_id: str,
    issuer: str,
    condition: str,
    test: Callable[[CardInfo], list[str] | None],
    rule: str,
    check: dict[str, Any] | None = None,
) -> Instance:
    hits, evidence = [], []
    for c, card in sorted(kit.cards.items()):
        if card.issuer != issuer:
            continue
        ids = test(card)
        if ids:
            hits.append(c)
            evidence.extend(ids)
    label = "SBI" if issuer == "sbi-card" else ISSUER_LABELS[issuer]
    return Instance(
        "t2-issuer",
        template_id,
        {"issuer": label, "condition": condition},
        hits,
        "set",
        f"{_names(kit, hits)}.",
        evidence,
        [label],
        {"rule": rule},
        check,
    )


def inst_cap_group(kit: Kit, template_id: str, card_id: str) -> Instance:
    groups: dict[str, list[Rule]] = {}
    for r in rules(kit.cards[card_id]):
        if r.cap_group:
            groups.setdefault(r.cap_group, []).append(r)
    if len(groups) != 1:
        raise ValueError(f"{card_id}: expected exactly one cap group, got {sorted(groups)}")
    ((group, members),) = groups.items()
    cap = members[0]
    if all(r.merchants for r in members):  # merchant-scoped group: the merchants share the cap
        value = sorted({m for r in members for m in r.merchants})
        what = "merchants"
    elif not any(r.merchants for r in members):
        value = sorted({r.category for r in members})
        what = "spend categories"
    else:  # categories mixed with merchant-scoped rules: no clean answer set
        raise ValueError(f"{card_id}: cap group mixes category and merchant rules")
    answer = (
        f"{', '.join(value)}: they share one cap of {cap.cap:g} {cap.cap_unit} per "
        f"{cap.cap_period}."
    )
    return Instance(
        "t2-cap-group",
        template_id,
        {"card": kit.cards[card_id].short, "members": what},
        value,
        "set",
        answer,
        [f"kg:RewardRule:{r.fact.fact_id}" for r in members],
        [kit.cards[card_id].short],
        {
            "rule": f"reward rules with cap_group {group}",
            "cap": [cap.cap, cap.cap_unit, cap.cap_period],
        },
        {
            "template": "card_reward_rules",
            "params": {"card": card_id},
            "filter": "cap_group_merchants" if what == "merchants" else "cap_group",
        },
    )


def _lounge_no_spend(f: Fact) -> bool:
    return isinstance(f.value, dict) and f.value.get("spend_condition_inr") in (None, 0)


def _quarterly_at_least(n: int) -> Callable[[Fact], bool]:
    def test(f: Fact) -> bool:
        v = f.value if isinstance(f.value, dict) else {}
        visits = number(v.get("visits"))
        return v.get("period") == "quarter" and visits is not None and visits >= n

    return test


def _annual_fee_above(limit: float) -> Callable[[CardInfo], list[str] | None]:
    def test(card: CardInfo) -> list[str] | None:
        facts = fee_facts(card, "annual_fee_inr")
        return (
            [f"kg:Fee:{facts[0][0].fact_id}"] if len(facts) == 1 and facts[0][1] > limit else None
        )

    return test


def _waiver_at_most(limit: float) -> Callable[[CardInfo], list[str] | None]:
    def test(card: CardInfo) -> list[str] | None:
        waivers = card.of("annual_fee_waiver")
        annual = card.of("annual_fee_inr")
        if len(waivers) != 1 or len(annual) != 1:
            return None
        spend = (
            number((waivers[0].value or {}).get("spend_inr"))
            if isinstance(waivers[0].value, dict)
            else None
        )
        # the waiver is a property of the card's annual-fee Fee node in the graph
        return [f"kg:Fee:{annual[0].fact_id}"] if spend is not None and spend <= limit else None

    return test


def _has_benefit(kind: str) -> Callable[[CardInfo], list[str] | None]:
    def test(card: CardInfo) -> list[str] | None:
        facts = benefit_facts(card, kind)
        return [f"kg:Benefit:{f.fact_id}" for f in facts] or None

    return test


# Template variant per instance where the default alternation would put two near-identical
# texts side by side (family -> {instance index: v1 variant index}).
VARIANTS: Final[dict[str, dict[int, int]]] = {
    "t2-fee-and-benefit": {0: 0, 1: 1, 2: 0, 3: 1, 4: 1},
    "t2-exclusion-exception": {0: 0, 1: 1, 2: 0},
}


def instances(kit: Kit) -> list[Instance]:
    """Every T2 instance (fixed order). Template variants alternate within a family."""
    out: list[Instance] = []

    def add(make: Callable[[str], Instance], family: str, n: int) -> None:
        fam = FAMILY_BY_ID[family]
        variant = VARIANTS.get(family, {}).get(n, n % len(fam.v1))
        try:
            out.append(make(fam.v1[variant]))
        except ValueError as exc:  # an instance with no unique answer is skipped, loudly
            log.warning("T2 %s instance skipped: %s", family, exc)

    fee_caps = [
        ("annual_fee_inr", 500),
        ("annual_fee_inr", 999),
        ("joining_fee_inr", 499),
        ("joining_fee_inr", 1000),
        ("forex_markup_pct", 2),
    ]
    for n, (f, lim) in enumerate(fee_caps):
        add(partial(inst_fee_cap, kit, field_name=f, limit=lim), "t2-fee-cap", n)
    fee_benefits = [
        ("annual_fee_inr", 500, "domestic_lounge_access"),
        ("forex_markup_pct", 2, "domestic_lounge_access"),
        ("annual_fee_inr", 3500, "international_lounge_access"),
        ("annual_fee_inr", 500, "fuel_surcharge_waiver"),
        ("joining_fee_inr", 2500, "international_lounge_access"),
    ]
    for n, (f, lim, b) in enumerate(fee_benefits):
        add(
            partial(inst_fee_and_benefit, kit, field_name=f, limit=lim, benefit=b),
            "t2-fee-and-benefit",
            n,
        )
    benefits: list[tuple[str, str, Callable[[Fact], bool], str]] = [
        (
            "international_lounge_access",
            BENEFIT_LABELS["international_lounge_access"],
            lambda f: True,
            "",
        ),
        (
            "domestic_lounge_access",
            "domestic airport lounge access without any minimum spend condition",
            _lounge_no_spend,
            "domestic lounge fact with visits > 0 and no spend condition",
        ),
        (
            "domestic_lounge_access",
            "at least 4 domestic airport lounge visits per quarter",
            _quarterly_at_least(4),
            "domestic lounge fact with period quarter and visits >= 4",
        ),
        ("fuel_surcharge_waiver", BENEFIT_LABELS["fuel_surcharge_waiver"], lambda f: True, ""),
    ]
    for n, (kind, label, test, rule) in enumerate(benefits):
        add(
            partial(inst_benefit, kit, benefit=kind, label=label, keep_fact=test, rule=rule),
            "t2-benefit",
            n,
        )
    for n, net in enumerate(["RuPay", "Visa", "American Express", "Mastercard"]):
        add(partial(inst_network, kit, network=net), "t2-network", n)
    for n, cat in enumerate(["insurance", "entertainment", "jewellery", "education", "wallet"]):
        add(partial(inst_exclusion, kit, category=cat), "t2-exclusion", n)
    for n, cat in enumerate(["fuel", "utilities", "telecom"]):
        add(partial(inst_exclusion_exception, kit, category=cat), "t2-exclusion-exception", n)
    for n, brand in enumerate(
        ["Swiggy", "Zomato", "Myntra", "Cleartrip", "Flipkart", "Amazon", "Uber"]
    ):
        add(partial(inst_merchant_rule, kit, brand=brand), "t2-merchant-rule", n)
    for n, brand in enumerate(["Swiggy", "Zomato", "Myntra", "Uber", "Ola", "BPCL", "Cleartrip"]):
        add(partial(inst_best_merchant, kit, brand=brand), "t2-best-merchant", n)
    # Not fuel: the IndianOil card's base-rate fact says it excludes fuel, but its exclusion
    # facts do not list fuel, so a category-wide fuel ranking would rest on a catalog gap.
    for n, cat in enumerate(["dining", "grocery", "hotel", "airline", "utilities"]):
        add(partial(inst_best_category, kit, category=cat), "t2-best-category", n)
    compares = [
        ("annual_fee_inr", "hdfc-regalia-gold", "icici-sapphiro"),
        ("joining_fee_inr", "axis-atlas", "icici-sapphiro"),
        ("forex_markup_pct", "icici-amazon-pay", "hdfc-regalia-gold"),
        ("annual_fee_inr", "sbi-cashback", "hdfc-millennia"),
        ("joining_fee_inr", "axis-ace", "axis-flipkart"),
        ("annual_fee_inr", "hdfc-swiggy", "axis-myzone"),
    ]
    for n, (f, a, b) in enumerate(compares):
        add(partial(inst_compare, kit, field_name=f, a=a, b=b), "t2-compare", n)
    issuers: list[
        tuple[str, str, Callable[[CardInfo], list[str] | None], str, dict[str, Any] | None]
    ] = [
        (
            "hdfc",
            "charge an annual fee above ₹500 (before GST)",
            _annual_fee_above(500),
            "issuer hdfc AND annual_fee_inr > 500",
            {
                "template": "cards_by_issuer",
                "params": {"issuer": "hdfc"},
                "filter": "annual_fee>500",
            },
        ),
        (
            "sbi-card",
            "waive the annual fee on yearly spends of ₹1 lakh or less",
            _waiver_at_most(100000),
            "issuer sbi-card AND annual_fee_waiver.spend_inr <= 100000",
            None,
        ),
        (
            "icici",
            "offer complimentary domestic airport lounge access",
            _has_benefit("domestic_lounge_access"),
            "issuer icici AND domestic lounge visits > 0",
            None,
        ),
        (
            "axis",
            "give a fuel surcharge waiver",
            _has_benefit("fuel_surcharge_waiver"),
            "issuer axis AND fuel_surcharge_waiver",
            None,
        ),
        (
            "hdfc",
            "give a fuel surcharge waiver",
            _has_benefit("fuel_surcharge_waiver"),
            "issuer hdfc AND fuel_surcharge_waiver",
            None,
        ),
    ]
    for n, (iss, cond, card_test, rule, check) in enumerate(issuers):
        add(
            partial(
                inst_issuer,
                kit,
                issuer=iss,
                condition=cond,
                test=card_test,
                rule=rule,
                check=check,
            ),
            "t2-issuer",
            n,
        )
    # Not Axis Atlas: its group mixes two categories with a merchant-scoped portal rule.
    for n, card in enumerate(["sbi-bpcl", "icici-hpcl-super-saver", "hdfc-indianoil", "axis-ace"]):
        add(partial(inst_cap_group, kit, card_id=card), "t2-cap-group", n)
    return out


def make_candidates(kit: Kit) -> list[Candidate]:
    out = []
    for n, inst in enumerate(instances(kit), 1):
        fam = FAMILY_BY_ID[inst.family]
        template = fam.template(inst.template_id)
        text = template.text.format(**inst.slots)
        labels = {c: kit.cards[c].name for c in kit.cards}
        value = inst.value
        meta: dict[str, Any] = {
            "family": inst.family,
            "template_text": text,
            "template_intent": f"{fam.description}: {template.intent}",
            "keep": inst.keep,
            "computation": inst.computation,
            "gold_source": "data/catalog/cards.yaml (+ warehouse merchants for brands)",
            "graph_check": inst.check,
        }
        if inst.value_type == "set" and all(v in labels for v in value):
            meta["value_labels"] = {v: labels[v] for v in value}
        elif isinstance(value, str) and value in labels:
            meta["value_labels"] = {value: labels[value]}
        out.append(
            Candidate(
                local_id=f"t2-{n:03d}",
                type="T2",
                question=text,
                answer=inst.answer,
                value=value,
                value_type=inst.value_type,  # type: ignore[arg-type]
                evidence_ids=list(dict.fromkeys(inst.evidence_ids)),
                stores=["graph"],
                template_id=inst.template_id,
                meta=meta,
            )
        )
    return out


def build_t2(
    client: LLMClient | None,
    kit: Kit,
    stats: CallStats | None = None,
    *,
    draft_dir: Any = None,
    critic: bool = True,
) -> DraftResult:
    stats = stats or CallStats()
    candidates = make_candidates(kit)
    refs = reference_questions(draft_dir, "T2")
    reject_reference_duplicates(candidates, refs)
    run_llm_steps(client, "T2", candidates, stats, critic=critic)
    reject_reference_duplicates(candidates, refs)
    return finish("T2", candidates, kit)


# ---------------------------------------------------------------------------------------------
# Consistency test against the graph templates (decision 9)
# ---------------------------------------------------------------------------------------------


def _from_rows(spec: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> Any:
    flt = spec.get("filter") or ""
    tid = spec["template"]
    if tid == "cards_with_benefit":
        if flt == "domestic lounge fact with visits > 0 and no spend condition":
            rows = [r for r in rows if not r.get("spend_condition_inr")]
        elif flt == "domestic lounge fact with period quarter and visits >= 4":
            rows = [r for r in rows if r.get("period") == "quarter" and (r.get("visits") or 0) >= 4]
        return sorted({r["card_id"] for r in rows})
    if tid == "cards_excluding_category" and flt == "exceptions":
        return sorted({r["card_id"] for r in rows if r.get("merchant_exceptions")})
    if tid == "cards_rewarding_merchant" and flt == "scope=merchants":
        return sorted({r["card_id"] for r in rows if r.get("scope") == "merchants"})
    if tid == "cards_rewarding_merchant" and flt == "best":
        best: dict[str, float] = {}
        for r in rows:
            if r.get("effective_pct") is not None:
                best[r["card_id"]] = max(best.get(r["card_id"], -1.0), float(r["effective_pct"]))
        return max(best, key=lambda c: best[c]) if best else None
    if tid == "best_cards_for_category":
        best = {}
        for r in rows:
            if r.get("scope") in ("category", "base_rate") and r.get("effective_pct") is not None:
                best[r["card_id"]] = max(best.get(r["card_id"], -1.0), float(r["effective_pct"]))
        return max(best, key=lambda c: best[c]) if best else None
    if tid == "compare_cards_fee":
        vals: dict[str, float] = {}
        for r in rows:
            v = r.get("pct") if r.get("pct") is not None else r.get("amount_inr")
            if v is not None:
                vals[r["card_id"]] = float(v)
        return min(vals, key=lambda c: vals[c]) if vals else None
    if tid == "cards_by_issuer" and flt == "annual_fee>500":
        return sorted(
            {
                r["card_id"]
                for r in rows
                if any((v or 0) > 500 for v in r.get("annual_fee_inr") or [])
            }
        )
    if tid == "card_reward_rules" and flt == "cap_group_merchants":
        return sorted({m for r in rows if r.get("cap_group") for m in r.get("merchants") or []})
    if tid == "card_reward_rules":
        return sorted({r["category"] for r in rows if r.get("cap_group")})
    return sorted({r["card_id"] for r in rows})


def graph_consistency(
    items: Sequence[Any], run: Callable[[str, dict[str, Any]], list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    """Run each item's matching graph template and compare. ``run(cypher, params)`` returns rows.

    Returns one record per item with a template: ``{qid, template, gold, graph, agree}``.
    """
    from cardpilot.kg.templates import get_template

    out = []
    for item in items:
        spec = item.meta.get("graph_check")
        if not spec:
            continue
        template = get_template(spec["template"])
        params = {**dict(template.fixed), **spec["params"], "row_cap": 1000}
        for p in template.params:
            params.setdefault(p.name, p.default if p.default != "as_of" else None)
        got = _from_rows(spec, run(template.cypher, params))
        gold = item.gold.value
        agree = (sorted(gold) == sorted(got or [])) if isinstance(gold, list) else gold == got
        out.append(
            {
                "qid": item.qid,
                "template": spec["template"],
                "gold": gold,
                "graph": got,
                "agree": agree,
            }
        )
    return out
