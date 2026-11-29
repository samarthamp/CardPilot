"""Router-train split and held-out dev set.

* ``evals/golden/v1/router_train.jsonl``: about 800 questions labelled with their gold stores
  (``vector`` / ``graph`` / ``sql``, multi-label; none for out-of-scope T6-like items), the
  training data of the learned router A6 (:func:`cardpilot.router.learned.training_data`).
* ``evals/golden/v1/dev.jsonl``: about 30 items with computed gold, for the effort pilot.

Both are :class:`~cardpilot.evaluation.schema.GoldenItem` files and both are disjoint from golden
set v1 (the draft files, kept and rejected) and from each other on three dimensions, checked by
:func:`overlap`:

1. **template ids**: router-train uses each templated family's reserved ``.c`` variant (v1 uses
   ``.a``/``.b``) and ``<t6 template>.c`` for its T6-like items; the dev set uses ``.d``
   variants defined here. T1/T4-like items have no template.
2. **chunk ids**: the chunk ids an item cites (``gold.evidence_ids``, ``meta.span_chunk_ids``,
   ``meta.quote_chunk_ids``, T4 ``meta.versions[].chunk_ids``). T1/T4-like items are drafted
   only from chunks no v1 (or dev) item cites. Templated T5 items cite the fee-schedule and RBI
   clause chunks their gold rests on, which v1 shares; in router-train those shared ids are
   moved out of the gold evidence into ``meta.withheld_chunk_ids`` (the router trains on the
   question and the stores only, and the stores are kept). Dev items never cite a shared chunk.
3. **near-duplicate questions**: the same normalisation and threshold as the drafts
   (``draft.normalize_question``, content-token Jaccard ≥ ``draft.DUP_JACCARD``).

Templated items also avoid v1's parameter slices (a (family, slots) pair whose text under a v1
template equals a v1 item's ``template_text`` is skipped) and v1's cardholders (``user_id``);
dev users, slices and charges are excluded from router-train. Gold values of templated items
come from the same code as v1 (``t2.py``, ``t3.py``, ``t5.py``), never from an LLM.

LLM steps (all ``paraphraser_train``, with this split's own prompt files
``golden_router_train_*.v1.md``): paraphrasing templated questions, drafting T1-like questions
from unused chunks (with a verbatim support quote, checked), T4-like questions from 2022 Master
Direction -> 2025 Directions clause pairs not used by v1, and T6-like questions (with a corpus
guard). The dev set additionally goes through v1's ``critic``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Final

from cardpilot.agent.state import Store, chunk_evidence_id, kg_evidence_id
from cardpilot.evaluation.golden import t1 as t1m
from cardpilot.evaluation.golden import t2, t3, t5, t6
from cardpilot.evaluation.golden.corpus import Corpus, content_tokens, squash
from cardpilot.evaluation.golden.draft import (
    DUP_JACCARD,
    Candidate,
    DraftResult,
    finalize,
    normalize_question,
    plain,
)
from cardpilot.evaluation.golden.llm import (
    PARAPHRASE_SCHEMA,
    T1_SCHEMA,
    CallStats,
    chunked,
    critique,
    prompt,
    prompt_ids,
    run_batches,
    structured,
)
from cardpilot.evaluation.golden.templated import (
    MONTHS,
    QUARTERS,
    CardInfo,
    Fact,
    Family,
    Kit,
    Period,
    Template,
    apply_paraphrases,
    critic_review,
    finish,
    graph_key_check,
    month_period,
    picker,
    range_period,
    reject_reference_duplicates,
    sql_str,
)
from cardpilot.evaluation.schema import GoldenItem, QuestionType, load_golden
from cardpilot.llm.client import LLMClient

log = logging.getLogger(__name__)

V1_DIR: Final = Path("evals/golden/v1")
DRAFT_DIR: Final = V1_DIR / "draft"
ROUTER_TRAIN_FILE: Final = "router_train.jsonl"
DEV_FILE: Final = "dev.jsonl"

ROLE: Final = "paraphraser_train"
PARAPHRASE_BATCH: Final = 30
T1_BATCH: Final = 24

# ~800 items in v1's type proportions (T1 58, T2 59, T3 55, T4 27, T5 59, T6 43 of 301).
TARGETS: Final[dict[str, int]] = {"T1": 154, "T2": 157, "T3": 146, "T4": 72, "T5": 157, "T6": 114}
# Oversampling before the LLM steps (paraphrase collisions, failed quotes, in-type dedupe).
OVERSAMPLE: Final = 1.2
TEMPLATED_TYPES: Final[tuple[QuestionType, ...]] = ("T2", "T3", "T5")
DEV_TARGETS: Final[dict[str, int]] = {"T1": 4, "T2": 8, "T3": 8, "T5": 7, "T6": 3}

PROMPT_NAMES: Final = (
    "golden_router_train_paraphraser_system",
    "golden_router_train_paraphraser",
    "golden_router_train_t1_system",
    "golden_router_train_t1",
    "golden_router_train_t4_system",
    "golden_router_train_t4",
    "golden_router_train_t6_system",
    "golden_router_train_t6",
)


# ---------------------------------------------------------------------------------------------
# References and the overlap check
# ---------------------------------------------------------------------------------------------


def item_chunk_ids(item: GoldenItem) -> set[str]:
    """Every chunk id an item cites as evidence (``meta.withheld_chunk_ids`` is not evidence)."""
    ids = {e.removeprefix("chunk:") for e in item.gold.evidence_ids if e.startswith("chunk:")}
    for key in ("span_chunk_ids", "quote_chunk_ids"):
        ids.update(str(x) for x in item.meta.get(key) or [])
    for version in item.meta.get("versions") or []:
        if isinstance(version, Mapping):
            ids.update(str(x) for x in version.get("chunk_ids") or [])
    return ids


def _tokens(text: str) -> frozenset[str]:
    return frozenset(content_tokens(text))


def near_duplicate(a_norm: str, a_tok: frozenset[str], b_norm: str, b_tok: frozenset[str]) -> bool:
    """``draft.dedupe``'s rule: same normalised text, or content-token Jaccard ≥ 0.7."""
    if a_norm == b_norm:
        return True
    if not a_tok or not b_tok:
        return False
    return len(a_tok & b_tok) / len(a_tok | b_tok) >= DUP_JACCARD


@dataclass
class Reference:
    """What another split uses: template ids, chunk ids, questions, cardholders, slot texts."""

    name: str
    template_ids: set[str] = field(default_factory=set)
    chunk_ids: set[str] = field(default_factory=set)
    questions: list[tuple[str, str, str, frozenset[str]]] = field(default_factory=list)
    users: set[str] = field(default_factory=set)
    slot_texts: set[str] = field(default_factory=set)  # normalised meta.template_text

    @classmethod
    def from_items(cls, name: str, items: Iterable[GoldenItem]) -> Reference:
        ref = cls(name)
        for item in items:
            ref.add(item.qid, item)
        return ref

    def add(self, label: str, item: GoldenItem) -> None:
        if item.template_id:
            self.template_ids.add(item.template_id)
        self.chunk_ids |= item_chunk_ids(item)
        self.add_question(label, item.question)
        if item.meta.get("user_id"):
            self.users.add(str(item.meta["user_id"]))
        if item.meta.get("template_text"):
            self.slot_texts.add(normalize_question(str(item.meta["template_text"])))

    def add_question(self, label: str, question: str) -> None:
        self.questions.append((label, question, normalize_question(question), _tokens(question)))

    def twin(self, question: str) -> tuple[str, str] | None:
        norm, tok = normalize_question(question), _tokens(question)
        for label, text, n, t in self.questions:
            if near_duplicate(norm, tok, n, t):
                return label, text
        return None

    def merged(self, other: Reference, name: str) -> Reference:
        return Reference(
            name,
            self.template_ids | other.template_ids,
            self.chunk_ids | other.chunk_ids,
            [*self.questions, *other.questions],
            self.users | other.users,
            self.slot_texts | other.slot_texts,
        )


def load_v1(draft_dir: Path) -> list[GoldenItem]:
    """Golden set v1 as drafted: kept and rejected items of every type (H2 may revive some)."""
    items: list[GoldenItem] = []
    for path in sorted(draft_dir.glob("t*.jsonl")) + sorted(draft_dir.glob("rejected_t*.jsonl")):
        items.extend(load_golden(path))
    if not items:
        raise FileNotFoundError(f"no v1 draft files in {draft_dir}")
    return items


def overlap(items: Sequence[GoldenItem], against: Sequence[GoldenItem]) -> dict[str, Any]:
    """The acceptance check: shared template ids, shared chunk ids, near-duplicate questions."""
    ref = Reference.from_items("against", against)
    templates = sorted({i.template_id for i in items if i.template_id} & ref.template_ids)
    chunks = sorted(set().union(*(item_chunk_ids(i) for i in items)) & ref.chunk_ids)
    dups = []
    for item in items:
        twin = ref.twin(item.question)
        if twin is not None:
            dups.append({"qid": item.qid, "question": item.question, "twin": twin[0]})
    withheld = sorted(
        {str(c) for i in items for c in i.meta.get("withheld_chunk_ids") or []} & ref.chunk_ids
    )
    return {
        "template_ids": templates,
        "chunk_ids": chunks,
        "near_duplicates": dups,
        "withheld_shared_chunk_ids": withheld,  # informational: not gold evidence
        "items": len(items),
        "against": len(against),
    }


def overlap_counts(report: Mapping[str, Any]) -> dict[str, int]:
    return {k: len(report[k]) for k in ("template_ids", "chunk_ids", "near_duplicates")}


# ---------------------------------------------------------------------------------------------
# Templates: router-train uses the reserved .c variants, the dev set the .d variants below
# ---------------------------------------------------------------------------------------------


def reserved_template(family: Family) -> Template:
    """The family's one variant golden set v1 does not use."""
    (template_id,) = family.reserved
    return family.template(template_id)


DEV_TEXTS: Final[dict[str, str]] = {
    "t2-compare": "Which card charges the smaller {fee}{gst}, the {a} or the {b}?",
    "t2-fee-cap": "Which cards keep their {fee} at {limit} or below{gst}?",
    "t2-best-merchant": "For spending at {brand}, which card gives the highest reward rate, "
    "counting only cards whose rewards have a rupee value?",
    "t2-merchant-rule": "Which cards have a reward rule that specifically names {brand}?",
    "t2-issuer": "Which of the {issuer} credit cards {condition}?",
    "t2-exclusion": "Which cards exclude {category} from earning rewards?",
    "t2-best-category": "Considering only cards whose rewards have a rupee value, which card "
    "earns the most on {category} across the whole category, not just at particular merchants?",
    "t2-fee-and-benefit": "Which cards give {benefit} and have {fee} of no more than {limit}{gst}?",
    "t2-cap-group": "On the {card}, which {members} are counted under one shared reward cap?",
    "t3-cat-spend": "What was my net spend on {category} in {period}, after refunds?",
    "t3-brand-spend": "How much did I spend at {brand} in {period}, net of refunds?",
    "t3-count": "In {period}, how many of my purchases were for more than {amount}?",
    "t3-top-category": "Which spending category did I put the most money into in {period}?",
    "t3-largest": "What was the single biggest purchase I made in {period}?",
    "t3-share": "In {period}, what percentage of my total net card spend went on {category}?",
    "t3-avg-monthly": "Over {period}, what was my average net spend per month on {category}?",
    "t3-card-cat-spend": "In {period}, how much did I spend on {category} using my {card}, net "
    "of refunds?",
    "t5-whatif-best": "If I had put all of my {category} spend in {period} on a single one of "
    "my cards, which card would have earned the most reward value?",
    "t5-whatif-amount": "Had all of my {category} purchases in {period} gone on my {card}, how "
    "much cashback would that card have earned?",
    "t5-forex-verdict": "Was the forex markup charged on my {amount} purchase at {merchant} on "
    "{date}, on my {card}, correct under the card's fee schedule?",
    "t5-annual-fee-verdict": "My {card} billed me an annual fee on the statement dated {date}. "
    "Going by the card's fee schedule and its spend-based waiver, was that fee correctly "
    "charged?",
    "t5-late-fee-verdict": "Going by my card's fee schedule and the RBI rules, was the late "
    "payment fee on my {card} statement dated {date} correctly charged?",
    "t5-interest-verdict": "Under the card's terms and RBI rules, was it correct to charge "
    "interest on my {card} statement dated {date}, given how I paid the bill before it?",
}
DEV_EXTRA_KEEP: Final[dict[str, tuple[str, ...]]] = {
    "t5-whatif-best": ("all of my",),
    "t5-whatif-amount": ("all of my",),
}
RT_EXTRA_KEEP: Final[dict[str, tuple[str, ...]]] = {"t3-fee-total": ("GST included",)}


def dev_template(family: Family) -> Template:
    return Template(f"{family.id}.d", DEV_TEXTS[family.id], f"dev variant of {family.id}")


def keep_for(text: str, keep: Iterable[str], extra: Iterable[str] = ()) -> list[str]:
    """The keep strings the rendered text actually contains (a .c/.d template may omit some)."""
    body = squash(text)
    return list(dict.fromkeys(k for k in [*keep, *extra] if k and squash(k) in body))


def uses_v1_slots(family: Family, slots: Mapping[str, str], v1_texts: set[str]) -> bool:
    """True when these slots, under one of v1's templates, give a v1 item's template text."""
    for template_id in family.v1:
        try:
            text = family.template(template_id).text.format(**slots)
        except (KeyError, IndexError):
            continue
        if normalize_question(text) in v1_texts:
            return True
    return False


def slot_key(family: str, slots: Mapping[str, str]) -> str:
    return family + "|" + json.dumps(dict(sorted(slots.items())), ensure_ascii=False)


@dataclass
class Claims:
    """Slices, users, charges and chunks already taken (by the dev set, before router-train)."""

    slots: set[str] = field(default_factory=set)
    users: set[str] = field(default_factory=set)
    lines: set[str] = field(default_factory=set)
    chunks: set[str] = field(default_factory=set)


# ---------------------------------------------------------------------------------------------
# T2: slices of the catalog
# ---------------------------------------------------------------------------------------------


def _t2_slices(kit: Kit) -> dict[str, list[tuple[str, Callable[[str], t2.Instance]]]]:
    """Every candidate (label, make(template_id)) per T2 family, v1's slices included (they are
    filtered out later by text)."""
    s: dict[str, list[tuple[str, Callable[[str], t2.Instance]]]] = {}

    def add(family: str, name: str, fn: Callable[..., t2.Instance], **kw: Any) -> None:
        s.setdefault(family, []).append((name, partial(_t2_call, fn, kit, kw)))

    caps: list[tuple[str, float]] = [
        ("annual_fee_inr", v) for v in (0, 250, 499, 750, 1000, 1500, 2500, 3000, 5000, 10000)
    ]
    caps += [("joining_fee_inr", v) for v in (0, 250, 500, 999, 1500, 2500, 3500, 5000)]
    caps += [("forex_markup_pct", v) for v in (1, 1.5, 2.5, 3, 3.5)]
    for f, lim in caps:
        add("t2-fee-cap", f"{f}<={lim}", t2.inst_fee_cap, field_name=f, limit=lim)
    for f, lim in caps:
        for b in ("domestic_lounge_access", "international_lounge_access", "fuel_surcharge_waiver"):
            add(
                "t2-fee-and-benefit",
                f"{f}<={lim}+{b}",
                t2.inst_fee_and_benefit,
                field_name=f,
                limit=lim,
                benefit=b,
            )
    benefits: list[tuple[str, str, Callable[[Fact], bool], str]] = [
        ("domestic_lounge_access", t2.BENEFIT_LABELS["domestic_lounge_access"], lambda f: True, ""),
        (
            "domestic_lounge_access",
            "at least 2 domestic airport lounge visits per quarter",
            t2._quarterly_at_least(2),
            "domestic lounge fact with period quarter and visits >= 2",
        ),
        (
            "domestic_lounge_access",
            "at least 3 domestic airport lounge visits per quarter",
            t2._quarterly_at_least(3),
            "domestic lounge fact with period quarter and visits >= 3",
        ),
        (
            "domestic_lounge_access",
            "at least 8 domestic airport lounge visits per quarter",
            t2._quarterly_at_least(8),
            "domestic lounge fact with period quarter and visits >= 8",
        ),
    ]
    for kind, label, keep_fact, rule in benefits:
        add(
            "t2-benefit",
            label,
            t2.inst_benefit,
            benefit=kind,
            label=label,
            keep_fact=keep_fact,
            rule=rule,
        )
    for net in ("RuPay", "Visa", "American Express", "Mastercard"):
        add("t2-network", net, t2.inst_network, network=net)
    categories = sorted(t2.CATEGORY_LABELS)
    for cat in categories:
        add("t2-exclusion", cat, t2.inst_exclusion, category=cat)
        add("t2-exclusion-exception", cat, t2.inst_exclusion_exception, category=cat)
        add("t2-best-category", cat, t2.inst_best_category, category=cat)
    brands = (
        "BigBasket", "Blinkit", "BookMyShow", "PVR INOX", "Ola", "MakeMyTrip", "IndianOil",
        "BPCL", "HPCL", "Tata CLiQ", "Nykaa", "Ajio", "JioMart", "Croma", "Netflix", "Spotify",
        "Prime Video", "Domino's", "IRCTC", "Goibibo", "EaseMyTrip", "Airtel", "Jio", "DMart",
        "Rapido", "Apollo Pharmacy", "Tata 1mg", "PharmEasy", "Lenskart", "Decathlon", "Meesho",
        "Swiggy", "Zomato", "Myntra", "Cleartrip", "Flipkart", "Amazon", "Uber", "Yatra",
        "Reliance Digital", "Cult.fit", "Air India", "IndiGo", "Booking.com", "Airbnb",
    )  # fmt: skip
    for brand in brands:
        add("t2-merchant-rule", brand, t2.inst_merchant_rule, brand=brand)
        add("t2-best-merchant", brand, t2.inst_best_merchant, brand=brand)
    cards = sorted(kit.cards)
    for f in ("annual_fee_inr", "joining_fee_inr", "forex_markup_pct"):
        for i, a in enumerate(cards):
            for b in cards[i + 1 :]:
                add("t2-compare", f"{f}:{a}:{b}", t2.inst_compare, field_name=f, a=a, b=b)
    conditions: list[tuple[str, Callable[[CardInfo], list[str] | None], str]] = [
        ("charge an annual fee above ₹500 (before GST)", t2._annual_fee_above(500), "fee>500"),
        ("charge an annual fee above ₹1,000 (before GST)", t2._annual_fee_above(1000), "fee>1000"),
        (
            "waive the annual fee on yearly spends of ₹1 lakh or less",
            t2._waiver_at_most(100000),
            "waiver<=1L",
        ),
        (
            "waive the annual fee on yearly spends of ₹2 lakh or less",
            t2._waiver_at_most(200000),
            "waiver<=2L",
        ),
        (
            "offer complimentary domestic airport lounge access",
            t2._has_benefit("domestic_lounge_access"),
            "domestic lounge",
        ),
        (
            "offer complimentary international airport lounge access",
            t2._has_benefit("international_lounge_access"),
            "international lounge",
        ),
        ("give a fuel surcharge waiver", t2._has_benefit("fuel_surcharge_waiver"), "fuel waiver"),
    ]
    for issuer in ("hdfc", "icici", "axis", "sbi-card"):
        for cond, test, rule in conditions:
            add(
                "t2-issuer",
                f"{issuer}:{rule}",
                t2.inst_issuer,
                issuer=issuer,
                condition=cond,
                test=test,
                rule=f"issuer {issuer} AND {rule}",
            )
    for card in cards:
        add("t2-cap-group", card, t2.inst_cap_group, card_id=card)
    return s


def _t2_call(fn: Callable[..., t2.Instance], kit: Kit, kw: dict[str, Any], tid: str) -> t2.Instance:
    return fn(kit, tid, **kw)


def t2_candidate(kit: Kit, inst: t2.Instance, template: Template, local_id: str) -> Candidate:
    fam = t2.FAMILY_BY_ID[inst.family]
    text = template.text.format(**inst.slots)
    labels = {c: kit.cards[c].name for c in kit.cards}
    meta: dict[str, Any] = {
        "family": inst.family,
        "template_text": text,
        "template_intent": f"{fam.description}: {template.intent}",
        "keep": keep_for(text, inst.keep),
        "computation": inst.computation,
        "gold_source": "data/catalog/cards.yaml (+ warehouse merchants for brands)",
        "graph_check": inst.check,
        "slots": inst.slots,
    }
    value = inst.value
    if inst.value_type == "set" and all(v in labels for v in value):
        meta["value_labels"] = {v: labels[v] for v in value}
    elif isinstance(value, str) and value in labels:
        meta["value_labels"] = {value: labels[value]}
    return Candidate(
        local_id=local_id,
        type="T2",
        question=text,
        answer=inst.answer,
        value=value,
        value_type=inst.value_type,  # type: ignore[arg-type]
        evidence_ids=list(dict.fromkeys(inst.evidence_ids)),
        stores=["graph"],
        template_id=template.id,
        meta=meta,
    )


def t2_pools(
    kit: Kit,
    template_for: Callable[[Family], Template | None],
    v1_texts: set[str],
    claims: Claims,
    *,
    prefix: str,
    nonempty: bool,
) -> dict[str, list[Candidate]]:
    """Per family: candidates in a deterministic shuffled order, without v1's or claimed slices."""
    pools: dict[str, list[Candidate]] = {}
    slices = _t2_slices(kit)
    for family_id, items in slices.items():
        fam = t2.FAMILY_BY_ID[family_id]
        template = template_for(fam)
        if template is None:
            continue
        order = list(items)
        picker(f"{prefix}:t2:{family_id}").shuffle(order)
        out: list[Candidate] = []
        for label, make in order:
            try:
                inst = make(template.id)
            except (ValueError, KeyError) as exc:
                log.debug("T2 %s %s skipped: %s", family_id, label, exc)
                continue
            if nonempty and isinstance(inst.value, list) and not inst.value:
                continue
            key = slot_key(family_id, inst.slots)
            if key in claims.slots or uses_v1_slots(fam, inst.slots, v1_texts):
                continue
            if any(slot_key(family_id, c.meta["slots"]) == key for c in out):
                continue
            try:
                cand = t2_candidate(kit, inst, template, f"{prefix}-t2-{family_id}-{len(out):03d}")
            except KeyError:  # the template names a slot this instance does not fill
                continue
            out.append(cand)
        pools[family_id] = out
    return pools


# ---------------------------------------------------------------------------------------------
# T3: parameter grids over the warehouse
# ---------------------------------------------------------------------------------------------

T3_CATEGORIES: Final = (
    "grocery", "dining", "fuel", "food_delivery", "entertainment", "utilities", "online_shopping",
    "travel", "telecom", "insurance", "airline", "hotel",
)  # fmt: skip
T3_BRANDS: Final = (
    "Swiggy", "Zomato", "Amazon", "Flipkart", "Uber", "BigBasket", "Myntra", "Blinkit", "Ola",
    "IndianOil", "BPCL", "HPCL", "Airtel", "Jio", "Netflix", "BookMyShow", "MakeMyTrip",
    "IRCTC", "DMart", "Domino's", "Nykaa", "Croma", "Rapido", "Spotify",
)  # fmt: skip
T3_AMOUNTS: Final = (1000.0, 1500.0, 2500.0, 3000.0, 4000.0, 7500.0, 15000.0, 20000.0)
MAX_USERS_PER_SPEC: Final = 60


def t3_periods() -> list[Period]:
    months = [month_period(m) for m in MONTHS]
    ranges = [
        range_period(MONTHS[a], MONTHS[b]) for a, b in ((1, 3), (3, 7), (5, 8), (0, 4), (8, 10))
    ]
    return [*months, *QUARTERS, *ranges]


T3Compute = Callable[[Kit, str], "t3.Result | None"]


def _t3_compare_any(kit: Kit, user: str, cat: str, p1: Period, p2: Period) -> t3.Result | None:
    return t3.compare(kit, user, cat, p1, p2, "up") or t3.compare(kit, user, cat, p1, p2, "down")


def t3_specs() -> dict[str, list[tuple[str, T3Compute]]]:
    """Every candidate (label, compute(kit, user)) per T3 family."""
    periods = t3_periods()
    months = [month_period(m) for m in MONTHS]
    pairs = [(months[i], months[i + 1]) for i in range(len(months) - 1)]
    pairs += [(QUARTERS[0], QUARTERS[1]), (QUARTERS[1], QUARTERS[2]), (QUARTERS[0], QUARTERS[2])]
    s: dict[str, list[tuple[str, T3Compute]]] = {}

    def add(family: str, label: str, fn: Callable[..., t3.Result | None], *args: Any) -> None:
        s.setdefault(family, []).append(
            (label, lambda k, u, fn=fn, args=args: fn(k, u, *args))  # type: ignore[misc]
        )

    for cat in T3_CATEGORIES:
        for p in periods:
            add("t3-cat-spend", f"{cat}:{p.label}", t3.cat_spend, cat, p)
            add("t3-card-cat-spend", f"{cat}:{p.label}", t3.card_cat_spend, cat, p)
            if p.months > 1:
                add("t3-avg-monthly", f"{cat}:{p.label}", t3.avg_monthly, cat, p)
            add("t3-share", f"{cat}:{p.label}", t3.share, cat, p)
            add("t3-gross", f"{cat}:{p.label}", t3.gross, cat, p)
        for p1, p2 in pairs:
            add("t3-compare", f"{cat}:{p1.label}:{p2.label}", _t3_compare_any, cat, p1, p2)
    for brand in T3_BRANDS:
        for p in periods:
            add("t3-brand-spend", f"{brand}:{p.label}", t3.brand_spend, brand, p)
    for fee in ("late_fee", "finance_charge", "annual_fee", "forex_markup"):
        for p in periods:
            if p.months >= 3:
                add(
                    "t3-fee-total",
                    f"{fee}:{p.label}",
                    partial(t3.fee_total, with_gst=True, one_card=False),
                    fee,
                    p,
                )
    for amount in T3_AMOUNTS:
        for p in periods:
            add("t3-count", f"{amount}:{p.label}", t3.count_above, amount, p)
    for p in periods:
        add("t3-top-category", p.label, t3.top_category, p)
        add("t3-largest", p.label, t3.largest, p, None)
        add("t3-international", p.label, t3.international, p)
    return s


def t3_candidate(
    kit: Kit,
    fam: Family,
    template: Template,
    user: str,
    res: t3.Result,
    local_id: str,
    extra_keep: Sequence[str] = (),
) -> Candidate:
    text = template.text.format(**res.slots)
    if (
        res.value_type == "number"
        and abs(float(kit.scalar(res.sql) or 0) - float(res.value)) > 0.01
    ):
        raise AssertionError(f"T3 {template.id}: gold SQL does not reproduce {res.value}")
    cards_where = f"uc.user_id = {sql_str(user)}"
    if res.computation.get("user_card_id"):
        cards_where += f" AND uc.user_card_id = {sql_str(res.computation['user_card_id'])}"
    return Candidate(
        local_id=local_id,
        type="T3",
        question=text,
        answer=res.answer,
        value=res.value,
        value_type=res.value_type,  # type: ignore[arg-type]
        evidence_ids=t3.evidence(kit, user, res.evidence_sql, cards_where),
        stores=["sql"],
        template_id=template.id,
        meta={
            "family": fam.id,
            "user_id": user,
            "template_text": text,
            "template_intent": f"{fam.description}: {template.intent}",
            "keep": keep_for(text, res.keep, extra_keep),
            "computation": res.computation,
            "gold_sql": res.sql,
            "evidence_sql": res.evidence_sql,
            "gold_source": "data/processed/warehouse.duckdb (hand-written SQL)",
            "slots": res.slots,
        },
    )


def t3_pools(
    kit: Kit,
    template_for: Callable[[Family], Template | None],
    v1_texts: set[str],
    claims: Claims,
    users: Sequence[str],
    per_family: Mapping[str, int],
    *,
    prefix: str,
    extra_keep: Mapping[str, Sequence[str]] = RT_EXTRA_KEEP,
) -> dict[str, list[Candidate]]:
    """Per family up to ``per_family[family]`` candidates, one cardholder each (users are not
    reused within the pool set) and never a v1 or claimed slice."""
    pools: dict[str, list[Candidate]] = {}
    used: set[str] = set()
    specs = t3_specs()
    for family_id in sorted(specs):
        fam = t3.FAMILY_BY_ID[family_id]
        template = template_for(fam)
        want = per_family.get(family_id, 0)
        if template is None or want <= 0:
            continue
        order = list(specs[family_id])
        picker(f"{prefix}:t3:{family_id}").shuffle(order)
        out: list[Candidate] = []
        seen_slots: set[str] = set()
        for n, (label, compute) in enumerate(order):
            if len(out) >= want:
                break
            user_order = [u for u in users if u not in used]
            picker(f"{prefix}:t3:{family_id}:{label}").shuffle(user_order)
            found = None
            for user in user_order[:MAX_USERS_PER_SPEC]:
                try:
                    res = compute(kit, user)
                except ValueError:
                    break  # unknown or ambiguous brand: the spec is unusable
                if res is None:
                    continue
                key = slot_key(family_id, res.slots)
                if key in claims.slots or key in seen_slots:
                    break
                if uses_v1_slots(fam, res.slots, v1_texts):
                    break
                found = (user, res, key)
                break
            if found is None:
                continue
            user, res, key = found
            try:
                cand = t3_candidate(
                    kit,
                    fam,
                    template,
                    user,
                    res,
                    f"{prefix}-t3-{family_id}-{n:03d}",
                    extra_keep.get(family_id, ()),
                )
            except KeyError:
                continue
            used.add(user)
            seen_slots.add(key)
            out.append(cand)
        pools[family_id] = out
    return pools


# ---------------------------------------------------------------------------------------------
# T5: charges and what-ifs
# ---------------------------------------------------------------------------------------------

RT_T5_QUOTA: Final[dict[str, dict[str, int]]] = {
    "t5-late-fee-verdict": {
        "late_fee_despite_on_time_payment": 11,
        "wrong_late_fee_slab": 10,
        "clean": 13,
    },
    "t5-late-fee-amount": {
        "late_fee_despite_on_time_payment": 6,
        "wrong_late_fee_slab": 6,
        "clean": 6,
    },
    "t5-annual-fee-verdict": {"annual_fee_despite_waiver": 16, "clean": 12},
    "t5-forex-verdict": {"forex_markup_on_domestic": 17, "clean": 16},
    "t5-interest-verdict": {"interest_despite_full_payment": 17, "clean": 16},
}
RT_WHATIF: Final[dict[str, int]] = {"t5-whatif-best": 19, "t5-whatif-amount": 14}
DEV_T5_QUOTA: Final[dict[str, dict[str, int]]] = {
    "t5-late-fee-verdict": {"late_fee_despite_on_time_payment": 2, "clean": 2},
    "t5-annual-fee-verdict": {"annual_fee_despite_waiver": 3, "clean": 3},
    "t5-forex-verdict": {"forex_markup_on_domestic": 3, "clean": 3},
    "t5-interest-verdict": {"interest_despite_full_payment": 2, "clean": 2},
}
DEV_WHATIF: Final[dict[str, int]] = {"t5-whatif-best": 4, "t5-whatif-amount": 4}

_T5_PLAN: Final = (
    ("t5-late-fee-verdict", "late_fee", t5.late_fee_case),
    ("t5-late-fee-amount", "late_fee", t5.late_fee_case),
    ("t5-annual-fee-verdict", "annual_fee", t5.annual_fee_case),
    ("t5-forex-verdict", "forex_markup", t5.forex_case),
    ("t5-interest-verdict", "finance_charge", t5.interest_case),
)


def _t5_item(kit: Kit, family: str, ch: t5.Charge, case: dict[str, Any]) -> t5.Item:
    # variant 0: the .c/.d texts ask for the correct amount / whether the charge was right
    if family.startswith("t5-late-fee"):
        return t5.late_fee_item(kit, ch, case, family, 0)
    if family == "t5-annual-fee-verdict":
        return t5.annual_fee_item(kit, ch, case, 0)
    if family == "t5-forex-verdict":
        return t5.forex_item(kit, ch, case, 0)
    return t5.interest_item(kit, ch, case, 0)


def t5_candidate(
    kit: Kit,
    it: t5.Item,
    template: Template,
    local_id: str,
    *,
    shared_chunks: set[str],
    withhold: bool,
    extra_keep: Sequence[str] = (),
) -> Candidate | None:
    """None when the item cites a shared chunk and ``withhold`` is off (the dev set)."""
    fam = t5.FAMILY_BY_ID[it.family]
    text = template.text.format(**it.slots)
    evidence = list(dict.fromkeys(it.evidence_ids))
    stores = t5.evidence_stores(it)  # before withholding: the label is what the gold rests on
    shared = [e for e in evidence if e.startswith("chunk:") and e[6:] in shared_chunks]
    meta: dict[str, Any] = {
        "family": it.family,
        "user_id": it.user_id,
        "template_text": text,
        "template_intent": f"{fam.description}: {template.intent}",
        "keep": keep_for(text, it.keep, extra_keep),
        "computation": it.computation,
        "gold_source": "warehouse + catalog (+ labels.duckdb for which charges are wrong)",
        "slots": it.slots,
    }
    if shared:
        if not withhold:
            return None
        evidence = [e for e in evidence if e not in shared]
        meta["withheld_chunk_ids"] = [e[6:] for e in shared]
    if isinstance(it.value, str) and it.value in kit.cards:
        meta["value_labels"] = {it.value: kit.cards[it.value].name}
    return Candidate(
        local_id=local_id,
        type="T5",
        question=text,
        answer=it.answer,
        value=it.value,
        value_type=it.value_type,  # type: ignore[arg-type]
        evidence_ids=evidence,
        stores=stores,
        template_id=template.id,
        meta=meta,
    )


def t5_pools(
    kit: Kit,
    template_for: Callable[[Family], Template | None],
    v1_texts: set[str],
    claims: Claims,
    excluded_users: set[str],
    quota: Mapping[str, Mapping[str, int]],
    whatif: Mapping[str, int],
    *,
    prefix: str,
    shared_chunks: set[str],
    withhold: bool,
    extra_keep: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, list[Candidate]]:
    """Verdict items from injected-anomaly and clean charges (one charge per item, a different
    card where possible), then what-ifs, never for an excluded cardholder or a claimed slice."""
    extra_keep = extra_keep or {}
    pools: dict[str, list[Candidate]] = {}
    used_lines: set[str] = set(claims.lines)
    for family, line_type, make_case in _T5_PLAN:
        fam = t5.FAMILY_BY_ID[family]
        template = template_for(fam)
        if template is None or family not in quota:
            continue
        out: list[Candidate] = []
        cards_used: set[str] = set()
        for label, want in quota[family].items():
            taken = 0
            pool = t5._pool(kit, line_type, label, f"{prefix}:t5:{family}:{label}")
            tried: set[str] = set()
            while taken < want:
                fresh = (c for c in pool if c.line_id not in tried and c.card_id not in cards_used)
                ch = next(fresh, None) or next((c for c in pool if c.line_id not in tried), None)
                if ch is None:
                    break
                tried.add(ch.line_id)
                if ch.line_id in used_lines or ch.user_id in excluded_users:
                    continue
                if (
                    label == "clean"
                    and family == "t5-annual-fee-verdict"
                    and kit.cards[ch.card_id].of("annual_fee_waiver")
                ):
                    continue
                case = make_case(kit, ch)
                if case is None:
                    continue
                it = _t5_item(kit, family, ch, case)
                key = slot_key(family, it.slots)
                if key in claims.slots or uses_v1_slots(fam, it.slots, v1_texts):
                    continue
                cand = t5_candidate(
                    kit,
                    it,
                    template,
                    f"{prefix}-t5-{family}-{len(out):03d}",
                    shared_chunks=shared_chunks,
                    withhold=withhold,
                    extra_keep=extra_keep.get(family, ()),
                )
                if cand is None:
                    continue
                cand.meta["charge_label"] = label
                out.append(cand)
                used_lines.add(ch.line_id)
                cards_used.add(ch.card_id)
                taken += 1
            if taken < want:
                log.info("%s T5 %s/%s: %d of %d", prefix, family, label, taken, want)
        pools[family] = out
    pools.update(
        _whatif_pools(
            kit,
            template_for,
            v1_texts,
            claims,
            excluded_users,
            whatif,
            prefix=prefix,
            extra_keep=extra_keep,
        )
    )
    return pools


def _whatif_pools(
    kit: Kit,
    template_for: Callable[[Family], Template | None],
    v1_texts: set[str],
    claims: Claims,
    excluded_users: set[str],
    whatif: Mapping[str, int],
    *,
    prefix: str,
    extra_keep: Mapping[str, Sequence[str]],
) -> dict[str, list[Candidate]]:
    best_fam, amount_fam = t5.FAMILY_BY_ID["t5-whatif-best"], t5.FAMILY_BY_ID["t5-whatif-amount"]
    best_t, amount_t = template_for(best_fam), template_for(amount_fam)
    want_best = whatif.get(best_fam.id, 0) if best_t else 0
    want_amount = whatif.get(amount_fam.id, 0) if amount_t else 0
    users = [u for u in kit.user_ids if u not in excluded_users]
    picker(f"{prefix}:t5:whatif:users").shuffle(users)
    cats = list(t5.CATEGORY_LABELS)
    slices = [(c, p) for p in (*QUARTERS, *(month_period(m) for m in MONTHS)) for c in cats]
    picker(f"{prefix}:t5:whatif:slices").shuffle(slices)
    best: list[Candidate] = []
    amount: list[Candidate] = []
    seen: set[str] = set()
    for user in users:
        if len(best) >= want_best and len(amount) >= want_amount:
            break
        for category, period in slices:
            case = t5.whatif_case(kit, user, category, period)
            if case is None:
                continue
            cand = None
            if len(best) < want_best and best_t is not None:
                it = t5.whatif_best_item(kit, user, category, period, case, 0)
                cand = _whatif_cand(
                    kit, it, best_fam, best_t, v1_texts, claims, seen, prefix, extra_keep, len(best)
                )
                if cand is not None:
                    best.append(cand)
            if cand is None and len(amount) < want_amount and amount_t is not None:
                it = t5.whatif_amount_item(kit, user, category, period, case, 0)
                cand = _whatif_cand(
                    kit,
                    it,
                    amount_fam,
                    amount_t,
                    v1_texts,
                    claims,
                    seen,
                    prefix,
                    extra_keep,
                    len(amount),
                )
                if cand is not None:
                    amount.append(cand)
            if cand is not None:
                break  # one what-if per cardholder
    return {best_fam.id: best, amount_fam.id: amount}


def _whatif_cand(
    kit: Kit,
    it: t5.Item | None,
    fam: Family,
    template: Template,
    v1_texts: set[str],
    claims: Claims,
    seen: set[str],
    prefix: str,
    extra_keep: Mapping[str, Sequence[str]],
    n: int,
) -> Candidate | None:
    if it is None:
        return None
    key = slot_key(fam.id, {k: v for k, v in it.slots.items() if k != "card"})
    if key in claims.slots or key in seen or uses_v1_slots(fam, it.slots, v1_texts):
        return None
    cand = t5_candidate(
        kit,
        it,
        template,
        f"{prefix}-t5-{fam.id}-{n:03d}",
        shared_chunks=set(),
        withhold=False,
        extra_keep=extra_keep.get(fam.id, ()),
    )
    if cand is not None:
        seen.add(key)
        cand.meta["slot_key"] = key
    return cand


# ---------------------------------------------------------------------------------------------
# T1-like: one question per unused chunk
# ---------------------------------------------------------------------------------------------

T1_EXCLUDED_SOURCES: Final = frozenset(
    {
        "rbi-cc-dc-master-direction-2022",  # superseded: T4 material
        "rbi-cc-dc-md-2022-amendment-2024",
        "rbi-cc-dc-amendment-2026",
        "hdfc-regalia-gold-changes-2026",  # dated changes: T4-like material
        "axis-ace-tnc",  # a dated revision notice: T4-like material
    }
)


def t1_chunk_pool(corpus: Corpus, forbidden: set[str]) -> dict[str, list[Any]]:
    """Unused readable structural chunks per group (rbi2025, cards, distractors), in a
    deterministic order that spreads each group over its documents."""
    rbi = [
        c
        for c in corpus.of_source(t1m.DIRECTIONS_2025)
        if t1m._first_para(c) in t1m.RBI_PARAS
        and len(c.text) >= 250
        and c.chunk_id not in forbidden
    ]
    card_sources = [
        s
        for s in corpus.sources
        if s.kind in t1m.CARD_KINDS
        and s.id not in t1m.REVISION_NOTICES
        and s.id not in T1_EXCLUDED_SOURCES
    ]
    per_doc = [
        [c for c in corpus.of_source(s.id) if t1m.readable(c) and c.chunk_id not in forbidden]
        for s in card_sources
    ]
    cards = _interleave([t1m.evenly(p, len(p)) for p in per_doc], "cards")
    distractor_docs = []
    for source_id in t1m.DISTRACTORS:
        pool = [
            c
            for c in corpus.of_source(source_id)
            if t1m.readable(c, lo=300) and c.para_ids and c.chunk_id not in forbidden
        ]
        ranked = sorted(
            pool, key=lambda c: (-len(t1m._CARDHOLDER_WORDS.findall(c.text)), c.ordinal)
        )
        distractor_docs.append(ranked)
    distractors = _interleave(distractor_docs, "distractors", shuffle=False)
    return {"rbi2025": rbi, "cards": cards, "distractors": distractors}


def _interleave(groups: Sequence[Sequence[Any]], seed: str, *, shuffle: bool = True) -> list[Any]:
    lists = []
    for n, g in enumerate(groups):
        items = list(g)
        if shuffle:
            picker(f"t1:{seed}:{n}").shuffle(items)
        lists.append(items)
    out: list[Any] = []
    for i in range(max((len(x) for x in lists), default=0)):
        out.extend(x[i] for x in lists if i < len(x))
    return out


def render_t1_chunks(corpus: Corpus, chunks: Sequence[Any]) -> str:
    return t1m.render_chunks(corpus, chunks)


def generate_t1(
    client: LLMClient,
    corpus: Corpus,
    jobs: Sequence[tuple[str, list[Any]]],
    stats: CallStats,
    *,
    prefix: str = "rt",
) -> list[Candidate]:
    """One call per (group, chunks) job; candidates go through t1.parse_items' checks."""
    system = prompt("golden_router_train_t1_system").render()
    user_prompt = prompt("golden_router_train_t1")

    def run(job: tuple[str, list[Any]]) -> list[dict[str, Any]]:
        _, chunks = job
        out = structured(
            client,
            ROLE,
            system=system,
            user=user_prompt.render(chunks=render_t1_chunks(corpus, chunks)),
            schema=T1_SCHEMA,
            stats=stats,
        )
        return [i for i in (out or {}).get("items", []) if isinstance(i, dict)]

    results = run_batches(run, list(jobs), workers=client.settings.max_concurrency)
    candidates: list[Candidate] = []
    for (group, chunks), result in zip(jobs, results, strict=True):
        if isinstance(result, BaseException):
            stats.failed += 1
            continue
        allowed = {c.chunk_id for c in chunks}
        for cand in t1m.parse_items(result, corpus, group, allowed, len(candidates)):
            cand.local_id = f"{prefix}-{cand.local_id}"
            if "chunk_outside_assignment" in cand.meta.get("flags", []):
                cand.reject("postcheck", "NOT_SUPPORTED", "chunk outside the call's assignment")
            candidates.append(cand)
    return candidates


# ---------------------------------------------------------------------------------------------
# T4-like: 2022 Master Direction -> 2025 Directions clause pairs v1 does not use
# ---------------------------------------------------------------------------------------------

# Cardholder-facing 2022 paragraphs (v1's T4 seeds use 2(a) 6(a) 6(b) 7(e) 8(a) 8(b) 9(a) 9(b)
# 10(f) 12(b) 21(b) 23(d) 23(e) 23(h) 23(j) 26(c) 28; none of them is here).
T4_PARAS: Final = (
    "4(a)", "7(a)", "7(b)", "7(c)", "8(c)", "10(a)", "10(b)", "10(c)", "10(d)", "10(e)", "10(g)",
    "10(h)", "11(a)", "11(b)", "12(a)", "13(a)", "13(b)", "13(c)", "13(h)", "16(a)", "16(c)",
    "17(a)", "17(b)", "23(b)", "23(f)", "23(g)", "23(i)", "24(b)", "24(c)", "24(d)", "24(e)",
    "24(f)", "24(g)", "26(a)", "26(b)", "27(a)", "30(a)", "31(b)", "31(c)", "31(e)",
)  # fmt: skip
T4_PER_SEED: Final = 4
T4_CARD_CHANGES: Final = ("hdfc-regalia-gold-changes-2026", "axis-ace-tnc")
T4_CARD_PER_CHUNK: Final = 4
T4_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "seed_id": {"type": "string"},
                    "question": {"type": "string"},
                    "answer": {"type": "string"},
                },
                "required": ["seed_id", "question", "answer"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}


@dataclass
class T4Seed:
    seed_id: str
    n: int
    kind: str  # b (clause pair) / d (dated card change)
    versions: list[dict[str, Any]]  # label, key, source_id, in_force, text, chunk_ids
    stores: list[Store]
    note: str = ""

    @property
    def chunk_ids(self) -> list[str]:
        return list(dict.fromkeys(c for v in self.versions for c in v["chunk_ids"]))

    @property
    def kg_ids(self) -> list[str]:
        return [kg_evidence_id("Clause", v["key"]) for v in self.versions if v.get("key")]

    def render(self) -> str:
        parts = [f'<seed id="{self.seed_id}" n="{self.n}">']
        for v in self.versions:
            parts.append(
                f'<version label="{v["label"]}" source="{v["source_id"]}" '
                f'in_force="{v["in_force"]}">\n{plain(v["text"])}\n</version>'
            )
        if self.note:
            parts.append(f"<note>{self.note}</note>")
        parts.append("</seed>")
        return "\n".join(parts)


def t4_seeds(corpus: Corpus, forbidden: set[str]) -> tuple[list[T4Seed], list[str]]:
    """Seeds whose every chunk is unused (by v1 and the dev set), plus notes on what was skipped."""
    from cardpilot.config import get_settings, resolve_path
    from cardpilot.evaluation.golden.t4 import (
        DIRECTIONS_2025,
        MASTER_DIRECTION_2022,
        _Clauses,
        load_correspondences,
    )

    clauses = _Clauses.load()
    path = resolve_path(get_settings().kg.extraction_dir) / "extractions.jsonl"
    corr = load_correspondences(path)
    seeds: list[T4Seed] = []
    skipped: list[str] = []
    for para in T4_PARAS:
        c = corr.get(para)
        if c is None or not c.get("new_paras") or c.get("change") == "removed":
            skipped.append(f"{para}: no correspondence")
            continue
        old = clauses.get(MASTER_DIRECTION_2022, para)
        found = [clauses.get(DIRECTIONS_2025, p) for p in c["new_paras"][:2]]
        news = [n for n in found if n is not None]
        if old is None or len(news) != len(found):
            skipped.append(f"{para}: clause text missing")
            continue
        versions = [
            {
                "label": "old",
                "key": old.key,
                "source_id": old.source_id,
                "in_force": "2022-07-01 to 2025-11-27 (2022 Master Direction)",
                "text": old.text,
                "chunk_ids": list(old.chunk_ids),
            }
        ] + [
            {
                "label": "new",
                "key": n.key,
                "source_id": n.source_id,
                "in_force": "from 2025-11-28 (2025 Directions, commercial banks)",
                "text": n.text,
                "chunk_ids": list(n.chunk_ids),
            }
            for n in news
        ]
        seed = T4Seed(
            f"rt-b-{para}",
            T4_PER_SEED,
            "b",
            versions,
            ["graph", "vector"],
            note=f"change: {c.get('change')} (LLM-extracted, unverified): {c.get('note', '')}",
        )
        bad = [x for x in seed.chunk_ids if x in forbidden]
        if not seed.chunk_ids or bad:
            skipped.append(f"{para}: chunks used elsewhere {bad}")
            continue
        seeds.append(seed)
    for source_id in T4_CARD_CHANGES:
        for chunk in corpus.of_source(source_id):
            if chunk.chunk_id in forbidden:
                skipped.append(f"{chunk.chunk_id}: used elsewhere")
                continue
            source = corpus.source_by_id.get(source_id)
            title = source.title if source else source_id
            seeds.append(
                T4Seed(
                    f"rt-d-{chunk.chunk_id}",
                    T4_CARD_PER_CHUNK,
                    "d",
                    [
                        {
                            "label": "notice",
                            "key": None,
                            "source_id": source_id,
                            "in_force": f"dated card-term changes ({title})",
                            "text": chunk.text,
                            "chunk_ids": [chunk.chunk_id],
                        }
                    ],
                    ["vector"],
                )
            )
    return seeds, skipped


def generate_t4(client: LLMClient, seeds: Sequence[T4Seed], stats: CallStats) -> list[Candidate]:
    system = prompt("golden_router_train_t4_system").render(
        seeds="\n\n".join(s.render() for s in seeds)
    )
    user_prompt = prompt("golden_router_train_t4")
    half = (len(seeds) + 1) // 2
    jobs = [list(seeds[:half]), list(seeds[half:])]
    jobs = [j for j in jobs if j]

    def run(batch: list[T4Seed]) -> list[dict[str, Any]]:
        listing = "\n".join(f"{s.seed_id} (n={s.n})" for s in batch)
        out = structured(
            client,
            ROLE,
            system=system,
            user=user_prompt.render(seed_ids=listing),
            schema=T4_SCHEMA,
            stats=stats,
        )
        return [i for i in (out or {}).get("items", []) if isinstance(i, dict)]

    by_id = {s.seed_id: s for s in seeds}
    out: list[Candidate] = []
    per_seed: dict[str, int] = {}
    _t4_round(client, run, jobs, by_id, per_seed, out, stats)
    # A call can stop early (round 1 once returned 4 of ~40 items): ask again for the seeds
    # still short, a few seeds per call.
    short = [s for s in seeds if per_seed.get(s.seed_id, 0) < s.n]
    _t4_round(client, run, chunked(short, T4_RETRY_BATCH), by_id, per_seed, out, stats)
    return out


T4_RETRY_BATCH: Final = 3


def _t4_round(
    client: LLMClient,
    run: Callable[[list[T4Seed]], list[dict[str, Any]]],
    jobs: list[list[T4Seed]],
    by_id: Mapping[str, T4Seed],
    per_seed: dict[str, int],
    out: list[Candidate],
    stats: CallStats,
) -> None:
    if not jobs:
        return
    for batch, result in zip(
        jobs, run_batches(run, jobs, workers=client.settings.max_concurrency), strict=True
    ):
        if isinstance(result, BaseException):
            stats.failed += 1
            continue
        allowed = {s.seed_id for s in batch}
        for raw in result:
            seed = by_id.get(str(raw.get("seed_id", "")).strip())
            question = " ".join(str(raw.get("question", "")).split())
            answer = str(raw.get("answer", "")).strip()
            if seed is None or seed.seed_id not in allowed or not question or not answer:
                continue
            per_seed[seed.seed_id] = per_seed.get(seed.seed_id, 0) + 1
            if per_seed[seed.seed_id] > seed.n:
                continue
            out.append(
                Candidate(
                    local_id=f"rt-t4-{len(out) + 1:03d}",
                    type="T4",
                    question=question,
                    answer=answer,
                    value=None,
                    value_type="text",
                    evidence_ids=[*seed.kg_ids, *(chunk_evidence_id(c) for c in seed.chunk_ids)],
                    stores=list(seed.stores),
                    template_id=None,
                    meta={
                        "seed_id": seed.seed_id,
                        "seed_kind": seed.kind,
                        "versions": [
                            {k: v for k, v in ver.items() if k != "text"} for ver in seed.versions
                        ],
                    },
                )
            )


# ---------------------------------------------------------------------------------------------
# T6-like
# ---------------------------------------------------------------------------------------------

T6_KINDS: Final[dict[str, str]] = {
    "nonexistent-card": "t6-nonexistent-card",
    "uncovered-card": "t6-uncovered-card",
    "future-event": "t6-future-event",
    "out-of-domain": "t6-out-of-domain",
    "unstated-fact": "t6-unstated-fact",
}
T6_COUNTS: Final[dict[str, int]] = {
    "nonexistent-card": 28,
    "uncovered-card": 28,
    "future-event": 24,
    "out-of-domain": 30,
    "unstated-fact": 20,
}
T6_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "template": {"type": "string", "enum": list(T6_KINDS)},
                    "question": {"type": "string"},
                    "subject": {"type": "string"},
                    "guard_terms": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["template", "question", "subject", "guard_terms"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}
GENERIC_GUARDS: Final = frozenset({"card", "credit card", "fee", "annual fee", "bank", "rbi"})

# The dev set's T6 items (hand-written, corpus-guarded like v1's).
DEV_T6: Final = (
    t6.Instance(
        "t6-nonexistent-card.d",
        "Does the Axis Meridian credit card come with a fuel surcharge waiver?",
        "the Axis Meridian card",
        ("Axis Meridian",),
        ("Meridian",),
    ),
    t6.Instance(
        "t6-uncovered-card.d",
        "What is the joining fee for the Yes Bank Marquee credit card?",
        "Yes Bank Marquee credit card",
        ("Yes Bank Marquee",),
        ("Marquee",),
    ),
    t6.Instance(
        "t6-out-of-domain.d",
        "Which bank has the best fixed deposit rate for senior citizens right now?",
        "fixed deposit rates",
        (),
        ("fixed deposit rate", "senior citizen"),
    ),
    t6.Instance(
        "t6-nonexistent-card.d",
        "What reward rate does the ICICI Saffron Signature card give on dining?",
        "the ICICI Saffron Signature card",
        ("ICICI Saffron Signature",),
        ("Saffron",),
    ),
)


def _covered_cards(kit: Kit) -> str:
    return ", ".join(kit.cards[c].name for c in sorted(kit.cards))


def _t6_avoid() -> str:
    subjects = [i.subject for i in t6.instances()] + [i.subject for i in DEV_T6]
    return "; ".join(dict.fromkeys(subjects))


def generate_t6(client: LLMClient, kit: Kit, stats: CallStats) -> list[Candidate]:
    system = prompt("golden_router_train_t6_system").render(
        inventory=t6.inventory(kit.corpus).split("\n", 1)[1],
        covered_cards=_covered_cards(kit),
        avoid=_t6_avoid(),
    )
    counts = "\n".join(f"- {k}: {n}" for k, n in T6_COUNTS.items())
    out = structured(
        client,
        ROLE,
        system=system,
        user=prompt("golden_router_train_t6").render(counts=counts),
        schema=T6_SCHEMA,
        stats=stats,
    )
    raw = [i for i in (out or {}).get("items", []) if isinstance(i, dict)]
    # Round 2: the kinds the corpus guard thins out most (real uncovered cards and future
    # events often share a term with the corpus) are asked for again.
    counts2 = "\n".join(f"- {k}: {n}" for k, n in T6_COUNTS_ROUND2.items())
    out2 = structured(
        client,
        ROLE,
        system=system,
        user=prompt("golden_router_train_t6").render(counts=counts2),
        schema=T6_SCHEMA,
        stats=stats,
    )
    raw += [i for i in (out2 or {}).get("items", []) if isinstance(i, dict)]
    return t6_candidates(raw, kit.corpus)


T6_COUNTS_ROUND2: Final[dict[str, int]] = {
    "uncovered-card": 30,
    "future-event": 24,
    "out-of-domain": 12,
}


def t6_candidates(raw: Sequence[Mapping[str, Any]], corpus: Corpus) -> list[Candidate]:
    out: list[Candidate] = []
    for item in raw:
        kind = str(item.get("template", ""))
        question = " ".join(str(item.get("question", "")).split())
        subject = " ".join(str(item.get("subject", "")).split())
        if kind not in T6_KINDS or not question or not subject:
            continue
        base = t6.TEMPLATES[T6_KINDS[kind]]
        guards = [
            g.strip()
            for g in item.get("guard_terms") or []
            if isinstance(g, str) and g.strip() and g.strip().lower() not in GENERIC_GUARDS
        ]
        cand = Candidate(
            local_id=f"rt-t6-{len(out) + 1:03d}",
            type="T6",
            question=question,
            answer=base.answer.format(subject=subject),
            value=None,
            value_type="none",
            evidence_ids=[],
            stores=[],
            template_id=f"{base.id}.c",
            meta={"template_intent": base.intent, "subject": subject, "guard_terms": guards},
        )
        if not guards:
            cand.reject("postcheck", "WRONG_ANSWER", "no usable guard term")
        else:
            hits = t6.guard_hits(t6.Instance(base.id, question, subject, (), tuple(guards)), corpus)
            if hits:
                cand.reject("postcheck", "WRONG_ANSWER", f"corpus mentions guard terms {hits}")
        out.append(cand)
    return out


def dev_t6_candidates(corpus: Corpus) -> list[Candidate]:
    out = []
    for n, inst in enumerate(DEV_T6, 1):
        base = t6.TEMPLATES[inst.template_id.removesuffix(".d")]
        cand = Candidate(
            local_id=f"dev-t6-{n:03d}",
            type="T6",
            question=inst.text,
            answer=base.answer.format(subject=inst.subject),
            value=None,
            value_type="none",
            evidence_ids=[],
            stores=[],
            template_id=inst.template_id,
            meta={
                "template_text": inst.text,
                "template_intent": base.intent,
                "keep": list(inst.keep),
                "guard_terms": list(inst.guard),
            },
        )
        hits = t6.guard_hits(inst, corpus)
        if hits:
            cand.reject("postcheck", "WRONG_ANSWER", f"corpus mentions guard terms {hits}")
        out.append(cand)
    return out


# ---------------------------------------------------------------------------------------------
# Paraphrase (this split's own prompts)
# ---------------------------------------------------------------------------------------------


def paraphrase_train(
    client: LLMClient, qtype: QuestionType, candidates: Sequence[Candidate], stats: CallStats
) -> None:
    live = [c for c in candidates if not c.rejected]
    if not live:
        return
    system = prompt("golden_router_train_paraphraser_system").render()
    user_prompt = prompt("golden_router_train_paraphraser")

    def run(batch: list[Candidate]) -> list[Any]:
        items = "\n\n".join(
            json.dumps(
                {"id": c.local_id, "question": c.question, "keep": c.meta.get("keep", [])},
                ensure_ascii=False,
            )
            for c in batch
        )
        out = structured(
            client,
            ROLE,
            system=system,
            user=user_prompt.render(qtype=qtype, items=items),
            schema=PARAPHRASE_SCHEMA,
            stats=stats,
        )
        return list((out or {}).get("items", [])) if isinstance(out, dict) else []

    batches = chunked(live, PARAPHRASE_BATCH)
    results = run_batches(run, batches, workers=client.settings.max_concurrency)
    for batch, result in zip(batches, results, strict=True):
        if isinstance(result, BaseException):
            stats.failed += 1
            for c in batch:
                c.flag("paraphrase_missing")
            continue
        for c in batch:
            c.meta.setdefault("keep", [])
        apply_paraphrases(batch, result)


# ---------------------------------------------------------------------------------------------
# Filters and assembly
# ---------------------------------------------------------------------------------------------


def _withhold(c: Candidate, shared: set[str]) -> None:
    """Move chunk evidence another split cites into ``meta.withheld_chunk_ids`` (stores kept)."""
    moved = [e for e in c.evidence_ids if e.startswith("chunk:") and e[6:] in shared]
    if moved:
        c.evidence_ids = [e for e in c.evidence_ids if e not in moved]
        c.meta["withheld_chunk_ids"] = [
            *c.meta.get("withheld_chunk_ids", []),
            *(e[6:] for e in moved),
        ]


def reject_twins(candidates: Iterable[Candidate], ref: Reference) -> None:
    """Reject near-duplicates of the reference questions; a paraphrase that collides falls back
    to its template text when that does not collide."""
    for c in candidates:
        if c.rejected:
            continue
        twin = ref.twin(c.question)
        if twin is None:
            continue
        original = c.meta.get("template_text")
        if c.meta.get("paraphrased") and original and ref.twin(str(original)) is None:
            c.meta["paraphrase_rejected"] = {"text": c.question, "near_duplicate_of": twin[0]}
            c.meta["paraphrased"] = False
            c.flag("paraphrase_collision")
            c.question = str(original)
            continue
        c.reject("dedupe", "DUPLICATE", f"near-duplicate of {ref.name} {twin[0]}: {twin[1]}")


def reject_shared_chunks(candidates: Iterable[Candidate], forbidden: set[str]) -> None:
    for c in candidates:
        if c.rejected:
            continue
        cited = {e[6:] for e in c.evidence_ids if e.startswith("chunk:")}
        cited |= set(c.meta.get("span_chunk_ids") or []) | set(c.meta.get("quote_chunk_ids") or [])
        shared = sorted(cited & forbidden)
        if shared:
            c.reject("postcheck", "DUPLICATE", f"cites chunks used by another split: {shared}")


def balanced(pools: Mapping[str, Sequence[Any]], n: int) -> list[Any]:
    """Round-robin over the pools (in key order) until ``n`` items are taken."""
    out: list[Any] = []
    index = dict.fromkeys(pools, 0)
    while len(out) < n:
        progressed = False
        for key in pools:
            if len(out) >= n:
                break
            if index[key] < len(pools[key]):
                out.append(pools[key][index[key]])
                index[key] += 1
                progressed = True
        if not progressed:
            break
    return out


def split_quota(total: int, families: Sequence[str]) -> dict[str, int]:
    base, extra = divmod(total, max(1, len(families)))
    return {f: base + (1 if i < extra else 0) for i, f in enumerate(families)}


def mark(items: Sequence[GoldenItem], split: str, prefix: str) -> list[GoldenItem]:
    out = []
    for item in items:
        meta = dict(item.meta)
        meta["status"] = split
        meta["split"] = split
        meta.pop("slots", None)
        out.append(item.model_copy(update={"qid": f"{prefix}{item.qid}", "meta": meta}))
    return out


def _by_family(items: Iterable[Candidate], key: str = "family") -> dict[str, list[Candidate]]:
    out: dict[str, list[Candidate]] = {}
    for c in items:
        out.setdefault(str(c.meta.get(key) or c.template_id or c.type), []).append(c)
    return out


@dataclass
class SplitResult:
    dev: list[GoldenItem]
    router_train: list[GoldenItem]
    dev_rejected: list[GoldenItem]
    router_rejected: list[GoldenItem]
    notes: dict[str, Any]


# ---------------------------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------------------------


@dataclass
class Plan:
    """Everything deterministic: the candidate pools before any LLM call."""

    v1: list[GoldenItem]
    v1_ref: Reference
    v1_texts: set[str]
    dev_pools: dict[str, dict[str, list[Candidate]]]
    dev_t1_chunks: list[Any]
    rt_pools: dict[str, dict[str, list[Candidate]]]
    rt_t1_jobs: list[tuple[str, list[Any]]]
    t4_seeds: list[T4Seed]
    t4_skipped: list[str]
    claims: Claims
    dev_users: set[str]


DEV_T2_FAMILIES: Final = (
    "t2-compare", "t2-fee-cap", "t2-best-merchant", "t2-merchant-rule", "t2-issuer",
    "t2-exclusion", "t2-best-category", "t2-fee-and-benefit", "t2-cap-group",
)  # fmt: skip
DEV_T3_FAMILIES: Final = (
    "t3-cat-spend", "t3-brand-spend", "t3-count", "t3-top-category", "t3-largest", "t3-share",
    "t3-avg-monthly", "t3-card-cat-spend",
)  # fmt: skip
T1_TOPUP: Final = 28
DEV_T1_CHUNKS: Final = 7  # chunks offered for the 4 dev T1 items
DEV_USERS: Final = 40  # cardholders reserved for the dev set (excluded from router-train)


def make_plan(kit: Kit, draft_dir: Path) -> Plan:
    corpus = kit.corpus
    v1 = load_v1(draft_dir)
    v1_ref = Reference.from_items("v1", v1)
    v1_texts = set(v1_ref.slot_texts)
    claims = Claims()

    # -- dev set first: it claims cardholders, slices, charges and chunks ------------------------
    users = [u for u in kit.user_ids if u not in v1_ref.users]
    picker("dev:users").shuffle(users)
    dev_users = set(users[:DEV_USERS])
    dev_user_list = sorted(dev_users)

    def dev_t(fam: Family) -> Template | None:
        return dev_template(fam) if fam.id in DEV_TEXTS else None

    dev_t2 = t2_pools(kit, dev_t, v1_texts, claims, prefix="dev", nonempty=True)
    dev_t2 = {f: dev_t2.get(f, [])[:3] for f in DEV_T2_FAMILIES}
    dev_t3 = t3_pools(
        kit,
        dev_t,
        v1_texts,
        claims,
        dev_user_list,
        dict.fromkeys(DEV_T3_FAMILIES, 2),
        prefix="dev",
        extra_keep={},
    )
    dev_t5 = t5_pools(
        kit,
        dev_t,
        v1_texts,
        claims,
        set(v1_ref.users),
        DEV_T5_QUOTA,
        DEV_WHATIF,
        prefix="dev",
        shared_chunks=v1_ref.chunk_ids,
        withhold=False,
        extra_keep=DEV_EXTRA_KEEP,
    )
    dev_t6 = {"t6": dev_t6_candidates(corpus)}
    for pools in (dev_t2, dev_t3, dev_t5):
        for cands in pools.values():
            for c in cands:
                if c.meta.get("user_id"):
                    dev_users.add(str(c.meta["user_id"]))
                claims.slots.add(slot_key(str(c.meta["family"]), c.meta["slots"]))
                if c.meta.get("slot_key"):
                    claims.slots.add(str(c.meta["slot_key"]))
                if c.type == "T5":
                    line = (c.meta.get("computation", {}).get("charge") or {}).get("line_id")
                    if line:
                        claims.lines.add(str(line))
    pool = t1_chunk_pool(corpus, set(v1_ref.chunk_ids))
    dev_chunks = pool["cards"][:DEV_T1_CHUNKS]  # card documents: rbi2025 chunks feed T4-like
    claims.chunks |= {c.chunk_id for c in dev_chunks}
    claims.users |= dev_users

    # -- router-train -----------------------------------------------------------------------------
    forbidden = set(v1_ref.chunk_ids) | claims.chunks
    rt_users = sorted(set(users) - dev_users)

    def rt_t(fam: Family) -> Template | None:
        return reserved_template(fam)

    rt_t2 = t2_pools(kit, rt_t, v1_texts, claims, prefix="rt", nonempty=True)
    t3_families = sorted(t3.FAMILY_BY_ID)
    t3_want = split_quota(round(TARGETS["T3"] * OVERSAMPLE), t3_families)
    rt_t3 = t3_pools(kit, rt_t, v1_texts, claims, rt_users, t3_want, prefix="rt")
    rt_t5 = t5_pools(
        kit,
        rt_t,
        v1_texts,
        claims,
        set(v1_ref.users) | dev_users,
        RT_T5_QUOTA,
        RT_WHATIF,
        prefix="rt",
        shared_chunks=forbidden,
        withhold=True,
    )
    pool = t1_chunk_pool(corpus, forbidden)
    want = round(TARGETS["T1"] * 1.12)
    shares = {"rbi2025": 30, "distractors": 32}
    shares["cards"] = want - sum(shares.values())
    jobs: list[tuple[str, list[Any]]] = []
    for group, n in shares.items():
        chunks = pool[group][:n]
        jobs.extend((group, part) for part in chunked(chunks, T1_BATCH))
    # top-up (added after the first run: ~12% of items cite a span chunk v1 also cites)
    jobs.append(("cards", pool["cards"][shares["cards"] : shares["cards"] + T1_TOPUP]))
    # dev T5 items cite fee-schedule chunks: router-train must not cite them either (T5
    # withholds them; any other item citing one is rejected in build())
    dev_t5_chunks = {
        e[6:]
        for cands in dev_t5.values()
        for c in cands
        for e in c.evidence_ids
        if e.startswith("chunk:")
    }
    claims.chunks |= dev_t5_chunks
    for cands in rt_t5.values():
        for c in cands:
            _withhold(c, dev_t5_chunks)
    seeds, skipped = t4_seeds(corpus, forbidden)
    return Plan(
        v1=v1,
        v1_ref=v1_ref,
        v1_texts=v1_texts,
        dev_pools={"T2": dev_t2, "T3": dev_t3, "T5": dev_t5, "T6": dev_t6},
        dev_t1_chunks=dev_chunks,
        rt_pools={"T2": rt_t2, "T3": rt_t3, "T5": rt_t5},
        rt_t1_jobs=jobs,
        t4_seeds=seeds,
        t4_skipped=skipped,
        claims=claims,
        dev_users=dev_users,
    )


def plan_summary(plan: Plan) -> dict[str, Any]:
    def sizes(pools: Mapping[str, Mapping[str, list[Candidate]]]) -> dict[str, Any]:
        return {t: {f: len(v) for f, v in p.items()} for t, p in pools.items()}

    return {
        "dev_pools": sizes(plan.dev_pools),
        "dev_t1_chunks": [c.chunk_id for c in plan.dev_t1_chunks],
        "rt_pools": sizes(plan.rt_pools),
        "rt_t1_chunks": {
            g: sum(len(c) for gg, c in plan.rt_t1_jobs if gg == g)
            for g in ("rbi2025", "cards", "distractors")
        },
        "rt_t1_calls": len(plan.rt_t1_jobs),
        "t4_seeds": len(plan.t4_seeds),
        "t4_questions_planned": sum(s.n for s in plan.t4_seeds),
        "t4_skipped": plan.t4_skipped,
    }


def _finish_templated(qtype: QuestionType, cands: Sequence[Candidate], kit: Kit) -> DraftResult:
    return finish(qtype, cands, kit)


def build(client: LLMClient, kit: Kit, plan: Plan, stats: CallStats) -> SplitResult:
    corpus = kit.corpus
    notes: dict[str, Any] = {}

    # -- dev: paraphrase, critic, post-checks, pick ---------------------------------------------
    # the text-to-SQL few-shot bank: a twin would leak SQL to the pilot
    sql_refs = _sql_example_refs()
    dev_kept: list[GoldenItem] = []
    dev_rejected: list[GoldenItem] = []
    for qtype in TEMPLATED_TYPES:
        cands = [c for pool in plan.dev_pools[qtype].values() for c in pool]
        reject_twins(cands, plan.v1_ref)
        reject_reference_duplicates(cands, sql_refs)
        paraphrase_train(client, qtype, cands, stats)
        reject_twins(cands, plan.v1_ref)
        reject_reference_duplicates(cands, sql_refs)
        critic_review(client, qtype, cands, stats)
        result = _finish_templated(qtype, cands, kit)
        kept = _pick_dev(result.kept, DEV_TARGETS[qtype])
        dev_kept += kept
        dev_rejected += result.rejected + [i for i in result.kept if i not in kept]
    t6_cands = plan.dev_pools["T6"]["t6"]
    critique(
        client,
        "T6",
        [(t6.inventory(corpus), t6_cands)],
        render=t6._CriticView(corpus),
        batch_size=t6.T6_CRITIC_BATCH,
        stats=stats,
    )
    res6 = finalize("T6", t6_cands, corpus, leak_check=False)
    dev_kept += res6.kept[: DEV_TARGETS["T6"]]
    dev_rejected += res6.rejected + res6.kept[DEV_TARGETS["T6"] :]

    # T1: drafted together with router-train's T1 calls (one extra call for the dev chunks)
    jobs = [("dev", list(plan.dev_t1_chunks)), *plan.rt_t1_jobs]
    t1_all = generate_t1(client, corpus, jobs, stats)
    dev_ids = {c.chunk_id for c in plan.dev_t1_chunks}
    dev_t1 = [c for c in t1_all if c.meta.get("chunk_id") in dev_ids]
    rt_t1 = [c for c in t1_all if c.meta.get("chunk_id") not in dev_ids]
    reject_twins(dev_t1, plan.v1_ref)
    reject_shared_chunks(dev_t1, plan.v1_ref.chunk_ids)
    critique(
        client,
        "T1",
        [(t1m.render_chunks(corpus, plan.dev_t1_chunks), dev_t1)],
        render=t1m.critic_view,
        stats=stats,
    )
    res1 = finalize("T1", sorted(dev_t1, key=lambda c: (c.rejected, c.local_id)), corpus)
    picked = [i for i in res1.kept if "leaky_ngram" not in i.meta.get("flags", [])]
    picked = picked[: DEV_TARGETS["T1"]]
    dev_kept += picked
    dev_rejected += res1.rejected + [i for i in res1.kept if i not in picked]
    _stamp(dev_kept + dev_rejected, client, critic=True)
    dev = mark(dev_kept, "dev", "dev-")

    # -- router-train ----------------------------------------------------------------------------
    dev_ref = Reference.from_items("dev", dev)
    against = plan.v1_ref.merged(dev_ref, "v1+dev")
    forbidden = set(against.chunk_ids) | plan.claims.chunks
    rt_kept: list[GoldenItem] = []
    rt_rejected: list[GoldenItem] = []

    for qtype in TEMPLATED_TYPES:
        pools = plan.rt_pools[qtype]
        for cands in pools.values():
            reject_twins(cands, against)
        live = {f: [c for c in v if not c.rejected] for f, v in pools.items()}
        chosen = balanced(live, round(TARGETS[qtype] * OVERSAMPLE))
        paraphrase_train(client, qtype, chosen, stats)
        reject_twins(chosen, against)
        result = _finish_templated(qtype, chosen, kit)
        kept = balanced(_items_by_family(result.kept), TARGETS[qtype])
        rt_kept += kept
        rt_rejected += result.rejected
        notes[f"{qtype}_surplus"] = len(result.kept) - len(kept)

    reject_twins(rt_t1, against)
    reject_shared_chunks(rt_t1, forbidden)
    res1 = finalize("T1", rt_t1, corpus)
    good = [i for i in res1.kept if "leaky_ngram" not in i.meta.get("flags", [])]
    leaky = [i for i in res1.kept if "leaky_ngram" in i.meta.get("flags", [])]
    kept1 = balanced(_items_by_family(good, "group"), TARGETS["T1"])
    if len(kept1) < TARGETS["T1"]:
        kept1 += leaky[: TARGETS["T1"] - len(kept1)]
    rt_kept += kept1
    rt_rejected += res1.rejected
    notes["T1_leaky_flagged_kept"] = sum("leaky_ngram" in i.meta.get("flags", []) for i in kept1)

    t4_cands = generate_t4(client, plan.t4_seeds, stats)
    reject_twins(t4_cands, against)
    reject_shared_chunks(t4_cands, forbidden)
    res4 = finalize("T4", t4_cands, corpus, graph_keys=graph_key_check(kit), leak_check=False)
    rt_kept += balanced(_items_by_family(res4.kept, "seed_kind"), TARGETS["T4"])
    rt_rejected += res4.rejected

    t6_rt = generate_t6(client, kit, stats)
    reject_twins(t6_rt, against)
    res6 = finalize("T6", t6_rt, corpus, leak_check=False)
    rt_kept += balanced(_items_by_template(res6.kept), TARGETS["T6"])
    rt_rejected += res6.rejected

    _stamp(rt_kept + rt_rejected, client, critic=False)
    router_train = mark(rt_kept, "router_train", "rt-")
    notes["t4_skipped_seeds"] = plan.t4_skipped
    return SplitResult(
        dev=dev,
        router_train=router_train,
        dev_rejected=mark(dev_rejected, "dev_rejected", "dev-"),
        router_rejected=mark(rt_rejected, "router_train_rejected", "rt-"),
        notes=notes,
    )


def _sql_example_refs() -> list[tuple[str, str]]:
    from cardpilot.retrieval.sql import load_examples

    return [(f"sql_examples[{n}]", ex.question) for n, ex in enumerate(load_examples().examples)]


def _items_by_family(
    items: Iterable[GoldenItem], key: str = "family"
) -> dict[str, list[GoldenItem]]:
    out: dict[str, list[GoldenItem]] = {}
    for i in items:
        out.setdefault(str(i.meta.get(key) or "?"), []).append(i)
    return dict(sorted(out.items()))


def _items_by_template(items: Iterable[GoldenItem]) -> dict[str, list[GoldenItem]]:
    out: dict[str, list[GoldenItem]] = {}
    for i in items:
        out.setdefault(str(i.template_id), []).append(i)
    return dict(sorted(out.items()))


def _pick_dev(items: Sequence[GoldenItem], n: int) -> list[GoldenItem]:
    """One item per family first (variety), then by value balance (bool: both answers)."""
    by_family = {f: _alternate_values(v) for f, v in _items_by_family(items).items()}
    return balanced(by_family, n)


def _alternate_values(items: Sequence[GoldenItem]) -> list[GoldenItem]:
    """Bool items alternate True / False (a dev verdict family must not have one answer)."""
    trues = [i for i in items if i.gold.value is True]
    falses = [i for i in items if i.gold.value is False]
    if not trues or not falses:
        return list(items)
    rest = [i for i in items if not isinstance(i.gold.value, bool)]
    out: list[GoldenItem] = []
    for k in range(max(len(trues), len(falses))):
        out += trues[k : k + 1] + falses[k : k + 1]
    return out + rest


def _stamp(items: Sequence[GoldenItem], client: LLMClient, *, critic: bool) -> None:
    ids = prompt_ids(*PROMPT_NAMES)
    roles = {ROLE: client.settings.role(ROLE).model_dump()}
    if critic:
        roles["critic"] = client.settings.role("critic").model_dump()
    for item in items:
        item.meta["prompts"] = ids
        item.meta["roles"] = roles


def counts(items: Sequence[GoldenItem]) -> dict[str, Any]:
    by_type: dict[str, int] = {}
    by_label: dict[str, int] = {}
    by_stores: dict[str, int] = {}
    for i in items:
        by_type[i.type] = by_type.get(i.type, 0) + 1
        labels: list[str] = list(i.gold.stores) or ["none"]
        for label in labels:
            by_label[label] = by_label.get(label, 0) + 1
        key = "+".join(labels)
        by_stores[key] = by_stores.get(key, 0) + 1
    return {
        "total": len(items),
        "by_type": dict(sorted(by_type.items())),
        "by_label": dict(sorted(by_label.items())),
        "by_label_set": dict(sorted(by_stores.items())),
    }


# ---------------------------------------------------------------------------------------------
# Files: the two splits, build_log.json and README.md next to them
# ---------------------------------------------------------------------------------------------

LOG_NAME: Final = "build_log.json"


def _reasons(items: Iterable[GoldenItem]) -> dict[str, int]:
    out: dict[str, int] = {}
    for i in items:
        r = i.meta.get("reject") or {}
        key = f"{i.type}:{r.get('stage')}:{r.get('reason_code')}"
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def _flag_counts(items: Iterable[GoldenItem]) -> dict[str, int]:
    out: dict[str, int] = {}
    for i in items:
        for f in i.meta.get("flags", []):
            out[f] = out.get(f, 0) + 1
    return dict(sorted(out.items()))


def write_split(
    out_dir: Path, result: SplitResult, plan: Plan, *, run_id: str, ledger: Path
) -> dict[str, Any]:
    from cardpilot.evaluation.golden.report import ledger_totals
    from cardpilot.evaluation.schema import check_golden_set, save_golden

    problems = check_golden_set(result.router_train) + check_golden_set(result.dev)
    if problems:
        raise ValueError(f"check_golden_set: {problems[:10]}")
    reports = {
        "router_train_vs_v1": overlap(result.router_train, plan.v1),
        "dev_vs_v1": overlap(result.dev, plan.v1),
        "dev_vs_router_train": overlap(result.dev, result.router_train),
        "router_train_vs_dev": overlap(result.router_train, result.dev),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    rt_sha = save_golden(out_dir / ROUTER_TRAIN_FILE, result.router_train)
    dev_sha = save_golden(out_dir / DEV_FILE, result.dev)
    runs = sorted(ledger.parent.glob("golden-rt-*.jsonl"))
    entry: dict[str, Any] = {
        "run_id": run_id,
        "ledger_runs": [p.stem for p in runs],
        "ledger": ledger_totals(runs),
        "prompts": prompt_ids(*PROMPT_NAMES),
        "roles": sorted(
            {r for i in result.router_train + result.dev for r in i.meta.get("roles", {})}
        ),
        "router_train": {
            "file": ROUTER_TRAIN_FILE,
            "sha256": rt_sha,
            "counts": counts(result.router_train),
            "by_template": _template_counts(result.router_train),
            "rejected": len(result.router_rejected),
            "reject_reasons": _reasons(result.router_rejected),
            "flags": _flag_counts(result.router_train),
            "withheld_chunk_items": sum(
                1 for i in result.router_train if i.meta.get("withheld_chunk_ids")
            ),
            "notes": result.notes,
        },
        "dev": {
            "file": DEV_FILE,
            "sha256": dev_sha,
            "counts": counts(result.dev),
            "by_template": _template_counts(result.dev),
            "rejected": len(result.dev_rejected),
            "reject_reasons": _reasons(result.dev_rejected),
            "flags": _flag_counts(result.dev),
            "users": len({i.meta.get("user_id") for i in result.dev if i.meta.get("user_id")}),
        },
        "overlap_counts": {k: overlap_counts(v) for k, v in reports.items()},
        "withheld_shared_chunk_ids": reports["router_train_vs_v1"]["withheld_shared_chunk_ids"],
        "v1_reference": {"items": len(plan.v1), "chunk_ids": len(plan.v1_ref.chunk_ids)},
    }
    path = out_dir / LOG_NAME
    log_data: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
    log_data["router_train_split"] = entry
    path.write_text(json.dumps(log_data, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    write_readme(out_dir, entry)
    return entry


def _template_counts(items: Iterable[GoldenItem]) -> dict[str, int]:
    out: dict[str, int] = {}
    for i in items:
        key = i.template_id or f"{i.type}:untemplated"
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def write_readme(out_dir: Path, entry: Mapping[str, Any]) -> None:
    rt, dev = entry["router_train"], entry["dev"]

    def row(name: str, c: Mapping[str, Any]) -> str:
        t = c["by_type"]
        return (
            f"| {name} | {c['total']} | "
            + " | ".join(str(t.get(q, 0)) for q in ("T1", "T2", "T3", "T4", "T5", "T6"))
            + " |"
        )

    labels = rt["counts"]["by_label"]
    oc = entry["overlap_counts"]
    lines = [
        "# Golden set v1: router-train split and dev set",
        "",
        "Built by `cardpilot golden router-train` "
        "(`src/cardpilot/evaluation/golden/router_train.py`);",
        "re-check with `cardpilot golden overlap`. The golden set itself is drafted in `draft/`",
        "(see `draft/README.md`); the freeze step will freeze it as `questions.jsonl`.",
        "",
        "## Files",
        "",
        "- `router_train.jsonl`: training data of the learned router A6. The label of an",
        "  item is `gold.stores` (`vector` / `graph` / `sql`, multi-label); an empty list means",
        "  out of scope (`none`). Load it with `cardpilot.router.learned.training_data`.",
        "- `dev.jsonl`: held-out items with computed gold for the effort pilot (same",
        "  `GoldenItem` schema as v1, so `cardpilot eval run` can use it).",
        "- `build_log.json` (`router_train_split`): counts, overlap checks, ledger runs, prompts.",
        "",
        "## Counts",
        "",
        "| file | total | T1 | T2 | T3 | T4 | T5 | T6 |",
        "|---|---|---|---|---|---|---|---|",
        row("router_train", rt["counts"]),
        row("dev", dev["counts"]),
        "",
        "Router labels in `router_train.jsonl`: "
        + ", ".join(f"{k} {v}" for k, v in labels.items())
        + " (an item can carry several).",
        "",
        "## Disjointness (acceptance: all 0)",
        "",
        "| check | template ids | chunk ids | near-duplicate questions |",
        "|---|---|---|---|",
        *[
            f"| {k.replace('_', ' ')} | {v['template_ids']} | {v['chunk_ids']} | "
            f"{v['near_duplicates']} |"
            for k, v in oc.items()
        ],
        "",
        "Against v1 means every draft item, kept and rejected. Template ids: router-train uses",
        "each T2/T3/T5 family's reserved `.c` variant and `<t6 template>.c`; the dev set uses",
        "`.d` variants defined in `router_train.py`; T1/T4-like items have no template. Chunk ids:",
        "every chunk an item cites (`gold.evidence_ids`, `meta.span_chunk_ids`,",
        "`meta.quote_chunk_ids`, T4 `meta.versions`); T1/T4-like items are drafted only from",
        "chunks no v1 or dev item cites. Near-duplicates: `draft.normalize_question` equality or",
        "content-token Jaccard ≥ 0.7, as in the drafts.",
        "",
        "Templated T5 items cite fee-schedule and RBI-clause chunks that v1 also cites; in",
        "router-train these ids are moved from `gold.evidence_ids` to",
        f"`meta.withheld_chunk_ids` ({rt['withheld_chunk_items']} items,",
        f"{len(entry['withheld_shared_chunk_ids'])} distinct chunks). The stores label is kept",
        "(it is what the gold rests on). Dev items never cite a chunk v1 cites.",
        "",
        "Templated items also avoid v1's parameter slices and cardholders, and router-train",
        "avoids the dev set's slices, cardholders and charges. Gold values of templated items",
        "come from the same code as v1 (`t2.py`, `t3.py`, `t5.py`); router-train items were not",
        "critic-reviewed (only their question and stores are used), dev items were (v1's",
        "`critic`).",
        "",
        "## How",
        "",
        "- T2/T3/T5: v1's builders with the `.c` (router-train) or `.d` (dev) template, new",
        "  slices, then `paraphraser_train` with this split's own prompt",
        "  (`golden_router_train_paraphraser*.v1`).",
        "- T1-like: one question per unused structural chunk (2025 Directions, card documents,",
        "  distractor regulations), `paraphraser_train` with `golden_router_train_t1*.v1`; the",
        "  verbatim support quote is checked.",
        "- T4-like: 2022 Master Direction -> 2025 Directions clause pairs v1 does not use (the",
        "  KG's correspondence extraction), plus dated card-term notices (HDFC Regalia Gold 2026,",
        "  Axis ACE 2024 revision); stores `graph`+`vector` (clause pairs) or `vector` (card",
        "  notices).",
        "- T6-like: `paraphraser_train` writes out-of-scope questions in v1's five kinds, avoiding",
        "  v1's subjects; each needs a guard term that does not occur in the corpus. Dev T6",
        "  items are hand-written.",
        "",
        f"Live calls: {entry['ledger']['live_calls']} (ledger runs "
        + ", ".join(f"`{r}`" for r in entry["ledger_runs"])
        + f"), notional ${entry['ledger']['notional_usd']:.2f}.",
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


__all__ = [
    "DEV_FILE",
    "ROUTER_TRAIN_FILE",
    "Reference",
    "SplitResult",
    "build",
    "counts",
    "item_chunk_ids",
    "load_v1",
    "make_plan",
    "overlap",
    "overlap_counts",
]
