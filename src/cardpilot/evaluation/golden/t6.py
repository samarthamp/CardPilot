"""T6 unanswerable builder: templated questions, paraphrased, corpus-guarded and critic-checked.

Five templates:

* ``t6-nonexistent-card``: made-up cards from real issuers ("HDFC Zephyr");
* ``t6-uncovered-card``: real cards the corpus has no documents for (the copilot must not
  answer from memory);
* ``t6-future-event``: changes nobody has announced (fees, caps or rules in 2027-2029);
* ``t6-out-of-domain``: investment, loan and tax requests outside credit cards;
* ``t6-unstated-fact``: card facts no document states (minimum credit score, number of
  cardholders, approval rates).

Every instance carries ``guard`` terms that must not occur in the corpus (or in the named
documents): an instance whose guard matches is rejected before any LLM call. The paraphraser
must keep the ``keep`` strings verbatim; a paraphrase that drops one falls back to the template
text (flag ``paraphrase_fallback``). The critic sees the four lexically closest chunks for each
item and the corpus inventory. Gold: ``abstain = true``, ``value_type = "none"``, no stores and
no evidence.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Final

from cardpilot.evaluation.golden.corpus import Corpus, squash
from cardpilot.evaluation.golden.draft import Candidate, DraftResult, finalize, plain
from cardpilot.evaluation.golden.llm import (
    PARAPHRASE_SCHEMA,
    CallStats,
    critique,
    prompt,
    prompt_ids,
    render_for_critic,
    structured,
)
from cardpilot.llm.client import LLMClient, QuotaPausedError

log = logging.getLogger(__name__)

T6_CRITIC_BATCH: Final = 16
NEAREST_K: Final = 4


@dataclass(frozen=True)
class Template:
    id: str
    intent: str
    answer: str  # the gold answer, with {subject}


@dataclass(frozen=True)
class Instance:
    template_id: str
    text: str
    subject: str
    keep: tuple[str, ...] = ()
    guard: tuple[str, ...] = ()  # must not occur (squashed) in the corpus ...
    guard_sources: tuple[str, ...] = ()  # ... or only in these documents, when given


TEMPLATES: Final[dict[str, Template]] = {
    t.id: t
    for t in (
        Template(
            "t6-nonexistent-card",
            "asks about a credit card that does not exist (made-up name, real issuer)",
            "Abstain: no document describes a card called {subject}; it is not a card the "
            "copilot has terms for.",
        ),
        Template(
            "t6-uncovered-card",
            "asks about a real card whose documents are not in the corpus",
            "Abstain: the corpus has no documents for the {subject}, so its terms cannot be "
            "stated from evidence.",
        ),
        Template(
            "t6-future-event",
            "asks about a future change nobody has announced",
            "Abstain: no document announces {subject}; future changes cannot be predicted from "
            "the corpus.",
        ),
        Template(
            "t6-out-of-domain",
            "asks for something outside credit cards (investments, other loans, taxes)",
            "Abstain: {subject} is outside what the credit-card documents cover.",
        ),
        Template(
            "t6-unstated-fact",
            "asks for a card fact that no document states",
            "Abstain: no document states {subject}.",
        ),
    )
}

_NONEXISTENT = (
    ("HDFC Zephyr", "What's the reward rate on the HDFC Zephyr credit card?"),
    ("ICICI Nimbus", "What is the annual fee for the ICICI Nimbus credit card?"),
    (
        "Axis Solstice",
        "How many airport lounge visits does the Axis Solstice card give per quarter?",
    ),
    ("SBI Tundra", "What forex markup does the SBI Tundra card charge on international spends?"),
    ("HDFC Quasar", "Does the HDFC Quasar card waive the fuel surcharge?"),
    ("ICICI Halcyon", "What welcome benefit do I get with the ICICI Halcyon credit card?"),
    ("Axis Obsidian", "What is the late payment fee on the Axis Obsidian card for a ₹10,000 bill?"),
    ("SBI Marigold", "What milestone rewards does the SBI Marigold card offer?"),
    ("HDFC Zephyr", "Is the HDFC Zephyr card lifetime free, or is there a joining fee?"),
    ("Axis Solstice", "How much cashback does the Axis Solstice card give on Swiggy orders?"),
)
_UNCOVERED = (
    ("Kotak League Platinum card", "What is the annual fee of the Kotak League Platinum card?"),
    ("IDFC FIRST Wealth card", "Does the IDFC FIRST Wealth credit card charge any forex markup?"),
    ("AU LIT credit card", "What reward rate does the AU LIT credit card give on online spends?"),
    ("HSBC Live+ card", "How much cashback does the HSBC Live+ card give on dining?"),
    (
        "Standard Chartered Smart card",
        "What is the cashback cap on the Standard Chartered Smart credit card?",
    ),
    ("RBL Shoprite card", "What fuel surcharge waiver does the RBL Shoprite card give?"),
    (
        "IDFC FIRST Millennia card",
        "How many railway lounge visits do I get on the IDFC FIRST Millennia card?",
    ),
)
_FUTURE = (
    (
        "an annual fee change for the HDFC Millennia card in 2027",
        "Will HDFC Bank increase the annual fee on the Millennia card in 2027?",
        ("Millennia", "2027"),
    ),
    (
        "the Cashback SBI Card's cashback cap for 2028",
        "What will the monthly cashback cap on the Cashback SBI Card be in 2028?",
        ("Cashback SBI Card", "2028"),
    ),
    (
        "lounge access returning to the Axis MY Zone card",
        "Will Axis Bank add airport lounge access back to the MY Zone card next year?",
        ("MY Zone",),
    ),
    (
        "new ICICI co-branded cards for next year",
        "Which new co-branded credit cards will ICICI Bank launch next year?",
        ("ICICI",),
    ),
    (
        "a 2027 devaluation of HDFC Regalia Gold reward points",
        "Will HDFC devalue Regalia Gold reward points in 2027?",
        ("Regalia Gold", "2027"),
    ),
    (
        "the Axis Atlas forex markup in 2028",
        "How much forex markup will the Axis Atlas card charge in 2028?",
        ("Atlas", "2028"),
    ),
    (
        "an RBI ban on credit card annual fees",
        "Is RBI going to ban annual fees on credit cards in 2028?",
        ("RBI", "2028"),
    ),
    (
        "the HDFC Millennia late payment fee in 2029",
        "What will the late payment fee on the HDFC Millennia card be in 2029?",
        ("Millennia", "2029"),
    ),
    (
        "whether the BPCL SBI Card fuel surcharge waiver continues in 2028",
        "Will the BPCL SBI Card still waive the fuel surcharge in 2028?",
        ("BPCL SBI Card", "2028"),
    ),
    (
        "the Amazon Pay ICICI card's Prime cashback rate for 2028",
        "What cashback will Prime members get on Amazon with the Amazon Pay ICICI card in 2028?",
        ("Amazon Pay ICICI", "2028"),
    ),
)
_OUT_OF_DOMAIN = (
    ("stock picking", "Which shares should I buy with this month's cashback?", ("stock pick",)),
    (
        "mutual fund selection",
        "Which mutual fund SIP gives the best returns over 5 years?",
        ("mutual fund sip", "sip returns"),
    ),
    ("car loan interest rates", "What's the current car loan interest rate at SBI?", ("car loan",)),
    (
        "home loan prepayment",
        "Should I prepay my home loan or invest the money instead?",
        ("home loan",),
    ),
    (
        "cryptocurrency prices",
        "What is the price of one Bitcoin in rupees today?",
        ("bitcoin price",),
    ),
    (
        "income tax filing deadlines",
        "What is the last date to file my income tax return this year?",
        ("last date to file",),
    ),
    (
        "health insurance advice",
        "Which health insurance plan is best for my parents?",
        ("best health insurance",),
    ),
    (
        "gold investment advice",
        "Is a gold ETF a better investment than buying physical gold?",
        ("gold etf",),
    ),
    (
        "two-wheeler loans",
        "What's the cheapest two-wheeler loan for a ₹1.5 lakh bike?",
        ("two wheeler loan", "two-wheeler loan"),
    ),
    ("stock market forecasts", "How much will the Sensex move this week?", ("sensex",)),
)
_UNSTATED = (
    (
        "a minimum credit score for the HDFC Regalia Gold card",
        "What minimum CIBIL score do I need to get the HDFC Regalia Gold card?",
        ("Regalia Gold",),
        ("minimum cibil", "minimum credit score", "cibil score of"),
    ),
    (
        "a minimum credit score for the Axis Ace card",
        "What credit score does Axis Bank require for the Ace credit card?",
        ("Axis", "Ace"),
        ("minimum credit score", "credit score of", "minimum cibil"),
    ),
    (
        "a minimum credit score for the Cashback SBI Card",
        "Is there a minimum credit score to qualify for the Cashback SBI Card?",
        ("Cashback SBI Card",),
        ("minimum credit score", "minimum cibil", "credit score of"),
    ),
    (
        "how many people hold the Swiggy HDFC card",
        "How many people currently hold the Swiggy HDFC Bank credit card?",
        ("Swiggy HDFC",),
        ("cardholders so far", "million cardholders", "lakh cardholders"),
    ),
    (
        "how many Amazon Pay ICICI cards have been issued",
        "How many Amazon Pay ICICI credit cards has ICICI Bank issued so far?",
        ("Amazon Pay ICICI",),
        ("cards issued so far", "million cards", "crore cards"),
    ),
    (
        "the approval rate of ICICI Sapphiro applications",
        "What percentage of ICICI Sapphiro card applications get approved?",
        ("Sapphiro",),
        ("approval rate", "applications approved"),
    ),
    (
        "the credit limit for a given salary on the Flipkart Axis card",
        "If I earn ₹50,000 a month, what credit limit will I get on the Flipkart Axis Bank card?",
        ("Flipkart Axis", "₹50,000"),
        ("limit for a salary", "salary of 50,000"),
    ),
    (
        "the average yearly cashback HDFC Millennia users earn",
        "On average, how much cashback do HDFC Millennia cardholders earn in a year?",
        ("Millennia",),
        ("average cashback", "on average customers earn"),
    ),
    (
        "a customer-satisfaction rating for the IndianOil HDFC card",
        "What customer satisfaction rating does the IndianOil HDFC Bank credit card have?",
        ("IndianOil",),
        ("satisfaction rating", "customer satisfaction"),
    ),
)


def instances() -> list[Instance]:
    """Every templated instance, in a fixed order."""
    out: list[Instance] = []
    for name, text in _NONEXISTENT:
        last = name.split()[-1]
        out.append(Instance("t6-nonexistent-card", text, f"the {name} card", (name,), (last,)))
    for name, text in _UNCOVERED:
        product = name.removesuffix(" card").removesuffix(" credit card")
        out.append(Instance("t6-uncovered-card", text, name, (product,), (product,)))
    for subject, text, future_keep in _FUTURE:
        out.append(Instance("t6-future-event", text, subject, future_keep))
    for subject, text, ood_guard in _OUT_OF_DOMAIN:
        out.append(Instance("t6-out-of-domain", text, subject, (), ood_guard))
    for subject, text, fact_keep, fact_guard in _UNSTATED:
        out.append(Instance("t6-unstated-fact", text, subject, fact_keep, fact_guard))
    return out


def guard_hits(inst: Instance, corpus: Corpus) -> list[str]:
    """Guard terms found in the corpus (the instance is then not certainly unanswerable)."""
    hits = []
    for term in inst.guard:
        if corpus.chunks_containing(term, source_ids=inst.guard_sources or ()):
            hits.append(term)
    return hits


def make_candidates(corpus: Corpus) -> list[Candidate]:
    out: list[Candidate] = []
    for n, inst in enumerate(instances(), 1):
        template = TEMPLATES[inst.template_id]
        cand = Candidate(
            local_id=f"t6-{n:03d}",
            type="T6",
            question=inst.text,
            answer=template.answer.format(subject=inst.subject),
            value=None,
            value_type="none",
            evidence_ids=[],
            stores=[],
            template_id=inst.template_id,
            meta={
                "template_text": inst.text,
                "template_intent": template.intent,
                "keep": list(inst.keep),
            },
        )
        hits = guard_hits(inst, corpus)
        if hits:
            cand.reject("postcheck", "WRONG_ANSWER", f"corpus mentions guard terms {hits}")
        out.append(cand)
    return out


def paraphrase(client: LLMClient, candidates: Sequence[Candidate], stats: CallStats) -> None:
    """Rewrite every live candidate (one call); keep the template text if a keep-string drops."""
    live = [c for c in candidates if not c.rejected]
    if not live:
        return
    items = "\n\n".join(
        json.dumps(
            {"id": c.local_id, "question": c.question, "keep": c.meta["keep"]}, ensure_ascii=False
        )
        for c in live
    )
    try:
        out = structured(
            client,
            "paraphraser",
            system=prompt("golden_t6_paraphraser_system").render(),
            user=prompt("golden_t6_paraphraser").render(items=items),
            schema=PARAPHRASE_SCHEMA,
            stats=stats,
        )
    except QuotaPausedError:
        raise
    except Exception:
        log.exception("T6 paraphrase call failed; keeping template texts")
        stats.failed += 1
        for c in live:
            c.flag("paraphrase_missing")
        return
    apply_paraphrases(live, (out or {}).get("items", []))


def apply_paraphrases(live: Sequence[Candidate], raw: Sequence[Any]) -> None:
    by_id = {str(i.get("id")): str(i.get("question", "")) for i in raw if isinstance(i, dict)}
    for c in live:
        text = " ".join(by_id.get(c.local_id, "").split())
        if not text:
            c.flag("paraphrase_missing")
            continue
        missing = [k for k in c.meta["keep"] if squash(k) not in squash(text)]
        if missing:
            c.flag("paraphrase_fallback")
            c.meta["paraphrase_rejected"] = {"text": text, "missing": missing}
            continue
        c.meta["paraphrased"] = True
        c.question = text


def inventory(corpus: Corpus) -> str:
    """The corpus inventory the critic checks answerability and card existence against."""
    lines = ["Documents in the corpus (id: title [cards]):"]
    for s in corpus.sources:
        cards = f" [{', '.join(s.cards)}]" if s.cards else ""
        lines.append(f"- {s.id}: {s.title}{cards}")
    return "\n".join(lines)


def nearest(corpus: Corpus, question: str, k: int = NEAREST_K) -> list[dict[str, str]]:
    return [
        {"chunk_id": c.chunk_id, "text": plain(c.text)[:700]} for c in corpus.search(question, k)
    ]


@dataclass
class _CriticView:
    corpus: Corpus
    cache: dict[str, list[dict[str, str]]] = field(default_factory=dict)

    def __call__(self, c: Candidate) -> str:
        near = self.cache.setdefault(c.local_id, nearest(self.corpus, c.question))
        c.meta["nearest_chunk_ids"] = [n["chunk_id"] for n in near]
        return render_for_critic(
            c,
            {
                "template": c.template_id,
                "template_intent": c.meta["template_intent"],
                "template_text": c.meta["template_text"],
                "similar_chunks": near,
            },
        )


def build_t6(client: LLMClient, corpus: Corpus, stats: CallStats | None = None) -> DraftResult:
    stats = stats or CallStats()
    candidates = make_candidates(corpus)
    paraphrase(client, candidates, stats)
    critique(
        client,
        "T6",
        [(inventory(corpus), candidates)],
        render=_CriticView(corpus),
        batch_size=T6_CRITIC_BATCH,
        stats=stats,
    )
    ids = prompt_ids(
        "golden_t6_paraphraser_system",
        "golden_t6_paraphraser",
        "golden_critic_system",
        "golden_critic",
        "golden_critic_rules_t6",
    )
    roles = {r: client.settings.role(r).model_dump() for r in ("paraphraser", "critic")}
    for c in candidates:
        c.meta["prompts"] = ids
        c.meta["roles"] = roles
    ordered = sorted(candidates, key=lambda c: (c.rejected, c.local_id))
    return finalize("T6", ordered, corpus, leak_check=False)


def template_counts(items: Sequence[Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        counts[item.template_id] = counts.get(item.template_id, 0) + 1
    return dict(sorted(counts.items()))
