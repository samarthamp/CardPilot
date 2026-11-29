"""T1 lookup builder: Opus drafts questions from single structural chunks, the critic filters.

Candidate chunks are chosen deterministically in three groups (stratified by
source):

* ``rbi2025``: the 2025 Directions' credit-card paragraphs (Chapter II and V-VII, without the
  debit-card chapter, definitions and repeal provisions);
* ``cards``: card documents (MITCs, fee schedules, KFS, card and reward T&Cs, product pages),
  a few evenly spaced readable chunks per document, without the dated revision notices (those
  feed T4);
* ``distractors``: the digital-lending, PPI and KYC directions, the chunks with the most
  cardholder-facing vocabulary.

Each group's chunks are the generator's system prompt (shared by its calls through the prompt
cache); each call is assigned a disjoint subset and writes at most one question per chunk.
Gold: ``evidence_ids = [chunk:<structural id>]``, ``stores = ["vector"]``,
``meta.support_quote`` (verbatim span, checked) and ``meta.span_chunk_ids`` (every structural
or fixed chunk containing the span, for the retrieval experiment).
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Final

from cardpilot.agent.state import chunk_evidence_id
from cardpilot.evaluation.golden.corpus import Corpus
from cardpilot.evaluation.golden.draft import Candidate, DraftResult, finalize, parse_value, plain
from cardpilot.evaluation.golden.llm import (
    T1_SCHEMA,
    CallStats,
    critique,
    prompt,
    prompt_ids,
    render_for_critic,
    run_batches,
    structured,
)
from cardpilot.evaluation.golden.remap import match_quote
from cardpilot.ingest.chunk import Chunk
from cardpilot.llm.client import LLMClient

log = logging.getLogger(__name__)

DIRECTIONS_2025: Final = "rbi-cc-dc-directions-2025"
DISTRACTORS: Final = (
    "rbi-digital-lending-directions",
    "rbi-ppi-master-direction",
    "rbi-kyc-master-direction",
)
CARD_KINDS: Final = frozenset(
    {"mitc", "fee_schedule", "kfs", "card_terms", "reward_terms", "product_page"}
)
# Dated revision notices: their facts depend on the date, so they are T4 material.
REVISION_NOTICES: Final = frozenset(
    {"axis-atlas-tnc", "axis-myzone-tnc", "sbi-cashback-revised-2026"}
)
# 2025 Directions paragraphs a cardholder asks about: credit cards (7-44) and the general
# chapters (51-92); not definitions (1-6), debit cards (45-50) or repeal provisions (93-97).
RBI_PARAS: Final = (*range(7, 45), *range(51, 93))

_CARDHOLDER_WORDS: Final = re.compile(
    r"\b(customers?|cardholders?|borrowers?|holders?|consent|charges?|fees?|refunds?|complaints?|"
    r"grievances?|wallets?|documents?|loans?|cooling|apr|interest|update|limit|lost|fraud|"
    r"close|closure|recovery|penalty|compensation)\b",
    re.IGNORECASE,
)


@dataclass
class Group:
    name: str
    chunks: list[Chunk]
    calls: list[tuple[int, list[str]]] = field(default_factory=list)  # (n_items, chunk ids)


def readable(chunk: Chunk, lo: int = 350, hi: int = 2600) -> bool:
    """Long enough to hold a fact, not a column-soup parse (many very short lines)."""
    text = chunk.text
    if not lo <= len(text) <= hi:
        return False
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    short = sum(1 for ln in lines if len(ln.strip()) < 12)
    letters = sum(ch.isalpha() for ch in text)
    return short / len(lines) < 0.3 and letters / len(text) > 0.55


def evenly(items: Sequence[Chunk], k: int) -> list[Chunk]:
    if len(items) <= k:
        return list(items)
    step = len(items) / k
    return [items[int(i * step + step / 2)] for i in range(k)]


def _first_para(chunk: Chunk) -> int | None:
    for para in chunk.para_ids:
        match = re.match(r"\d+", para)
        if match:
            return int(match.group())
    return None


def select_groups(corpus: Corpus) -> list[Group]:
    """The three candidate groups and their call plan (deterministic)."""
    rbi = [
        c
        for c in corpus.of_source(DIRECTIONS_2025)
        if _first_para(c) in RBI_PARAS and len(c.text) >= 250
    ]
    rbi_group = Group("rbi2025", rbi)
    rbi_group.calls = [(15, [c.chunk_id for c in rbi[0::2]]), (15, [c.chunk_id for c in rbi[1::2]])]

    card_sources = [
        s for s in corpus.sources if s.kind in CARD_KINDS and s.id not in REVISION_NOTICES
    ]
    by_issuer: dict[str, list[Chunk]] = {}
    for source in card_sources:
        per_doc = 3 if source.kind in ("mitc", "kfs", "fee_schedule") else 2
        picked = evenly([c for c in corpus.of_source(source.id) if readable(c)], per_doc)
        by_issuer.setdefault(source.issuer or "other", []).extend(picked)
    halves = [("hdfc", "icici"), ("axis", "sbi-card")]
    card_chunks: list[Chunk] = []
    card_calls: list[tuple[int, list[str]]] = []
    for issuers in halves:
        members = [c for issuer in issuers for c in by_issuer.get(issuer, [])]
        card_chunks.extend(members)
        card_calls.append((11, [c.chunk_id for c in members]))
    cards = Group("cards", card_chunks, card_calls)

    distractor_chunks: list[Chunk] = []
    for source_id in DISTRACTORS:
        pool = [c for c in corpus.of_source(source_id) if readable(c, lo=300) and c.para_ids]
        ranked = sorted(pool, key=lambda c: (-len(_CARDHOLDER_WORDS.findall(c.text)), c.ordinal))
        distractor_chunks.extend(sorted(ranked[:6], key=lambda c: c.ordinal))
    distractors = Group(
        "distractors", distractor_chunks, [(8, [c.chunk_id for c in distractor_chunks])]
    )
    return [rbi_group, cards, distractors]


def render_chunks(corpus: Corpus, chunks: Sequence[Chunk]) -> str:
    blocks = []
    for c in chunks:
        source = corpus.source_by_id.get(c.source_id)
        title = source.title if source else c.source_id
        section = f' section="{c.section}"' if c.section else ""
        blocks.append(
            f'<chunk id="{c.chunk_id}" document="{title}"{section}>\n{plain(c.text)}\n</chunk>'
        )
    return "\n\n".join(blocks)


def generate(
    client: LLMClient, corpus: Corpus, groups: Sequence[Group], stats: CallStats
) -> list[Candidate]:
    system_prompt, user_prompt = prompt("golden_t1_generator_system"), prompt("golden_t1_generator")
    jobs: list[tuple[Group, str, int, list[str]]] = []
    for group in groups:
        system = system_prompt.render(chunks=render_chunks(corpus, group.chunks))
        jobs.extend((group, system, n, ids) for n, ids in group.calls)

    def run(job: tuple[Group, str, int, list[str]]) -> list[dict[str, Any]]:
        _, system, n, ids = job
        user = user_prompt.render(n_items=str(n), chunk_ids="\n".join(ids))
        out = structured(
            client, "generator", system=system, user=user, schema=T1_SCHEMA, stats=stats
        )
        return [i for i in (out or {}).get("items", []) if isinstance(i, dict)]

    results = run_batches(run, jobs, workers=client.settings.max_concurrency)
    candidates: list[Candidate] = []
    for (group, _, _, ids), result in zip(jobs, results, strict=True):
        if isinstance(result, BaseException):
            stats.failed += 1
            continue
        candidates.extend(parse_items(result, corpus, group.name, set(ids), len(candidates)))
    return candidates


def parse_items(
    raw_items: Sequence[dict[str, Any]],
    corpus: Corpus,
    group: str,
    allowed: set[str],
    offset: int = 0,
) -> list[Candidate]:
    """Generator output → candidates, with the per-item deterministic checks."""
    out: list[Candidate] = []
    seen_chunks: set[str] = set()
    for raw in raw_items:
        chunk_id = str(raw.get("chunk_id", "")).strip()
        question = " ".join(str(raw.get("question", "")).split())
        answer = str(raw.get("answer", "")).strip()
        quote = str(raw.get("support_quote", "")).strip()
        vt, value, problem = parse_value(
            str(raw.get("value_type", "text")), str(raw.get("value_json", "null"))
        )
        known = chunk_id in corpus.structural_ids
        cand = Candidate(
            local_id=f"t1-{offset + len(out) + 1:03d}",
            type="T1",
            question=question or "(empty)",
            answer=answer or "(empty)",
            value=value,
            value_type=vt,
            evidence_ids=[chunk_evidence_id(chunk_id)] if known else [],
            stores=["vector"],
            meta={"group": group, "support_quote": quote, "chunk_id": chunk_id},
            support_text=corpus.get(chunk_id).text if known else "",
        )
        if problem:
            cand.flag("value_coerced")
            cand.meta["value_problem"] = problem
        if not known:
            cand.reject("postcheck", "NOT_SUPPORTED", f"unknown chunk id {chunk_id!r}")
        elif chunk_id not in allowed:
            cand.flag("chunk_outside_assignment")
        if known and chunk_id in seen_chunks:
            cand.flag("second_item_on_chunk")
        seen_chunks.add(chunk_id)
        if known and not corpus.contains(chunk_id, quote):
            cand.reject("postcheck", "NOT_SUPPORTED", "support_quote is not a span of the chunk")
        elif known:
            source = corpus.get(chunk_id).source_id
            match = match_quote(corpus, quote, [source])
            if match.status == "ambiguous":  # remap could not tell the chunks apart later
                cand.flag("quote_in_several_chunks")
                cand.meta["quote_chunk_ids"] = match.chunk_ids
        if known and quote:
            structural_and_fixed = corpus.chunks_containing(
                quote, source_ids=[corpus.get(chunk_id).source_id]
            )
            cand.meta["span_chunk_ids"] = structural_and_fixed
        if not question or not answer:
            cand.reject("postcheck", "NOT_SUPPORTED", "empty question or answer")
        out.append(cand)
    return out


def critic_view(c: Candidate) -> str:
    return render_for_critic(
        c, {"chunk_id": c.meta.get("chunk_id"), "support_quote": c.meta.get("support_quote")}
    )


def build_t1(client: LLMClient, corpus: Corpus, stats: CallStats | None = None) -> DraftResult:
    stats = stats or CallStats()
    groups = select_groups(corpus)
    for g in groups:
        log.info("T1 group %s: %d candidate chunks, %d calls", g.name, len(g.chunks), len(g.calls))
    candidates = generate(client, corpus, groups, stats)
    contexts = {g.name: render_chunks(corpus, g.chunks) for g in groups}
    critique(
        client,
        "T1",
        [(contexts[g.name], [c for c in candidates if c.meta["group"] == g.name]) for g in groups],
        render=critic_view,
        stats=stats,
    )
    ids = prompt_ids(
        "golden_t1_generator_system",
        "golden_t1_generator",
        "golden_critic_system",
        "golden_critic",
        "golden_critic_rules_t1",
    )
    roles = {r: client.settings.role(r).model_dump() for r in ("generator", "critic")}
    for c in candidates:
        c.meta["prompts"] = ids
        c.meta["roles"] = roles
    # Critic-kept items first, so a near-duplicate pair keeps the reviewed one.
    ordered = sorted(candidates, key=lambda c: (c.rejected, c.local_id))
    return finalize("T1", ordered, corpus)


def stratification(items: Sequence[Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        key = item.meta.get("group", "?")
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def dump_groups(corpus: Corpus) -> str:
    """Human-readable candidate plan (for ``--plan``)."""
    lines = []
    for g in select_groups(corpus):
        lines.append(f"{g.name}: {len(g.chunks)} chunks, calls {[n for n, _ in g.calls]}")
        lines.append(json.dumps(sorted({c.source_id for c in g.chunks})))
    return "\n".join(lines)
