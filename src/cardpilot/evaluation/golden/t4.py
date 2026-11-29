"""T4 temporal builder: questions whose answer depends on a date or on a clause version.

Seeds (pairs of versions with their in-force dates) come from four places:

* ``a`` the 2026 Amendment Directions, which substitute ¶23(5) of the 2025 Directions from
  2027-04-01 (both versions from the regulation graph: ``…#23(5)`` and ``…#23(5)@2027-04-01``);
* ``b`` what changed from the 2022 Master Direction to the 2025 Directions: the KG agent's
  LLM-extracted clause correspondences (``data/kg/extractions.jsonl``, task ``correspondence``),
  for a fixed list of cardholder-facing 2022 paragraphs whose change is ``changed`` or
  ``reworded``; clause texts come from the regulation graph, not from the extraction;
* ``c`` the 7 March 2024 amendment of the 2022 Master Direction (existing vs amended provision,
  from the amendment's annex); the pre-amendment version's key is ``…#<para>@2022-07-01``,
  which the KG creates from its ``amendments_2024`` extraction;
* ``d`` dated card-term revisions (revision notices and dated changes inside card T&Cs).

Opus (``generator``) writes ``n`` questions per seed with verbatim quotes from the old and the
new text; the quotes are located in the chunks deterministically and become the gold chunk
evidence, next to the ``kg:Clause:<key>`` ids of both versions (seeds a-c). Card revisions have
no clause nodes, so their gold is chunk evidence only (``stores = ["vector"]``).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Final

from cardpilot.agent.state import Store, chunk_evidence_id, kg_evidence_id
from cardpilot.evaluation.golden.corpus import Corpus
from cardpilot.evaluation.golden.draft import Candidate, DraftResult, finalize, parse_value, plain
from cardpilot.evaluation.golden.llm import (
    T4_SCHEMA,
    CallStats,
    critique,
    prompt,
    prompt_ids,
    render_for_critic,
    run_batches,
    structured,
)
from cardpilot.evaluation.golden.remap import match_quote, quote_sources
from cardpilot.llm.client import LLMClient

log = logging.getLogger(__name__)

DIRECTIONS_2025: Final = "rbi-cc-dc-directions-2025"
AMENDMENT_2026: Final = "rbi-cc-dc-amendment-2026"
MASTER_DIRECTION_2022: Final = "rbi-cc-dc-master-direction-2022"
MD_2022_AMENDMENT_2024: Final = "rbi-cc-dc-md-2022-amendment-2024"

MD_START: Final = date(2022, 7, 1)
AMENDED_2024: Final = date(2024, 3, 7)
DIRECTIONS_START: Final = date(2025, 11, 28)
SUBSTITUTION_2027: Final = date(2027, 4, 1)

# (b): cardholder-facing 2022 paragraphs, in this order.
CORRESPONDENCE_PARAS: Final = (
    "2(a)", "6(a)", "6(b)", "7(e)", "8(a)", "8(b)", "9(a)", "9(b)", "23(d)", "23(e)", "23(j)",
    "26(c)",
)  # fmt: skip
CORRESPONDENCE_CHANGES: Final = frozenset({"changed", "reworded"})

# (c): (paragraph reference printed in the 2024 annex, the 2022 clause that now holds it, hint).
AMENDMENTS_2024: Final = (
    ("8(a)", "8(a)", "penalty for a delayed card closure: per day became per calendar day"),
    ("10(d)", "10(f)", "billing-cycle change: a one-time option became 'at least once'"),
    ("12(b)", "12(b)", "reporting a defaulter: the seven-day notice became prior intimation"),
    ("23(g)", "23(h)", "card renewal: explicit consent became an option to decline"),
    ("26(c)", "26(c)", "complaints: one month became 30 days; Integrated Ombudsman Scheme"),
    (
        "9(b)(iii)",
        "9(b)",
        "statements must show the unpaid level at which the interest-free period is lost",
    ),
    ("9(b)(vi)", "9(b)", "newly inserted: interest only on the outstanding amount"),
    (
        "21(b)",
        "21(b)",
        "co-branding partner may display transaction data (encrypted, cardholder only)",
    ),
    ("28", "28", "card data shared with outsourcing partners only when essential, with consent"),
)

# (d): dated card-term revisions: (seed id, n, hint, effective date, [(label, chunk id)]).
CARD_REVISIONS: Final = (
    ("d-sbi-cashback-cap", 2, "Cashback SBI Card: cashback cap per statement cycle and new "
     "exclusions from 1 April 2026", date(2026, 4, 1),
     (("old", "sbi-cashback-tnc:structural:0022"),
      ("new", "sbi-cashback-revised-2026:structural:0000"))),
    ("d-myzone-sonyliv", 1, "Axis MY Zone: Sony LIV renewal benefit replaced from 1 April 2026",
     date(2026, 4, 1), (("notice", "axis-myzone-tnc:structural:0000"),)),
    ("d-axis-forfeit", 1, "Axis Atlas: EDGE points forfeited after closure or 90 days overdue "
     "from 1 October 2025", date(2025, 10, 1), (("notice", "axis-atlas-tnc:structural:0000"),)),
    ("d-millennia-lounge", 1, "HDFC Millennia: domestic lounge access withdrawn from "
     "1 December 2023", date(2023, 12, 1), (("notice", "hdfc-millennia-tnc:structural:0005"),)),
    ("d-millennia-redemption-fee", 1, "HDFC Millennia: fee for redeeming CashPoints as "
     "statement credit from 1 August 2024", date(2024, 8, 1),
     (("notice", "hdfc-millennia-tnc:structural:0006"),)),
    ("d-hdfc-rent-fee", 1, "HDFC cards: fee on rent payments through third-party apps from "
     "1 August 2024", date(2024, 8, 1), (("notice", "hdfc-millennia-tnc:structural:0005"),)),
    ("d-myzone-exclusions", 1, "Axis MY Zone: excluded spend categories identified by category "
     "instead of MCC from 20 June 2025", date(2025, 6, 20),
     (("notice", "axis-myzone-tnc:structural:0001"),)),
)  # fmt: skip


@dataclass
class Version:
    label: str  # old / new / notice
    source_id: str
    in_force: str
    text: str
    chunk_ids: list[str]
    key: str | None = None  # clause key (graph), when the version is a clause
    effective_from: date | None = None
    effective_to: date | None = None

    def meta(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "key": self.key,
            "source_id": self.source_id,
            "in_force": self.in_force,
            "effective_from": self.effective_from.isoformat() if self.effective_from else None,
            "effective_to": self.effective_to.isoformat() if self.effective_to else None,
            "chunk_ids": self.chunk_ids,
            # Anchor for `cardpilot golden remap`: relocates chunk-based versions after re-chunking.
            "text_head": plain(self.text)[:160] if not self.key else None,
        }


@dataclass
class Seed:
    seed_id: str
    kind: str  # a / b / c / d
    n: int
    hint: str
    versions: list[Version]
    change_date: date | None
    stores: list[Store]
    note: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def kg_ids(self) -> list[str]:
        return [kg_evidence_id("Clause", v.key) for v in self.versions if v.key]

    @property
    def chunk_pool(self) -> list[str]:
        return list(dict.fromkeys(c for v in self.versions for c in v.chunk_ids))

    @property
    def source_pool(self) -> list[str]:
        sources = [v.source_id for v in self.versions]
        if self.kind == "a":
            sources.append(AMENDMENT_2026)
        if self.kind == "c":
            sources.append(MD_2022_AMENDMENT_2024)
        return list(dict.fromkeys(sources))


class _Clauses:
    """The slice of the regulation graph the seeds need (``cardpilot.kg``, built in memory)."""

    def __init__(self, clauses: dict[str, Any]) -> None:
        self.clauses = clauses

    @classmethod
    def load(cls) -> _Clauses:
        # The regulation graph in memory (no Neo4j), plus the pre-2024 versions the KG derives
        # from its saved amendments_2024 extraction when that extraction exists.
        from cardpilot.kg.build import apply_amendments_2024, extractions_path, regulation_inputs
        from cardpilot.kg.extract import links_from_extractions, load_extractions

        inputs = regulation_inputs()
        path = extractions_path()
        if path.exists():
            try:
                saved = load_extractions(path)
                links = links_from_extractions(saved, inputs.graph, inputs.amendment_2024_chunks)
                apply_amendments_2024(inputs.graph, links)
            except Exception:  # the KG agent's files are optional input here
                log.exception("could not apply the KG's amendments_2024 links")
        return cls(dict(inputs.graph.clauses))

    def has(self, key: str) -> bool:
        return key in self.clauses

    def get(self, source_id: str, para: str) -> Any | None:
        return self.clauses.get(f"{source_id}#{para}")


def load_correspondences(path: Path) -> dict[str, dict[str, Any]]:
    """``{old 2022 para: correspondence}`` from the KG extraction file (empty if missing)."""
    found: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return found
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("task", "correspondence") != "correspondence":
                continue
            for item in (record.get("output") or {}).get("correspondences", []):
                if isinstance(item, dict) and item.get("old_para"):
                    found[str(item["old_para"])] = item
    return found


def _clause_version(clause: Any, label: str, in_force: str) -> Version:
    return Version(
        label=label,
        source_id=clause.source_id,
        in_force=in_force,
        text=clause.text,
        chunk_ids=list(clause.chunk_ids),
        key=clause.key,
        effective_from=clause.effective_from,
        effective_to=clause.effective_to,
    )


def build_seeds(
    corpus: Corpus, clauses: _Clauses, correspondences: dict[str, dict[str, Any]]
) -> tuple[list[Seed], list[str]]:
    """Every seed, plus notes on what was skipped (missing clauses or correspondences)."""
    seeds: list[Seed] = []
    skipped: list[str] = []
    graph_stores: list[Store] = ["graph", "vector"]

    # (a) ¶23(5), substituted from 2027-04-01.
    old = clauses.get(DIRECTIONS_2025, "23(5)")
    new = clauses.clauses.get(f"{DIRECTIONS_2025}#23(5)@{SUBSTITUTION_2027.isoformat()}")
    if old is None or new is None:
        skipped.append("a: ¶23(5) or its 2027 version is not in the regulation graph")
    else:
        seeds.append(
            Seed(
                "a-23-5",
                "a",
                6,
                "late-payment / past-due rule of the 2025 Directions and its substitution by the "
                "2026 Amendment Directions (in force from 2027-04-01)",
                [
                    _clause_version(old, "old", "2025-11-28 to 2027-03-31"),
                    _clause_version(new, "new", "from 2027-04-01 (2026 Amendment Directions)"),
                ],
                SUBSTITUTION_2027,
                graph_stores,
            )
        )

    # (b) 2022 Master Direction -> 2025 Directions.
    if not correspondences:
        skipped.append("b: no correspondence extractions found")
    for para in CORRESPONDENCE_PARAS:
        corr = correspondences.get(para)
        if corr is None:
            skipped.append(f"b: no correspondence for 2022 ¶{para}")
            continue
        if corr.get("change") not in CORRESPONDENCE_CHANGES or not corr.get("new_paras"):
            skipped.append(f"b: 2022 ¶{para} change is {corr.get('change')!r}")
            continue
        old = clauses.get(MASTER_DIRECTION_2022, para)
        news = [clauses.get(DIRECTIONS_2025, p) for p in corr["new_paras"][:2]]
        if old is None or any(n is None for n in news):
            skipped.append(f"b: clause text missing for 2022 ¶{para} or {corr['new_paras']}")
            continue
        versions = [
            _clause_version(
                old,
                "old",
                "2022-07-01 (as amended 2024-03-07) to 2025-11-27; superseded for commercial banks",
            )
        ]
        versions += [_clause_version(n, "new", "from 2025-11-28 (commercial banks)") for n in news]
        seeds.append(
            Seed(
                f"b-{para}",
                "b",
                1,
                f"2022 ¶{para} -> 2025 ¶{', '.join(corr['new_paras'][:2])}",
                versions,
                DIRECTIONS_START,
                graph_stores,
                note=f"extractor's note (LLM, unverified; check against the texts): "
                f"{corr.get('change')}: {corr.get('note', '')}",
                extra={"correspondence": {k: corr.get(k) for k in ("change", "note", "new_paras")}},
            )
        )

    # (c) the 7 March 2024 amendment of the 2022 Master Direction.
    annex = [c.chunk_id for c in corpus.of_source(MD_2022_AMENDMENT_2024)]
    for ref, para, hint in AMENDMENTS_2024:
        current = clauses.get(MASTER_DIRECTION_2022, para)
        if current is None:
            skipped.append(f"c: 2022 ¶{para} not in the regulation graph")
            continue
        before = Version(
            label="old",
            source_id=MD_2022_AMENDMENT_2024,
            in_force="2022-07-01 to 2024-03-06",
            text=f"(the Existing Provision for ¶{ref} in the 2024 amendment's annex; see the "
            "reference document)"
            if "inserted" not in hint
            else "(none: newly inserted)",
            chunk_ids=annex,
            key=f"{MASTER_DIRECTION_2022}#{para}@{MD_START.isoformat()}",
            effective_from=MD_START,
            effective_to=date(2024, 3, 6),
        )
        after = _clause_version(current, "new", "2024-03-07 to 2025-11-27 (commercial banks)")
        after.effective_from = AMENDED_2024
        seeds.append(
            Seed(
                f"c-{ref}",
                "c",
                1,
                f"2024 amendment of 2022 ¶{ref} (now in ¶{para}): {hint}",
                [before, after],
                AMENDED_2024,
                graph_stores,
            )
        )

    # (d) dated card-term revisions.
    for seed_id, n, hint, when, parts in CARD_REVISIONS:
        versions = []
        for label, chunk_id in parts:
            if not corpus.has(chunk_id):
                skipped.append(f"d: chunk {chunk_id} not found")
                break
            chunk = corpus.get(chunk_id)
            versions.append(
                Version(
                    label,
                    chunk.source_id,
                    f"revision effective {when.isoformat()}"
                    if label != "old"
                    else f"before {when.isoformat()}",
                    chunk.text,
                    [chunk_id],
                )
            )
        else:
            seeds.append(Seed(seed_id, "d", n, hint, versions, when, ["vector"]))
    return seeds, skipped


def render_seed(seed: Seed) -> str:
    parts = [
        f'<seed id="{seed.seed_id}" kind="{seed.kind}" n="{seed.n}">',
        f"<hint>{seed.hint}</hint>",
    ]
    for v in seed.versions:
        key = f' key="{v.key}"' if v.key else ""
        parts.append(
            f'<version label="{v.label}"{key} source="{v.source_id}" in_force="{v.in_force}">\n'
            f"{plain(v.text)}\n</version>"
        )
    if seed.note:
        parts.append(f"<note>{seed.note}</note>")
    parts.append("</seed>")
    return "\n".join(parts)


def references(corpus: Corpus) -> str:
    """Reference documents quoted by several seeds: the 2024 annex and the 2026 amendment."""
    blocks = []
    for source_id, title in (
        (
            MD_2022_AMENDMENT_2024,
            "Amendment of 7 March 2024 to the 2022 Master Direction "
            "(annex: para, existing provision, amended provision; then new provisions)",
        ),
        (AMENDMENT_2026, "Amendment Directions, 2026 (issued 2026-04-27)"),
    ):
        text = "\n".join(plain(c.text) for c in corpus.of_source(source_id))
        blocks.append(f'<reference source="{source_id}" title="{title}">\n{text}\n</reference>')
    return "Reference documents:\n\n" + "\n\n".join(blocks)


def context(corpus: Corpus, seeds: Sequence[Seed]) -> str:
    return references(corpus) + "\n\nSeeds:\n\n" + "\n\n".join(render_seed(s) for s in seeds)


def generate(
    client: LLMClient, corpus: Corpus, seeds: Sequence[Seed], stats: CallStats
) -> list[Candidate]:
    system = prompt("golden_t4_generator_system").render(
        seeds="\n\n".join(render_seed(s) for s in seeds), references=references(corpus)
    )
    user_prompt = prompt("golden_t4_generator")
    halves = [
        [s for s in seeds if s.kind in ("a", "b")],
        [s for s in seeds if s.kind in ("c", "d")],
    ]
    jobs = [h for h in halves if h]

    def run(batch: list[Seed]) -> list[dict[str, Any]]:
        listing = "\n".join(f"{s.seed_id} (n={s.n})" for s in batch)
        out = structured(
            client,
            "generator",
            system=system,
            user=user_prompt.render(seed_ids=listing),
            schema=T4_SCHEMA,
            stats=stats,
        )
        return [i for i in (out or {}).get("items", []) if isinstance(i, dict)]

    by_id = {s.seed_id: s for s in seeds}
    candidates: list[Candidate] = []
    for batch, result in zip(
        jobs, run_batches(run, jobs, workers=client.settings.max_concurrency), strict=True
    ):
        if isinstance(result, BaseException):
            stats.failed += 1
            continue
        allowed = {s.seed_id for s in batch}
        candidates.extend(parse_items(result, corpus, by_id, allowed, len(candidates)))
    return candidates


def parse_items(
    raw_items: Sequence[dict[str, Any]],
    corpus: Corpus,
    seeds: dict[str, Seed],
    allowed: set[str],
    offset: int = 0,
) -> list[Candidate]:
    out: list[Candidate] = []
    for raw in raw_items:
        seed_id = str(raw.get("seed_id", "")).strip()
        seed = seeds.get(seed_id)
        question = " ".join(str(raw.get("question", "")).split())
        answer = str(raw.get("answer", "")).strip()
        vt, value, problem = parse_value(
            str(raw.get("value_type", "text")), str(raw.get("value_json", "null"))
        )
        local_id = f"t4-{offset + len(out) + 1:03d}"
        if seed is None:
            cand = Candidate(
                local_id,
                "T4",
                question or "(empty)",
                answer or "(empty)",
                value,
                vt,
                [],
                ["graph", "vector"],
                meta={"seed_id": seed_id},
            )
            cand.reject("postcheck", "NOT_SUPPORTED", f"unknown seed id {seed_id!r}")
            out.append(cand)
            continue
        cand_spans: dict[str, list[str]] = {}
        quotes = {
            "old": str(raw.get("quote_old", "")).strip(),
            "new": str(raw.get("quote_new", "")).strip(),
        }
        located: list[str] = []
        missing = []
        version_meta = [v.meta() for v in seed.versions]
        for label, quote in quotes.items():
            if not quote:
                continue
            # The same lookup `cardpilot golden remap` repeats after re-chunking.
            where = quote_sources(seed.kind, version_meta, label)
            match = match_quote(corpus, quote, where)
            if match.chunk_ids:
                located.extend(h for h in match.chunk_ids if h not in located)
                if match.status == "spans":
                    spans = cand_spans.setdefault("spans", [])
                    spans.append(label)
            else:
                missing.append(label)
        chunk_ids = located or seed.chunk_pool[:2]
        meta: dict[str, Any] = {
            "seed_id": seed.seed_id,
            "seed_kind": seed.kind,
            "seed_hint": seed.hint,
            "change_date": seed.change_date.isoformat() if seed.change_date else None,
            "versions": version_meta,
            "support_quotes": quotes,
            "support_quote": quotes["new"] or quotes["old"],
            **seed.extra,
        }
        as_of = str(raw.get("as_of_date", "")).strip()
        if as_of:
            try:
                date.fromisoformat(as_of)
                meta["as_of_date"] = as_of
            except ValueError:
                meta["as_of_date_raw"] = as_of
        cand = Candidate(
            local_id=local_id,
            type="T4",
            question=question or "(empty)",
            answer=answer or "(empty)",
            value=value,
            value_type=vt,
            evidence_ids=[*seed.kg_ids, *(chunk_evidence_id(c) for c in chunk_ids)],
            stores=list(seed.stores),
            meta=meta,
            support_text="\n".join(v.text for v in seed.versions),
        )
        if problem:
            cand.flag("value_coerced")
            cand.meta["value_problem"] = problem
        if cand_spans:
            cand.flag("quote_spans_chunks")
            cand.meta["quote_spans"] = cand_spans["spans"]
        if "as_of_date_raw" in meta:
            cand.flag("bad_as_of_date")
        if seed_id not in allowed:
            cand.flag("seed_outside_assignment")
        if missing:
            cand.reject(
                "postcheck",
                "NOT_SUPPORTED",
                f"quote_{'/'.join(missing)} not found in the seed's documents",
            )
        if not quotes["old"] and not quotes["new"]:
            cand.reject("postcheck", "NOT_SUPPORTED", "no supporting quote")
        if not question or not answer:
            cand.reject("postcheck", "NOT_SUPPORTED", "empty question or answer")
        out.append(cand)
    return out


def critic_view(c: Candidate) -> str:
    return render_for_critic(
        c,
        {
            "seed_id": c.meta.get("seed_id"),
            "as_of_date": c.meta.get("as_of_date"),
            "quote_old": c.meta.get("support_quotes", {}).get("old"),
            "quote_new": c.meta.get("support_quotes", {}).get("new"),
        },
    )


def build_t4(
    client: LLMClient,
    corpus: Corpus,
    correspondences_path: Path,
    stats: CallStats | None = None,
    *,
    clauses: _Clauses | None = None,
) -> tuple[DraftResult, list[str], dict[str, int]]:
    """Returns (result, skipped-seed notes, seeds per kind)."""
    stats = stats or CallStats()
    clauses = clauses or _Clauses.load()
    correspondences = load_correspondences(correspondences_path)
    seeds, skipped = build_seeds(corpus, clauses, correspondences)
    kinds: dict[str, int] = {}
    for s in seeds:
        kinds[s.kind] = kinds.get(s.kind, 0) + 1
    log.info("T4 seeds per kind %s; skipped %s", kinds, skipped)
    candidates = generate(client, corpus, seeds, stats)
    critique(client, "T4", [(context(corpus, seeds), candidates)], render=critic_view, stats=stats)
    ids = prompt_ids(
        "golden_t4_generator_system",
        "golden_t4_generator",
        "golden_critic_system",
        "golden_critic",
        "golden_critic_rules_t4",
    )
    roles = {r: client.settings.role(r).model_dump() for r in ("generator", "critic")}
    for c in candidates:
        c.meta["prompts"] = ids
        c.meta["roles"] = roles
    ordered = sorted(candidates, key=lambda c: (c.rejected, c.local_id))
    graph_keys: Callable[[str], bool] = clauses.has
    return finalize("T4", ordered, corpus, graph_keys=graph_keys), skipped, kinds
