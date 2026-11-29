"""Re-derive chunk evidence ids from verbatim support quotes (``cardpilot golden remap``).

Structural chunk ids are ordinal-based, so re-chunking a document shifts them. The stable part
of a T1/T4 gold label is the verbatim quote (``meta.support_quote`` for T1,
``meta.support_quotes.{old,new}`` for T4) and the clause keys (``kg:Clause:<key>``), so this
module recomputes every ``chunk:`` evidence id from the quotes against the current chunk files
and leaves graph ids, qids and everything else as they are.

For each quote, the structural chunks of the item's documents whose text contains it (in
:func:`~cardpilot.evaluation.golden.corpus.squash` form) are found:

* exactly one: that chunk;
* none: the quote may run across a chunk boundary, so the chunks holding its head and tail are
  used (status ``spans``) when the concatenated document contains it, else ``missing``;
* more than one: ``ambiguous`` (the old id is kept if it is among them, else all matches).

Anything but ``ok`` is flagged on the item (``meta.remap``) and reported. T1's
``meta.span_chunk_ids`` (structural and fixed chunks containing the quote) and T4's
chunk-based version anchors are refreshed too.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from cardpilot.agent.state import chunk_evidence_id, parse_evidence_id
from cardpilot.evaluation.golden.corpus import Corpus, squash
from cardpilot.evaluation.schema import GoldenItem, QuestionType, load_golden, save_golden

Status = Literal["ok", "spans", "missing", "ambiguous"]

EXTRA_SOURCES = {"a": ["rbi-cc-dc-amendment-2026"], "c": ["rbi-cc-dc-md-2022-amendment-2024"]}


@dataclass
class QuoteMatch:
    status: Status
    chunk_ids: list[str]


def match_quote(
    corpus: Corpus, quote: str, source_ids: Sequence[str], previous: Sequence[str] = ()
) -> QuoteMatch:
    needle = squash(quote)
    if not needle:
        return QuoteMatch("missing", [])
    structural = [c.chunk_id for c in corpus.structural if c.source_id in set(source_ids)]
    hits = corpus.chunks_containing(quote, within=structural)
    per_source: dict[str, int] = {}
    for h in hits:
        source = corpus.get(h).source_id
        per_source[source] = per_source.get(source, 0) + 1
    if hits and max(per_source.values()) == 1:  # one chunk per document (old and new texts
        return QuoteMatch("ok", hits)  # can legitimately repeat a sentence)
    if hits:
        kept = [h for h in hits if h in previous]
        return QuoteMatch("ambiguous", kept or hits)
    spanning = corpus.locate(quote, [], source_ids)
    if spanning:
        return QuoteMatch("spans", spanning)
    return QuoteMatch("missing", [])


@dataclass
class RemapReport:
    items: int = 0
    changed: int = 0
    issues: list[dict[str, Any]] = field(default_factory=list)


def _quotes(item: GoldenItem) -> list[tuple[str, str]]:
    """(label, quote) pairs: T4's old/new quotes, or T1's single support quote."""
    if item.type == "T4":
        quotes = item.meta.get("support_quotes") or {}
        return [(k, quotes[k]) for k in ("old", "new") if quotes.get(k)]
    quote = item.meta.get("support_quote")
    return [("support", quote)] if isinstance(quote, str) and quote else []


def _sources(item: GoldenItem) -> list[str]:
    sources = list(item.source_ids)
    for v in item.meta.get("versions") or []:
        if isinstance(v, dict) and v.get("source_id"):
            sources.append(str(v["source_id"]))
    sources += EXTRA_SOURCES.get(str(item.meta.get("seed_kind", "")), [])
    return list(dict.fromkeys(sources))


def quote_sources(kind: str, versions: Sequence[Any], label: str) -> list[str]:
    """Documents a T4 quote (``label`` = old/new) is looked up in: that version's document(s),
    all versions' documents when no version carries the label (card notices), plus the
    amendment that prints the text (2026 Amendment for kind a's new text; the 2024 annex for
    kind c)."""
    rows = [v for v in versions if isinstance(v, dict)]
    sources = [str(v["source_id"]) for v in rows if v.get("label") == label]
    if not sources:
        sources = [str(v["source_id"]) for v in rows if v.get("source_id")]
    if kind == "a" and label == "new":
        sources += EXTRA_SOURCES["a"]
    if kind == "c":
        sources += EXTRA_SOURCES["c"]
    return list(dict.fromkeys(sources))


def remap_item(item: GoldenItem, corpus: Corpus) -> tuple[GoldenItem, list[dict[str, Any]]]:
    """The item with chunk evidence recomputed from its quotes, and its issues."""
    quotes = _quotes(item)
    if not quotes:
        return item, []
    old_chunks = [
        parse_evidence_id(e).key for e in item.gold.evidence_ids if e.startswith("chunk:")
    ]
    graph_ids = [e for e in item.gold.evidence_ids if not e.startswith("chunk:")]
    sources = _sources(item)
    chunk_ids: list[str] = []
    statuses: list[dict[str, Any]] = []
    for label, quote in quotes:
        where = (
            quote_sources(
                str(item.meta.get("seed_kind", "")), item.meta.get("versions") or [], label
            )
            if item.type == "T4"
            else sources
        )
        m = match_quote(corpus, quote, where or sources, old_chunks)
        statuses.append({"status": m.status, "chunk_ids": m.chunk_ids, "quote": quote[:120]})
        chunk_ids.extend(c for c in m.chunk_ids if c not in chunk_ids)
    if not chunk_ids:  # nothing located: keep the old ids rather than dropping the evidence
        chunk_ids = old_chunks
    meta = dict(item.meta)
    issues = [s for s in statuses if s["status"] != "ok"]
    meta["remap"] = {"statuses": [s["status"] for s in statuses]}
    if item.type == "T1":
        meta["chunk_id"] = chunk_ids[0] if chunk_ids else meta.get("chunk_id")
        meta["span_chunk_ids"] = corpus.chunks_containing(quotes[0][1], source_ids=sources)
    if item.type == "T4":
        meta["versions"] = [_refresh_version(v, corpus) for v in meta.get("versions") or []]
    gold = item.gold.model_copy(
        update={"evidence_ids": [*graph_ids, *(chunk_evidence_id(c) for c in chunk_ids)]}
    )
    new = item.model_copy(update={"gold": gold, "meta": meta})
    return new, [{"qid": item.qid, **s} for s in issues]


def _refresh_version(version: Any, corpus: Corpus) -> Any:
    if not isinstance(version, dict) or not version.get("text_head"):
        return version
    hits = corpus.chunks_containing(
        str(version["text_head"]),
        within=[c.chunk_id for c in corpus.structural if c.source_id == version.get("source_id")],
    )
    return {**version, "chunk_ids": hits or version.get("chunk_ids", [])}


def remap_file(path: Path, corpus: Corpus, *, write: bool = True) -> RemapReport:
    report = RemapReport()
    if not path.exists():
        return report
    items = load_golden(path)
    out = []
    for item in items:
        new, issues = remap_item(item, corpus)
        report.items += 1
        if new.gold.evidence_ids != item.gold.evidence_ids:
            report.changed += 1
        report.issues.extend({"file": path.name, **i} for i in issues)
        out.append(new)
    if write:
        save_golden(path, out)
    return report


def remap_draft(
    out_dir: Path,
    corpus: Corpus,
    types: Sequence[QuestionType] = ("T1", "T4"),
    *,
    write: bool = True,
) -> dict[str, RemapReport]:
    reports = {}
    for qtype in types:
        for name in (f"{qtype.lower()}.jsonl", f"rejected_{qtype.lower()}.jsonl"):
            reports[name] = remap_file(out_dir / name, corpus, write=write)
    return reports
