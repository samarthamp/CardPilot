"""Experiment E0: the retrieval ablation.

E0 makes **no LLM calls**. It runs every vector-retrieval configuration over the golden items
that carry a verbatim support quote and scores the ranked chunk lists:

* **Factors:** mode ∈ {bm25, dense, hybrid} × rerank ∈ {off, on} × chunker ∈ {structural, fixed}
  × embedder ∈ {bge-base, qwen3-0.6b}. BM25 does not use the embedder (its sparse vectors are the
  same in every collection), so BM25 (± rerank) runs once per chunker, labelled embedder ``any``.
  That gives 2 × (2 + 2 × 4) = 20 configurations.
* **Metrics** at k ∈ {1, 3, 5, 10}: recall@k, hit@k, precision@k, nDCG@k and MRR (over the top
  10), with Wilson CIs for hit rates, percentile-bootstrap and cluster-robust (by source
  document) CIs for nDCG@10, and latency p50/p95 for query encoding, search and reranking.
* **Planned comparisons** (paired on items): hybrid vs dense, hybrid vs bm25, +rerank vs not,
  structural vs fixed, each later embedder vs the first. Paired bootstrap and cluster-robust CIs
  on per-item nDCG@10 (and bootstrap on MRR); exact McNemar on hit@5, Holm-adjusted over every
  planned comparison of a slice.

**Relevance (no hand labels).** The gold unit of an item is its support quote: T1's
``meta.support_quote`` (the verbatim answer span), T4's ``meta.support_quotes`` (old and new
version; an empty one is skipped). A retrieved chunk is relevant when its text contains the quote,
compared in :func:`~cardpilot.evaluation.golden.corpus.squash` form (lower case, letters and digits
only: PDF line breaks, hyphenation and quote characters never break a match). The same rule
judges chunks of either chunker, so structural and fixed chunks are scored on equal terms.

*Which documents may supply the quote* (``--relevance``; computed at scoring time, so every mode
comes from the same cached retrievals). About half the draft T1 quotes occur word for word in more
than one document, mostly 2025-Directions text repeated in the superseded 2022 Master Direction.

* ``in-force`` (**the default**): for T1 and other current-rule items, a chunk counts only if its
  document is one of the item's own ``source_ids`` or is *in force* on the item's as-of date
  (``meta.as_of_date``, else ``DEFAULT_AS_OF`` = 2026-11-21). Reason: a copy of the answer in a
  superseded regulation is not a correct source for a question about today's rules; a copy in
  another current document (an MITC repeating the fee schedule) is. A document is out of force
  on date D if another manifest document lists it in ``supersedes`` and that document's
  ``effective_from`` ≤ D, or if it ``amends`` an out-of-force document (so the 2022 Master
  Direction and its 2024 amendment are out of force on 2026-11-21); a document whose
  ``effective_from`` is after D is not yet in force (the 2026 amendment, from 2027-04-01), except
  that an item's own sources always count. **T4 items keep ``any``**: their quotes are
  version-specific and the old version is the point of the question.
* ``same-source``: only the item's own ``source_ids`` (all types).
* ``any``: a verbatim copy in any document counts (all types).

*Spanning rule.* When no chunk of a chunker contains the whole quote (it straddles a chunk
boundary, or a page header was parsed into its middle), a chunk of that chunker from one of the
item's source documents is relevant if it contains a contiguous piece of the quote at least
``SPAN_MIN_FRACTION`` (60%) of its squashed length and at least ``SPAN_MIN_CHARS`` long. Why 60%:

* more than half, so across one boundary of non-overlapping (structural) chunks at most one
  side qualifies: the quote has a single "home" chunk and never earns double credit;
* fixed chunks overlap by 200 characters (``FIXED_OVERLAP_CHARS``, about 170 in squashed form,
  call it o). A quote not wholly inside one window is longer than o, and the window holding its
  larger piece holds at least (L + o) / 2 of its L characters, which is ≥ 0.6 L whenever
  L ≤ 5 o (≈ 850 characters, far above the longest draft quote, 233): every fixed-chunked quote
  stays reachable;
* the margin over 50% absorbs PDF noise (headers, footers) without crediting a chunk that holds
  only a fragment of the answer.

A quote with no qualifying chunk in a chunker is *unreachable* there and scores 0 (the chunker cut
the answer); counts are reported. Within an item, each quote is credited once, at the first rank
that covers it (:mod:`cardpilot.evaluation.metrics` with a resolver chunk id → quote ids), so for T1
(one quote) recall@k = hit@k, and for T4 recall@k is the share of versions found.

**Caching.** Searches return the top ``candidate_pool`` (30) points once per (chunker, embedder,
mode, question); the no-rerank configuration keeps the top 10 of them (identical to a k = 10
query: the hybrid prefetch limit is the pool either way, and dense search over ~1.2k points is
exact), and the rerank configuration re-scores all 30. Each search and each reranking is cached
in ``evals/results/e0/cache/retrieval.jsonl``, keyed by the configuration, the question, the
models (id, pinned revision, query prompt) and an index fingerprint (sha256 of the chunk file and
the collection's point count). Re-runs, and the later run on the frozen set, only compute what is
missing, and load a model only if something it is needed for is missing.

**Latency** is measured per query (encode, search and rerank separately) after an untimed
warm-up query per model, so model loading and CUDA start-up never land in p95. Cached results
keep the timings measured when they were computed.

**Memory.** Work is grouped by model: BM25 first (no torch model), then each embedder in turn
(released before the next is loaded, so two embedders are never resident together), and the
cross-encoder last, alone, over the cached candidate lists.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
import os
import resource
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final, Literal, Protocol

from cardpilot.config import REPO_ROOT
from cardpilot.ingest.chunk import Chunk, Strategy
from cardpilot.ingest.manifest import Source
from cardpilot.paths import CHUNKS_DIR
from cardpilot.retrieval.vector import Mode

from .golden.corpus import squash
from .metrics import percentile, retrieval_scores
from .schema import GoldenItem, QuestionType, golden_sha256, load_golden
from .stats import (
    bootstrap_mean,
    cluster_robust_mean,
    cluster_robust_paired_diff,
    holm_adjust,
    mcnemar_exact,
    paired_bootstrap_diff,
    wilson_interval,
)

log = logging.getLogger(__name__)

E0_DIR: Final = REPO_ROOT / "evals" / "results" / "e0"
GOLDEN_DIR: Final = REPO_ROOT / "evals" / "golden"
DEFAULT_GOLDEN: Final = GOLDEN_DIR / "v1" / "questions.jsonl"
DEFAULT_CACHE: Final = E0_DIR / "cache" / "retrieval.jsonl"

CACHE_VERSION: Final = 1
KS: Final[tuple[int, ...]] = (1, 3, 5, 10)
MAX_K: Final = max(KS)
MCNEMAR_K: Final = 5
CANDIDATE_POOL: Final = 30
SPAN_MIN_FRACTION: Final = 0.6
SPAN_MIN_CHARS: Final = 20
STRATEGIES: Final[tuple[Strategy, ...]] = ("structural", "fixed")
MODES: Final[tuple[Mode, ...]] = ("bm25", "dense", "hybrid")
SLICES: Final[tuple[QuestionType, ...]] = ("T1", "T4")
ANY_EMBEDDER: Final = "any"
WARM_UP_QUERY: Final = "credit card late payment fee"  # untimed first query per model

MatchRule = Literal["full", "span", "none"]
RelevanceMode = Literal["any", "same-source", "in-force"]
RELEVANCE_MODES: Final[tuple[RelevanceMode, ...]] = ("in-force", "same-source", "any")
DEFAULT_RELEVANCE: Final[RelevanceMode] = "in-force"
DEFAULT_AS_OF: Final = date(2026, 11, 21)  # "today" for every drafted question
VERSIONED_TYPES: Final[frozenset[str]] = frozenset({"T4"})  # keep `any` under in-force


class E0Error(RuntimeError):
    """E0 cannot run (unfrozen golden set, stale index, bad options)."""


# ---------------------------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SearchSpec:
    """One first-stage search: a chunker, a mode and (for dense/hybrid) an embedder."""

    strategy: Strategy
    mode: Mode
    embedder: str | None  # None for bm25: the ranking does not depend on the embedder

    def __post_init__(self) -> None:
        if (self.mode == "bm25") != (self.embedder is None):
            raise ValueError("bm25 takes no embedder; dense and hybrid need one")

    @property
    def label(self) -> str:
        return f"{self.strategy}/{self.embedder or ANY_EMBEDDER}/{self.mode}"


@dataclass(frozen=True)
class E0Config:
    """One E0 arm: a search, optionally followed by cross-encoder reranking of its pool."""

    spec: SearchSpec
    rerank: bool

    @property
    def label(self) -> str:
        return self.spec.label + ("+rerank" if self.rerank else "")

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "strategy": self.spec.strategy,
            "embedder": self.spec.embedder or ANY_EMBEDDER,
            "mode": self.spec.mode,
            "rerank": self.rerank,
        }


def plan_configs(
    strategies: Sequence[Strategy] = STRATEGIES,
    embedders: Sequence[str] = ("bge-base", "qwen3-0.6b"),
    modes: Sequence[Mode] = MODES,
    rerank: Sequence[bool] = (False, True),
) -> list[E0Config]:
    """The E0 grid. BM25 appears once per chunker (and rerank setting), not once per embedder."""
    configs: list[E0Config] = []
    for strategy in strategies:
        for mode in modes:
            names: Sequence[str | None] = [None] if mode == "bm25" else list(embedders)
            for name in names:
                for rr in rerank:
                    configs.append(E0Config(SearchSpec(strategy, mode, name), rr))
    return configs


def planned_pairs(configs: Sequence[E0Config]) -> list[tuple[str, str, str]]:
    """Planned comparisons ``(family, a, b)`` among the given configs; differences are a − b."""
    by_label = {c.label: c for c in configs}
    embedders = list(dict.fromkeys(c.spec.embedder for c in configs if c.spec.embedder))
    pairs: list[tuple[str, str, str]] = []

    def add(family: str, a: E0Config, b: E0Config) -> None:
        if a.label in by_label and b.label in by_label:
            pairs.append((family, a.label, b.label))

    for c in configs:
        s = c.spec
        if s.mode == "hybrid" and s.embedder:
            add(
                "hybrid vs dense",
                c,
                E0Config(SearchSpec(s.strategy, "dense", s.embedder), c.rerank),
            )
        if s.mode == "hybrid":
            add("hybrid vs bm25", c, E0Config(SearchSpec(s.strategy, "bm25", None), c.rerank))
        if c.rerank:
            add("rerank vs none", c, E0Config(s, False))
        if s.strategy == "structural":
            add(
                "structural vs fixed",
                c,
                E0Config(SearchSpec("fixed", s.mode, s.embedder), c.rerank),
            )
        if s.embedder and embedders and s.embedder != embedders[0]:
            base = E0Config(SearchSpec(s.strategy, s.mode, embedders[0]), c.rerank)
            add(f"{s.embedder} vs {embedders[0]}", c, base)
    return pairs


# ---------------------------------------------------------------------------------------------
# Relevance by support-quote containment
# ---------------------------------------------------------------------------------------------


def item_quotes(item: GoldenItem) -> list[str]:
    """The item's support quotes: T4 ``support_quotes`` (old, new) if any, else
    ``support_quote``. Empty quotes are dropped, and duplicates (in squashed form) kept once."""
    meta = item.meta
    raw: list[object] = []
    multi = meta.get("support_quotes")
    if isinstance(multi, Mapping):
        raw = [multi.get("old"), multi.get("new")]
    if not any(isinstance(q, str) and squash(q) for q in raw):
        raw = [meta.get("support_quote")]
    quotes: list[str] = []
    seen: set[str] = set()
    for q in raw:
        if isinstance(q, str) and (key := squash(q)) and key not in seen:
            seen.add(key)
            quotes.append(q)
    return quotes


def longest_piece(needle: str, haystack: str) -> int:
    """Length of the longest contiguous substring of ``needle`` that occurs in ``haystack``
    (binary search on the length: if a piece of length m occurs, so does one of m − 1)."""
    lo, hi = 0, len(needle)
    while lo < hi:
        m = (lo + hi + 1) // 2
        if any(needle[i : i + m] in haystack for i in range(len(needle) - m + 1)):
            lo = m
        else:
            hi = m - 1
    return lo


def span_threshold(quote_len: int) -> int:
    """Smallest piece (squashed characters) that makes a chunk relevant under the spanning rule."""
    return max(SPAN_MIN_CHARS, math.ceil(SPAN_MIN_FRACTION * quote_len))


@dataclass(frozen=True)
class _ChunkRow:
    chunk_id: str
    source_id: str
    squashed: str


class ChunkIndex:
    """The chunk texts of each chunker in squashed form, for containment checks."""

    def __init__(self, chunks: Iterable[Chunk]) -> None:
        self.rows: dict[str, list[_ChunkRow]] = defaultdict(list)
        self.text: dict[str, str] = {}
        for c in chunks:
            self.rows[c.strategy].append(_ChunkRow(c.chunk_id, c.source_id, squash(c.text)))
            self.text[c.chunk_id] = c.text

    @classmethod
    def load(cls, directory: Path = CHUNKS_DIR) -> ChunkIndex:
        chunks: list[Chunk] = []
        for strategy in STRATEGIES:
            path = directory / f"{strategy}.jsonl"
            if path.exists():
                with path.open(encoding="utf-8") as fh:
                    chunks.extend(Chunk.model_validate_json(line) for line in fh if line.strip())
        return cls(chunks)

    def count(self, strategy: str) -> int:
        return len(self.rows.get(strategy, []))


@dataclass(frozen=True)
class QuoteMatch:
    """Which chunks of each chunker cover one quote, and by which rule."""

    quote: str
    length: int  # squashed characters
    chunks: Mapping[str, tuple[str, ...]]  # strategy → covering chunk ids
    rule: Mapping[str, MatchRule]
    best_fraction: Mapping[str, float]  # largest piece / length (1.0 for a full match)
    # chunks that contain the whole quote but whose document is not allowed (not credited)
    excluded: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


def match_quote(
    quote: str,
    index: ChunkIndex,
    source_ids: Sequence[str],
    strategies: Sequence[str],
    *,
    allowed: frozenset[str] | None = None,
) -> QuoteMatch:
    """Covering chunks per chunker. ``allowed``: the documents whose full matches count
    (``None``: any document). Spanning matches always come from the item's own sources."""
    needle = squash(quote)
    sources = set(source_ids)
    chunks: dict[str, tuple[str, ...]] = {}
    rule: dict[str, MatchRule] = {}
    best: dict[str, float] = {}
    excluded: dict[str, tuple[str, ...]] = {}
    for strategy in strategies:
        rows = index.rows.get(strategy, [])
        own = [r for r in rows if not sources or r.source_id in sources]
        containing = [r for r in rows if needle in r.squashed]
        full = tuple(r.chunk_id for r in containing if allowed is None or r.source_id in allowed)
        excluded[strategy] = tuple(r.chunk_id for r in containing if r.chunk_id not in full)
        if full:
            chunks[strategy], rule[strategy], best[strategy] = full, "full", 1.0
            continue
        pool = own
        threshold = span_threshold(len(needle))
        pieces = [(longest_piece(needle, r.squashed), r.chunk_id) for r in pool]
        hits = tuple(cid for size, cid in pieces if size >= threshold)
        chunks[strategy] = hits
        rule[strategy] = "span" if hits else "none"
        best[strategy] = max((size for size, _ in pieces), default=0) / max(len(needle), 1)
    return QuoteMatch(quote, len(needle), chunks, rule, best, excluded)


def out_of_force(sources: Sequence[Source], on: date) -> frozenset[str]:
    """Documents superseded by a document effective on or before ``on``, plus (transitively)
    the documents amending them. A superseding document without a date counts as effective."""
    out = {
        old
        for s in sources
        if s.effective_from is None or s.effective_from <= on
        for old in s.supersedes
    }
    changed = True
    while changed:
        changed = False
        for s in sources:
            if s.id not in out and any(a in out for a in s.amends):
                out.add(s.id)
                changed = True
    return frozenset(out)


def in_force(sources: Sequence[Source], on: date) -> frozenset[str]:
    """Manifest documents in force on ``on``: not out of force and already effective."""
    gone = out_of_force(sources, on)
    return frozenset(
        s.id
        for s in sources
        if s.id not in gone and (s.effective_from is None or s.effective_from <= on)
    )


def item_as_of(item: GoldenItem) -> date:
    raw = item.meta.get("as_of_date")
    if isinstance(raw, str):
        try:
            return date.fromisoformat(raw)
        except ValueError:
            pass
    return DEFAULT_AS_OF


def allowed_sources(
    item: GoldenItem,
    mode: RelevanceMode,
    sources: Sequence[Source],
    known: Iterable[str] = (),
) -> frozenset[str] | None:
    """The documents whose verbatim copies count for this item (``None``: any).

    ``known`` are the corpus's document ids; one missing from the manifest (no dates to judge
    it by) counts as in force."""
    own = frozenset(item.source_ids)
    if mode == "any" or not own:
        return None
    if mode == "same-source":
        return own
    if item.type in VERSIONED_TYPES:
        return None
    listed = {s.id for s in sources}
    unlisted = frozenset(k for k in known if k not in listed)
    return own | in_force(sources, item_as_of(item)) | unlisted


@dataclass(frozen=True)
class ItemRelevance:
    """The gold of one item: one unit per quote (``quote:<i>``) and the chunks that cover it."""

    item: GoldenItem
    quotes: tuple[QuoteMatch, ...]
    chunk_sources: Mapping[str, str] = field(default_factory=dict)

    @property
    def qid(self) -> str:
        return self.item.qid

    @property
    def gold(self) -> list[str]:
        return [f"quote:{i}" for i in range(len(self.quotes))]

    def covering(self, strategy: str) -> dict[str, list[str]]:
        """chunk id → the quote units it covers, for this chunker."""
        out: dict[str, list[str]] = defaultdict(list)
        for i, q in enumerate(self.quotes):
            for cid in q.chunks.get(strategy, ()):
                out[cid].append(f"quote:{i}")
        return dict(out)

    def resolver(self, strategy: str) -> Callable[[str], list[str]]:
        table = self.covering(strategy)
        return lambda chunk_id: table.get(chunk_id, [])

    def uses_span(self, strategy: str) -> bool:
        return any(q.rule.get(strategy) == "span" for q in self.quotes)

    def unreachable(self, strategy: str) -> bool:
        return any(q.rule.get(strategy) == "none" for q in self.quotes)

    def excluded_copies(self) -> int:
        """Chunks (both chunkers) holding a whole quote but not credited (document not allowed)."""
        return sum(len(ids) for q in self.quotes for ids in q.excluded.values())

    def outside_sources(self) -> bool:
        """Whether some covering chunk comes from a document not in the item's ``source_ids``."""
        own = set(self.item.source_ids)
        if not own:
            return False
        return any(
            self.chunk_sources.get(cid, "") not in own
            for q in self.quotes
            for ids in q.chunks.values()
            for cid in ids
        )


def build_relevance(
    items: Sequence[GoldenItem],
    index: ChunkIndex,
    strategies: Sequence[str] = STRATEGIES,
    *,
    relevance: RelevanceMode = "any",
    manifest: Sequence[Source] = (),
) -> tuple[list[ItemRelevance], list[GoldenItem]]:
    """Relevance for every item with a support quote; returns (usable, items without one).
    ``manifest`` (the source manifest) is needed for ``relevance="in-force"``."""
    sources = {r.chunk_id: r.source_id for rows in index.rows.values() for r in rows}
    known = set(sources.values())
    usable: list[ItemRelevance] = []
    excluded: list[GoldenItem] = []
    for item in items:
        quotes = item_quotes(item)
        if not quotes:
            excluded.append(item)
            continue
        allowed = allowed_sources(item, relevance, manifest, known)
        matches = tuple(
            match_quote(q, index, item.source_ids, strategies, allowed=allowed) for q in quotes
        )
        usable.append(ItemRelevance(item, matches, sources))
    return usable, excluded


# ---------------------------------------------------------------------------------------------
# Retrieval cache
# ---------------------------------------------------------------------------------------------


def cache_key(payload: Mapping[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def search_key(
    spec: SearchSpec,
    query: str,
    pool: int,
    fingerprint: Mapping[str, Any],
    models: Mapping[str, Any],
) -> str:
    """Cache key of one first-stage search. BM25 keys carry no embedder, so one BM25 result
    serves every embedder's configurations."""
    return cache_key(
        {
            "v": CACHE_VERSION,
            "stage": "search",
            "strategy": spec.strategy,
            "mode": spec.mode,
            "embedder": spec.embedder,
            "pool": pool,
            "query": query,
            "index": dict(fingerprint),
            "models": dict(models),
        }
    )


def rerank_key(base_key: str, query: str, reranker: Mapping[str, Any]) -> str:
    return cache_key(
        {"v": CACHE_VERSION, "stage": "rerank", "base": base_key, "query": query, **reranker}
    )


class RetrievalCache:
    """Append-only JSONL of search and rerank results, keyed by :func:`cache_key` (last wins).
    ``path=None`` keeps it in memory only."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._entries: dict[str, dict[str, Any]] = {}
        if path is not None and path.exists():
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:  # a torn last line from a killed run
                        continue
                    if isinstance(entry, dict) and "key" in entry:
                        self._entries[str(entry["key"])] = entry

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: str) -> dict[str, Any] | None:
        return self._entries.get(key)

    def put(self, entry: dict[str, Any]) -> None:
        self._entries[str(entry["key"])] = entry
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
                fh.flush()


# ---------------------------------------------------------------------------------------------
# Backends: the real one (Qdrant + local models) and, in tests, fakes
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SearchOutcome:
    chunk_ids: list[str]
    scores: list[float]
    encode_ms: float
    search_ms: float


class Backend(Protocol):
    def fingerprint(self, spec: SearchSpec) -> dict[str, Any]: ...

    def model_fields(self, spec: SearchSpec) -> dict[str, Any]: ...

    def reranker_fields(self) -> dict[str, Any]: ...

    def search(self, spec: SearchSpec, query: str, pool: int) -> SearchOutcome: ...

    def load_reranker(self) -> None: ...

    def rerank(self, query: str, chunk_ids: Sequence[str]) -> list[float]: ...

    def release(self, embedder: str | None) -> None: ...

    def release_reranker(self) -> None: ...


def rerank_order(scores: Sequence[float]) -> list[int]:
    """Positions by descending score, ties by first-stage rank: the order
    :meth:`cardpilot.retrieval.vector.VectorRetriever.search` uses."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _free_torch() -> None:
    gc.collect()
    if "torch" in sys.modules:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class QdrantBackend:
    """Searches the Qdrant collections with :class:`~cardpilot.retrieval.vector.VectorRetriever`
    (models load lazily on the first search that needs them) and reranks with the configured
    cross-encoder; chunk texts for reranking come from the chunk files (the payload's text)."""

    def __init__(self, index: ChunkIndex, chunks_dir: Path = CHUNKS_DIR) -> None:
        from cardpilot.config import get_settings
        from cardpilot.stores.qdrant import get_client

        self.settings = get_settings().retrieval
        self.client = get_client(self.settings.qdrant_url)
        self.index = index
        self.chunks_dir = chunks_dir
        self.bm25_embedder = next(iter(self.settings.embedders))
        self._fingerprints: dict[str, dict[str, Any]] = {}
        self._retrievers: dict[SearchSpec, Any] = {}

    def _collection(self, spec: SearchSpec) -> str:
        from cardpilot.stores.qdrant import collection_name

        return collection_name(spec.strategy, spec.embedder or self.bm25_embedder)

    def fingerprint(self, spec: SearchSpec) -> dict[str, Any]:
        name = self._collection(spec)
        if name not in self._fingerprints:
            if not self.client.collection_exists(name):
                raise E0Error(f"Qdrant collection {name} not found; run `cardpilot index` first")
            points = self.client.get_collection(name).points_count
            chunks = self.index.count(spec.strategy)
            if points != chunks:
                raise E0Error(
                    f"{name} has {points} points but {spec.strategy}.jsonl has {chunks} chunks; "
                    "the index is stale (rebuild it with `cardpilot index`)"
                )
            path = self.chunks_dir / f"{spec.strategy}.jsonl"
            self._fingerprints[name] = {"chunks_sha256": file_sha256(path), "points": points}
        return self._fingerprints[name]

    def model_fields(self, spec: SearchSpec) -> dict[str, Any]:
        from cardpilot.retrieval.embed import PROMPTS, pinned_revision

        fields: dict[str, Any] = {}
        if spec.mode != "dense":
            sparse = self.settings.sparse
            fields["sparse"] = f"{sparse}@{pinned_revision(sparse)}"
        if spec.embedder is not None:
            model_id = self.settings.embedders[spec.embedder]
            fields["dense"] = f"{model_id}@{pinned_revision(model_id)}"
            fields["query_prompt"] = PROMPTS[model_id].query
            fields["max_seq_length"] = self.settings.max_seq_length
        return fields

    def reranker_fields(self) -> dict[str, Any]:
        from cardpilot.retrieval.embed import pinned_revision

        model_id = self.settings.reranker
        return {
            "reranker": f"{model_id}@{pinned_revision(model_id)}",
            "max_length": self.settings.max_seq_length,
        }

    def search(self, spec: SearchSpec, query: str, pool: int) -> SearchOutcome:
        from cardpilot.retrieval.vector import VectorConfig, VectorRetriever

        retriever = self._retrievers.get(spec)
        if retriever is None:
            config = VectorConfig(
                strategy=spec.strategy,
                embedder=spec.embedder or self.bm25_embedder,
                mode=spec.mode,
                rerank=False,
                k=pool,
                candidate_pool=pool,
            )
            retriever = VectorRetriever.from_settings(config, self.client)
            retriever.search(WARM_UP_QUERY)  # untimed: loads the models, warms CUDA kernels
            self._retrievers[spec] = retriever
        result = retriever.search(query)
        return SearchOutcome(
            chunk_ids=[h.chunk_id for h in result.hits],
            scores=[h.score for h in result.hits],
            encode_ms=result.encode_ms,
            search_ms=result.search_ms,
        )

    def load_reranker(self) -> None:
        from cardpilot.retrieval.embed import get_reranker

        get_reranker().score(WARM_UP_QUERY, [WARM_UP_QUERY])  # load and warm up, untimed

    def rerank(self, query: str, chunk_ids: Sequence[str]) -> list[float]:
        from cardpilot.retrieval.embed import get_reranker

        return get_reranker().score(query, [self.index.text[cid] for cid in chunk_ids])

    def release(self, embedder: str | None) -> None:
        """Drop the retrievers (and the process-wide instance) of this embedder."""
        if embedder is None:
            return
        for spec in [s for s in self._retrievers if s.embedder == embedder]:
            del self._retrievers[spec]
        from cardpilot.retrieval.embed import get_embedder

        get_embedder.cache_clear()
        _free_torch()

    def release_reranker(self) -> None:
        from cardpilot.retrieval.embed import get_reranker

        get_reranker.cache_clear()
        _free_torch()


# ---------------------------------------------------------------------------------------------
# Running the retrievals
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Retrieved:
    """A ranked chunk list for one (config, question), with its timings."""

    chunk_ids: list[str]
    encode_ms: float
    search_ms: float
    rerank_ms: float
    cached: bool

    @property
    def total_ms(self) -> float:
        return self.encode_ms + self.search_ms + self.rerank_ms


@dataclass
class RetrievalStats:
    searches_run: int = 0
    searches_cached: int = 0
    reranks_run: int = 0
    reranks_cached: int = 0


def _group_order(specs: Iterable[SearchSpec]) -> list[str | None]:
    """BM25 (no dense model) first, then the embedders in first-seen order."""
    names = list(dict.fromkeys(s.embedder for s in specs))
    return sorted(names, key=lambda n: (n is not None, names.index(n)))


def collect_retrievals(
    questions: Mapping[str, str],
    configs: Sequence[E0Config],
    backend: Backend,
    cache: RetrievalCache,
    *,
    pool: int = CANDIDATE_POOL,
    refresh: bool = False,
    stats: RetrievalStats | None = None,
) -> dict[tuple[str, str], Retrieved]:
    """Ranked lists for every (config label, qid), from the cache where possible.

    ``questions`` maps qid → question text. Searches run grouped by embedder (releasing each
    before the next); reranking runs last over the cached candidate pools.
    """
    stats = stats if stats is not None else RetrievalStats()
    specs = list(dict.fromkeys(c.spec for c in configs))
    base: dict[tuple[SearchSpec, str], tuple[str, dict[str, Any], bool]] = {}

    for group in _group_order(specs):
        loaded = False
        for spec in (s for s in specs if s.embedder == group):
            fingerprint = backend.fingerprint(spec)
            models = backend.model_fields(spec)
            for qid, query in questions.items():
                key = search_key(spec, query, pool, fingerprint, models)
                entry = None if refresh else cache.get(key)
                if entry is None:
                    outcome = backend.search(spec, query, pool)
                    loaded = True
                    entry = {
                        "key": key,
                        "stage": "search",
                        "label": spec.label,
                        "query": query,
                        "chunk_ids": outcome.chunk_ids,
                        "scores": outcome.scores,
                        "encode_ms": outcome.encode_ms,
                        "search_ms": outcome.search_ms,
                        "rerank_ms": 0.0,
                        "created": datetime.now(UTC).isoformat(timespec="seconds"),
                    }
                    cache.put(entry)
                    stats.searches_run += 1
                    base[(spec, qid)] = (key, entry, False)
                else:
                    stats.searches_cached += 1
                    base[(spec, qid)] = (key, entry, True)
            log.info("e0: %s done", spec.label)
        if loaded and group is not None:
            backend.release(group)

    out: dict[tuple[str, str], Retrieved] = {}
    for config in (c for c in configs if not c.rerank):
        for qid in questions:
            _, entry, cached = base[(config.spec, qid)]
            out[(config.label, qid)] = Retrieved(
                list(entry["chunk_ids"]), entry["encode_ms"], entry["search_ms"], 0.0, cached
            )

    rerank_configs = [c for c in configs if c.rerank]
    if rerank_configs:
        reranker = backend.reranker_fields()
        loaded = False
        for config in rerank_configs:
            for qid, query in questions.items():
                key, entry, base_cached = base[(config.spec, qid)]
                rkey = rerank_key(key, query, reranker)
                rentry = None if refresh else cache.get(rkey)
                if rentry is None:
                    if not loaded:
                        backend.load_reranker()
                        loaded = True
                    ids = list(entry["chunk_ids"])
                    start = time.perf_counter()
                    scores = backend.rerank(query, ids) if ids else []
                    rerank_ms = (time.perf_counter() - start) * 1000.0
                    order = rerank_order(scores)
                    rentry = {
                        "key": rkey,
                        "stage": "rerank",
                        "label": config.label,
                        "query": query,
                        "chunk_ids": [ids[i] for i in order],
                        "scores": [scores[i] for i in order],
                        "rerank_ms": rerank_ms,
                        "created": datetime.now(UTC).isoformat(timespec="seconds"),
                    }
                    cache.put(rentry)
                    stats.reranks_run += 1
                    cached = False
                else:
                    stats.reranks_cached += 1
                    cached = base_cached
                out[(config.label, qid)] = Retrieved(
                    list(rentry["chunk_ids"]),
                    entry["encode_ms"],
                    entry["search_ms"],
                    float(rentry["rerank_ms"]),
                    cached,
                )
            log.info("e0: %s done", config.label)
        if loaded:
            backend.release_reranker()
    return out


# ---------------------------------------------------------------------------------------------
# Scoring and statistics
# ---------------------------------------------------------------------------------------------


def score_retrieved(
    chunk_ids: Sequence[str], rel: ItemRelevance, strategy: str
) -> dict[str, float]:
    """recall/precision/nDCG/hit at each k and MRR, over the top ``MAX_K`` chunks."""
    return retrieval_scores(
        list(chunk_ids)[:MAX_K], rel.gold, ks=KS, resolver=rel.resolver(strategy)
    )


def _ci(estimate: float, low: float, high: float) -> dict[str, float]:
    return {"estimate": estimate, "low": low, "high": high}


def _cluster_block(values: Sequence[float], clusters: Sequence[str]) -> dict[str, Any] | None:
    if len(set(clusters)) < 2:
        return None
    r = cluster_robust_mean(values, clusters)
    return {**_ci(r.estimate, r.low, r.high), "se": r.se, "n_clusters": r.n_clusters}


def _paired_cluster_block(
    a: Sequence[float], b: Sequence[float], clusters: Sequence[str]
) -> dict[str, Any] | None:
    if len(set(clusters)) < 2:
        return None
    r = cluster_robust_paired_diff(a, b, clusters)
    return {**_ci(r.estimate, r.low, r.high), "se": r.se, "n_clusters": r.n_clusters}


def config_summary(
    records: Sequence[Mapping[str, Any]],
    clusters: Sequence[str],
    *,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Means with CIs for one config on one slice (``records`` in qid order)."""
    n = len(records)
    scores = [r["scores"] for r in records]
    out: dict[str, Any] = {"n": n}
    for k in KS:
        hits = sum(int(s[f"hit@{k}"]) for s in scores)
        w = wilson_interval(hits, n)
        out[f"hit@{k}"] = _ci(w.estimate, w.low, w.high)
        out[f"recall@{k}"] = sum(s[f"recall@{k}"] for s in scores) / n
        out[f"precision@{k}"] = sum(s[f"precision@{k}"] for s in scores) / n
    for metric in ("mrr", "ndcg@10"):
        values = [s[metric] for s in scores]
        b = bootstrap_mean(values, n_resamples=n_resamples, seed=seed)
        out[metric] = _ci(b.estimate, b.low, b.high)
    out["ndcg@10_cluster"] = _cluster_block([s["ndcg@10"] for s in scores], clusters)
    out[f"hit@{MCNEMAR_K}_cluster"] = _cluster_block(
        [s[f"hit@{MCNEMAR_K}"] for s in scores], clusters
    )
    latency: dict[str, dict[str, float]] = {}
    for part in ("encode", "search", "rerank", "total"):
        values = [float(r["latency_ms"][part]) for r in records]
        latency[part] = {"p50": percentile(values, 0.5), "p95": percentile(values, 0.95)}
    out["latency_ms"] = latency
    out["n_unreachable"] = sum(bool(r["unreachable"]) for r in records)
    return out


def compare_pairs(
    pairs: Sequence[tuple[str, str, str]],
    records: Mapping[str, Sequence[Mapping[str, Any]]],
    clusters: Sequence[str],
    *,
    n_resamples: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Paired statistics for the planned comparisons, Holm-adjusting McNemar p over the list."""
    rows: list[dict[str, Any]] = []
    for family, a, b in pairs:
        ra, rb = records[a], records[b]
        if [r["qid"] for r in ra] != [r["qid"] for r in rb]:
            raise ValueError(f"{a} and {b} are not paired on the same items")
        row: dict[str, Any] = {"family": family, "a": a, "b": b, "n": len(ra)}
        for metric in ("ndcg@10", "mrr"):
            xa = [r["scores"][metric] for r in ra]
            xb = [r["scores"][metric] for r in rb]
            boot = paired_bootstrap_diff(xa, xb, n_resamples=n_resamples, seed=seed)
            row[f"diff_{metric}"] = _ci(boot.estimate, boot.low, boot.high)
            if metric == "ndcg@10":
                row["diff_ndcg@10_cluster"] = _paired_cluster_block(xa, xb, clusters)
        hit = f"hit@{MCNEMAR_K}"
        mc = mcnemar_exact(
            [bool(r["scores"][hit]) for r in ra], [bool(r["scores"][hit]) for r in rb]
        )
        row["mcnemar"] = {"metric": hit, "b": mc.b, "c": mc.c, "p": mc.p_value}
        rows.append(row)
    adjusted = holm_adjust([r["mcnemar"]["p"] for r in rows])
    for row, p in zip(rows, adjusted, strict=True):
        row["mcnemar"]["p_holm"] = p
    return rows


# ---------------------------------------------------------------------------------------------
# The experiment
# ---------------------------------------------------------------------------------------------


@dataclass
class E0Options:
    golden: list[Path] = field(default_factory=lambda: [DEFAULT_GOLDEN])
    sha256: str | None = None  # the freeze hash the golden items must have
    allow_unfrozen: bool = False
    types: tuple[QuestionType, ...] = SLICES
    limit: int | None = None  # first N items per type (qid order)
    strategies: tuple[Strategy, ...] = STRATEGIES
    embedders: tuple[str, ...] = ("bge-base", "qwen3-0.6b")
    modes: tuple[Mode, ...] = MODES
    rerank: tuple[bool, ...] = (False, True)
    pool: int = CANDIDATE_POOL
    tag: str | None = None
    out_dir: Path | None = None
    cache_path: Path | None = DEFAULT_CACHE
    refresh: bool = False
    n_resamples: int = 10_000
    seed: int = 0
    relevance: RelevanceMode = DEFAULT_RELEVANCE  # which documents may supply the quote

    @property
    def full_design(self) -> bool:
        return (
            self.limit is None
            and set(self.strategies) == set(STRATEGIES)
            and set(self.modes) == set(MODES)
            and set(self.rerank) == {False, True}
            and len(self.embedders) >= 2
        )


@dataclass(frozen=True)
class E0Report:
    output_dir: Path
    pilot: bool
    n_items: dict[str, int]
    n_configs: int
    stats: RetrievalStats
    summary: dict[str, Any]


def golden_tag(paths: Sequence[Path], *, frozen: bool, full: bool) -> str:
    """``v1`` for ``evals/golden/v1/questions.jsonl``; ``v1-draft-pilot`` for the drafts; a
    ``-partial`` suffix when the run covers less than the full design."""
    parent = Path(os.path.commonpath([p.resolve().parent for p in paths]))
    try:
        parts = list(parent.relative_to(GOLDEN_DIR.resolve()).parts)
    except ValueError:
        parts = [parent.name or "golden"]
    if len(paths) == 1 and paths[0].stem != "questions":
        parts.append(paths[0].stem)
    tag = "-".join(parts) or "golden"
    if not frozen:
        tag += "-pilot"
    if not full:
        tag += "-partial"
    return tag


def load_items(paths: Sequence[Path]) -> list[GoldenItem]:
    items: list[GoldenItem] = []
    for path in paths:
        if not path.exists():
            raise E0Error(f"golden file {path} not found")
        items.extend(load_golden(path))
    qids = [i.qid for i in items]
    if len(set(qids)) != len(qids):
        raise E0Error("duplicate qids across the golden files")
    return sorted(items, key=lambda i: i.qid)


def check_frozen(items: Sequence[GoldenItem], options: E0Options) -> tuple[str, bool]:
    """The items' freeze hash and whether it is the expected one; refuses unfrozen runs unless
    ``allow_unfrozen``. A file under a ``draft`` directory never counts as frozen."""
    actual = golden_sha256(items)
    is_draft = any("draft" in p.resolve().parts for p in options.golden)
    frozen = options.sha256 is not None and actual == options.sha256 and not is_draft
    if not frozen and not options.allow_unfrozen:
        if options.sha256 is None:
            reason = "no --sha256 (freeze hash) was given"
        elif is_draft:
            reason = "the golden file is a draft"
        else:
            reason = f"its sha256 is {actual}, not the frozen {options.sha256}"
        raise E0Error(
            f"refusing to run E0 on an unfrozen golden set: {reason}. "
            "Pass --allow-unfrozen for a pilot run."
        )
    return actual, frozen


def _peak_memory() -> dict[str, float | None]:
    rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # KiB on Linux
    vram: float | None = None
    if "torch" in sys.modules:
        from cardpilot.retrieval.embed import vram_peak_mib

        vram = vram_peak_mib()
    return {"rss_mib": round(rss_mib, 1), "vram_mib": None if vram is None else round(vram, 1)}


def run_e0(
    options: E0Options,
    *,
    backend: Backend | None = None,
    index: ChunkIndex | None = None,
    manifest: Sequence[Source] | None = None,
) -> E0Report:
    """Run (or re-score from the cache) E0 and write results.jsonl, summary.json, summary.md."""
    started = time.perf_counter()
    items = load_items(options.golden)
    golden_hash, frozen = check_frozen(items, options)
    pilot = not frozen

    wanted = [i for i in items if i.type in options.types]
    if options.limit is not None:
        per_type: dict[str, int] = defaultdict(int)
        limited: list[GoldenItem] = []
        for item in wanted:
            if per_type[item.type] < options.limit:
                per_type[item.type] += 1
                limited.append(item)
        wanted = limited

    index = index if index is not None else ChunkIndex.load()
    relevance, no_quote = build_relevance(
        wanted,
        index,
        options.strategies,
        relevance=options.relevance,
        manifest=_manifest() if manifest is None else manifest,
    )
    if not relevance:
        raise E0Error("no selected item carries a support quote")
    configs = plan_configs(options.strategies, options.embedders, options.modes, options.rerank)
    backend = backend if backend is not None else QdrantBackend(index)
    cache = RetrievalCache(options.cache_path)
    stats = RetrievalStats()
    questions = {r.qid: r.item.question for r in relevance}
    retrieved = collect_retrievals(
        questions, configs, backend, cache, pool=options.pool, refresh=options.refresh, stats=stats
    )

    tag = options.tag or golden_tag(options.golden, frozen=frozen, full=options.full_design)
    if options.relevance != DEFAULT_RELEVANCE and not options.tag:
        tag += f"-{options.relevance}"
    out_dir = options.out_dir or (E0_DIR / tag)

    records: list[dict[str, Any]] = []
    by_config_slice: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for config in configs:
        strategy = config.spec.strategy
        for rel in relevance:
            r = retrieved[(config.label, rel.qid)]
            record = {
                "exp": "E0",
                "golden_tag": tag,
                "pilot": pilot,
                "qid": rel.qid,
                "slice": rel.item.type,
                "cluster": rel.item.cluster_key("source"),
                **config.as_dict(),
                "retrieved": r.chunk_ids[:MAX_K],
                "relevant": sorted(rel.covering(strategy)),
                "n_quotes": len(rel.quotes),
                "match_rule": [q.rule.get(strategy, "none") for q in rel.quotes],
                "unreachable": rel.unreachable(strategy),
                "scores": score_retrieved(r.chunk_ids, rel, strategy),
                "latency_ms": {
                    "encode": r.encode_ms,
                    "search": r.search_ms,
                    "rerank": r.rerank_ms,
                    "total": r.total_ms,
                },
                "cached": r.cached,
            }
            records.append(record)
            by_config_slice[(config.label, rel.item.type)].append(record)

    summary = summarize(
        options=options,
        configs=configs,
        relevance=relevance,
        no_quote=no_quote,
        by_config_slice=by_config_slice,
        meta={
            "tag": tag,
            "pilot": pilot,
            "frozen": frozen,
            "golden_files": [_rel(p) for p in options.golden],
            "golden_sha256": golden_hash,
            "expected_sha256": options.sha256,
            "fingerprints": {
                s: backend.fingerprint(SearchSpec(s, "bm25", None)) for s in options.strategies
            },
            "models": {c.spec.label: backend.model_fields(c.spec) for c in configs if not c.rerank},
            "reranker": backend.reranker_fields() if any(c.rerank for c in configs) else None,
            "retrieval": {
                "searches_run": stats.searches_run,
                "searches_cached": stats.searches_cached,
                "reranks_run": stats.reranks_run,
                "reranks_cached": stats.reranks_cached,
            },
            "peak_memory": _peak_memory(),
            "wall_s": round(time.perf_counter() - started, 1),
            "code_sha256": file_sha256(Path(__file__)),
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    )
    write_outputs(out_dir, records, summary)
    n_items: dict[str, int] = {s: sum(r.item.type == s for r in relevance) for s in options.types}
    return E0Report(out_dir, pilot, n_items, len(configs), stats, summary)


RELEVANCE_TEXT: Final[Mapping[str, str]] = {
    "in-force": (
        ". Relevance mode in-force (default): for T1 and other current-rule items the chunk's "
        "document must be one of the item's own sources or be in force on the item's as-of date "
        f"(meta.as_of_date, else {DEFAULT_AS_OF.isoformat()}), because a copy of the answer in a "
        "superseded regulation is not a correct source for a question about today's rules, while "
        "a copy in another current document is; T4 items, whose quotes are version-specific, "
        "accept a copy in any document"
    ),
    "same-source": ". Relevance mode same-source: only the item's own source documents count",
    "any": ". Relevance mode any: a verbatim copy in any document counts",
}


def _manifest() -> list[Source]:
    from cardpilot.ingest.manifest import load_manifest

    return load_manifest()


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def summarize(
    *,
    options: E0Options,
    configs: Sequence[E0Config],
    relevance: Sequence[ItemRelevance],
    no_quote: Sequence[GoldenItem],
    by_config_slice: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]],
    meta: Mapping[str, Any],
) -> dict[str, Any]:
    pairs = planned_pairs(configs)
    slices: dict[str, Any] = {}
    for slice_name in options.types:
        rels = [r for r in relevance if r.item.type == slice_name]
        if not rels:
            continue
        clusters = [r.item.cluster_key("source") for r in rels]
        per_config = {
            c.label: config_summary(
                by_config_slice[(c.label, slice_name)],
                clusters,
                n_resamples=options.n_resamples,
                seed=options.seed,
            )
            for c in configs
        }
        recs = {c.label: by_config_slice[(c.label, slice_name)] for c in configs}
        slices[slice_name] = {
            "n": len(rels),
            "n_clusters": len(set(clusters)),
            "configs": per_config,
            "comparisons": compare_pairs(
                pairs, recs, clusters, n_resamples=options.n_resamples, seed=options.seed
            ),
        }

    relevance_report: dict[str, Any] = {
        "rule": (
            "a chunk is relevant iff its squashed text (lower case, letters and digits only) "
            "contains the item's support quote; if no chunk of that chunker does, a chunk of "
            f"the item's sources holding a contiguous piece ≥ {SPAN_MIN_FRACTION:.0%} of the "
            f"quote (and ≥ {SPAN_MIN_CHARS} characters) is relevant (spanning rule)"
            + RELEVANCE_TEXT[options.relevance]
        ),
        "span_min_fraction": SPAN_MIN_FRACTION,
        "span_min_chars": SPAN_MIN_CHARS,
        "mode": options.relevance,
        "default_as_of": DEFAULT_AS_OF.isoformat(),
        "excluded_copies": {
            s: sum(r.excluded_copies() for r in relevance if r.item.type == s)
            for s in options.types
        },
        "items_with_excluded_copies": {
            s: sum(r.excluded_copies() > 0 for r in relevance if r.item.type == s)
            for s in options.types
        },
        "excluded_no_quote": {s: sum(i.type == s for i in no_quote) for s in options.types},
        "excluded_no_quote_qids": [i.qid for i in no_quote],
        "outside_sources": sum(r.outside_sources() for r in relevance),
    }
    for slice_name in options.types:
        rels = [r for r in relevance if r.item.type == slice_name]
        relevance_report[slice_name] = {
            "usable": len(rels),
            "quotes": sum(len(r.quotes) for r in rels),
            "span_rule": {s: sum(r.uses_span(s) for r in rels) for s in options.strategies},
            "unreachable": {s: sum(r.unreachable(s) for r in rels) for s in options.strategies},
        }

    return {
        "exp": "E0",
        "meta": dict(meta),
        "design": {
            "configs": [c.as_dict() for c in configs],
            "ks": list(KS),
            "candidate_pool": options.pool,
            "mcnemar_metric": f"hit@{MCNEMAR_K}",
            "bootstrap": {"n_resamples": options.n_resamples, "seed": options.seed},
            "cluster_by": "source document (GoldenItem.cluster_key('source'))",
            "bm25_note": "BM25 does not depend on the embedder: computed once per chunker",
            "holm_family": "every planned comparison within a slice",
        },
        "relevance": relevance_report,
        "slices": slices,
    }


# ---------------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------------


def write_outputs(
    out_dir: Path, records: Sequence[Mapping[str, Any]], summary: Mapping[str, Any]
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "results.jsonl.tmp"
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(out_dir / "results.jsonl")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=False) + "\n", encoding="utf-8"
    )
    (out_dir / "summary.md").write_text(render_markdown(summary), encoding="utf-8")


def _f(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _fci(block: Mapping[str, Any] | None, digits: int = 3) -> str:
    if not block:
        return "n/a"
    return f"{block['estimate']:.{digits}f} [{block['low']:.{digits}f}, {block['high']:.{digits}f}]"


def render_markdown(summary: Mapping[str, Any]) -> str:
    meta = summary["meta"]
    rel = summary["relevance"]
    lines: list[str] = [f"# E0 retrieval ablation: `{meta['tag']}`", ""]
    if meta["pilot"]:
        lines += [
            "> **PILOT: not a benchmark result.** The golden set is not frozen "
            f"(sha256 `{meta['golden_sha256'][:16]}…`). Numbers will change after H2 review "
            "and the freeze.",
            "",
        ]
    lines += [
        f"- **Relevance: `{rel['mode']}`.** {rel['rule'][0].upper()}{rel['rule'][1:]}.",
        f"- Golden files: {', '.join(f'`{p}`' for p in meta['golden_files'])} "
        f"(sha256 `{meta['golden_sha256']}`)",
        f"- Created {meta['created']}; wall time {meta['wall_s']} s; peak RSS "
        f"{meta['peak_memory']['rss_mib']} MiB, peak VRAM {meta['peak_memory']['vram_mib']} MiB",
        f"- Retrieval: {meta['retrieval']['searches_run']} searches run, "
        f"{meta['retrieval']['searches_cached']} from cache; {meta['retrieval']['reranks_run']} "
        f"rerankings run, {meta['retrieval']['reranks_cached']} from cache. Latencies are as "
        "measured when each result was first computed.",
        "- Index fingerprints: "
        + "; ".join(
            f"{s}: {fp['points']} points, chunks sha256 `{fp['chunks_sha256'][:12]}…`"
            for s, fp in meta["fingerprints"].items()
        ),
        f"- {summary['design']['bm25_note']}. "
        f"Candidate pool {summary['design']['candidate_pool']}; MRR over the top {MAX_K}.",
        "",
        "## Relevance",
        "",
        "Rule and mode: see the header.",
        "",
        "| slice | usable items | quotes | spanning rule (structural / fixed) "
        "| unreachable (structural / fixed) | excluded (no quote) |",
        "|---|---|---|---|---|---|",
    ]
    for slice_name in summary["slices"]:
        r = rel[slice_name]
        span = " / ".join(str(v) for v in r["span_rule"].values())
        unr = " / ".join(str(v) for v in r["unreachable"].values())
        lines.append(
            f"| {slice_name} | {r['usable']} | {r['quotes']} | {span} | {unr} | "
            f"{rel['excluded_no_quote'].get(slice_name, 0)} |"
        )
    lines += [
        "",
        "Items credited with a copy from a document outside their `source_ids`: "
        f"{rel['outside_sources']}. Whole-quote copies not credited under `{rel['mode']}`: "
        + ", ".join(
            f"{s} {rel['excluded_copies'][s]} chunks in "
            f"{rel['items_with_excluded_copies'][s]} items"
            for s in summary["slices"]
        )
        + ".",
        "",
    ]
    for slice_name, block in summary["slices"].items():
        lines += [
            f"## {slice_name} (n = {block['n']}, {block['n_clusters']} source clusters)",
            "",
            "| config | hit@1 | hit@3 | hit@5 [Wilson 95%] | hit@10 | recall@5 | MRR [boot] "
            "| nDCG@10 [boot] | nDCG@10 [cluster] | total ms p50/p95 |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for label, c in block["configs"].items():
            lat = c["latency_ms"]["total"]
            lines.append(
                f"| {label} | {_f(c['hit@1']['estimate'])} | {_f(c['hit@3']['estimate'])} | "
                f"{_fci(c['hit@5'])} | {_f(c['hit@10']['estimate'])} | {_f(c['recall@5'])} | "
                f"{_fci(c['mrr'])} | {_fci(c['ndcg@10'])} | {_fci(c['ndcg@10_cluster'])} | "
                f"{lat['p50']:.0f} / {lat['p95']:.0f} |"
            )
        lines += [
            "",
            f"### {slice_name}: planned comparisons (a − b)",
            "",
            "| family | a | b | Δ nDCG@10 [boot] | Δ nDCG@10 [cluster] | Δ MRR [boot] "
            f"| hit@{MCNEMAR_K} b / c | McNemar p | Holm p |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for row in block["comparisons"]:
            mc = row["mcnemar"]
            lines.append(
                f"| {row['family']} | {row['a']} | {row['b']} | {_fci(row['diff_ndcg@10'])} | "
                f"{_fci(row['diff_ndcg@10_cluster'])} | {_fci(row['diff_mrr'])} | "
                f"{mc['b']} / {mc['c']} | {mc['p']:.3f} | {mc['p_holm']:.3f} |"
            )
        lines += [
            "",
            f"### {slice_name}: latency (ms, p50 / p95)",
            "",
            "| config | encode | search | rerank |",
            "|---|---|---|---|",
        ]
        for label, c in block["configs"].items():
            lat = c["latency_ms"]
            lines.append(
                f"| {label} | "
                + " | ".join(
                    f"{lat[p]['p50']:.1f} / {lat[p]['p95']:.1f}"
                    for p in ("encode", "search", "rerank")
                )
                + " |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def parse_list(value: str | None, allowed: Sequence[str], what: str) -> list[str] | None:
    """Comma-separated CLI list, validated against ``allowed``."""
    if not value:
        return None
    out = [v.strip() for v in value.split(",") if v.strip()]
    bad = [v for v in out if v not in allowed]
    if bad:
        raise E0Error(f"unknown {what}: {bad}; choose from {list(allowed)}")
    return out


__all__ = [
    "Backend",
    "ChunkIndex",
    "E0Config",
    "E0Error",
    "E0Options",
    "E0Report",
    "ItemRelevance",
    "QdrantBackend",
    "RetrievalCache",
    "SearchOutcome",
    "SearchSpec",
    "allowed_sources",
    "build_relevance",
    "collect_retrievals",
    "in_force",
    "item_quotes",
    "longest_piece",
    "match_quote",
    "plan_configs",
    "planned_pairs",
    "run_e0",
    "search_key",
]
