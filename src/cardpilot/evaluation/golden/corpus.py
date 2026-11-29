"""The chunk corpus the golden-set builders draw from and check against.

* :class:`Corpus` holds the structural and fixed chunks (``data/processed/chunks``) and the source
  manifest. It answers "does this chunk id exist?", "which chunks (of either chunker) contain this
  verbatim span?" and, for T6, "which chunks are lexically closest to this question?" (a small
  deterministic BM25, so no retrieval model or service is needed).
* :func:`squash` is the comparison form used for every verbatim check: lower case, letters and
  digits only. PDF parsing leaves line breaks, hyphenation and odd quote characters inside spans,
  so a span "found" in this form is the same text a reader sees.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Final

from cardpilot.ingest.chunk import Chunk
from cardpilot.ingest.manifest import Source, load_manifest
from cardpilot.paths import CHUNKS_DIR, SOURCES_MANIFEST

STRUCTURAL: Final = "structural"
FIXED: Final = "fixed"

_NON_ALNUM: Final = re.compile(r"[^0-9a-z]+")
_TOKEN: Final = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")

# Function words ignored by the leakage and near-duplicate checks and by BM25.
STOPWORDS: Final = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "then",
        "else",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "for",
        "from",
        "with",
        "without",
        "into",
        "onto",
        "over",
        "under",
        "about",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "am",
        "do",
        "does",
        "did",
        "doing",
        "have",
        "has",
        "had",
        "having",
        "can",
        "could",
        "will",
        "would",
        "shall",
        "should",
        "may",
        "might",
        "must",
        "not",
        "no",
        "nor",
        "so",
        "than",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "i",
        "me",
        "my",
        "mine",
        "we",
        "us",
        "our",
        "you",
        "your",
        "he",
        "him",
        "his",
        "she",
        "her",
        "they",
        "them",
        "their",
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "when",
        "where",
        "why",
        "how",
        "any",
        "all",
        "each",
        "every",
        "some",
        "such",
        "only",
        "own",
        "same",
        "other",
        "more",
        "most",
        "very",
        "just",
        "also",
        "there",
        "here",
        "up",
        "down",
        "out",
        "off",
        "again",
        "once",
        "both",
        "few",
        "too",
        "s",
        "t",
        "don",
        "isn",
        "aren",
        "wasn",
        "weren",
        "hasn",
        "haven",
        "hadn",
        "won",
        "wouldn",
        "shan",
        "shouldn",
        "mustn",
        "couldn",
        "per",
        "via",
        "etc",
        "get",
        "got",
    ]
)


def squash(text: str) -> str:
    """Lower case with every run of non-alphanumeric characters removed (for verbatim checks)."""
    return _NON_ALNUM.sub("", text.lower())


def tokens(text: str) -> list[str]:
    """Lower-case word tokens (numbers keep their decimal point or digit-group commas)."""
    return _TOKEN.findall(text.lower().replace("₹", " ").replace("`", " "))


def content_tokens(text: str) -> list[str]:
    return [t for t in tokens(text) if t not in STOPWORDS]


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as handle:
        return [Chunk.model_validate(json.loads(line)) for line in handle if line.strip()]


@dataclass
class Corpus:
    structural: list[Chunk]
    fixed: list[Chunk] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)

    @classmethod
    def load(cls, chunks_dir: Path = CHUNKS_DIR, manifest: Path = SOURCES_MANIFEST) -> Corpus:
        fixed_path = chunks_dir / f"{FIXED}.jsonl"
        return cls(
            structural=load_chunks(chunks_dir / f"{STRUCTURAL}.jsonl"),
            fixed=load_chunks(fixed_path) if fixed_path.exists() else [],
            sources=load_manifest(manifest),
        )

    # -- lookups ---------------------------------------------------------------------------

    @cached_property
    def by_id(self) -> dict[str, Chunk]:
        return {c.chunk_id: c for c in [*self.structural, *self.fixed]}

    @cached_property
    def structural_ids(self) -> frozenset[str]:
        return frozenset(c.chunk_id for c in self.structural)

    @cached_property
    def source_by_id(self) -> dict[str, Source]:
        return {s.id: s for s in self.sources}

    @cached_property
    def _squashed(self) -> dict[str, str]:
        return {cid: squash(c.text) for cid, c in self.by_id.items()}

    def get(self, chunk_id: str) -> Chunk:
        return self.by_id[chunk_id]

    def has(self, chunk_id: str) -> bool:
        return chunk_id in self.by_id

    def of_source(self, source_id: str, strategy: str = STRUCTURAL) -> list[Chunk]:
        pool = self.structural if strategy == STRUCTURAL else self.fixed
        return sorted((c for c in pool if c.source_id == source_id), key=lambda c: c.ordinal)

    def contains(self, chunk_id: str, span: str) -> bool:
        needle = squash(span)
        return bool(needle) and needle in self._squashed.get(chunk_id, "")

    def chunks_containing(
        self, span: str, *, within: Iterable[str] | None = None, source_ids: Iterable[str] = ()
    ) -> list[str]:
        """Ids of every chunk whose text contains ``span`` (compared in :func:`squash` form).

        ``within`` limits the search to those chunk ids; ``source_ids`` to those documents (both
        chunkers). With neither, the whole corpus is searched.
        """
        needle = squash(span)
        if not needle:
            return []
        if within is not None:
            pool: Iterable[str] = within
        elif source_ids:
            wanted = set(source_ids)
            pool = (cid for cid, c in self.by_id.items() if c.source_id in wanted)
        else:
            pool = self.by_id
        return sorted(cid for cid in pool if needle in self._squashed.get(cid, ""))

    def locate(self, span: str, candidates: Sequence[str], source_ids: Iterable[str]) -> list[str]:
        """Structural chunks holding ``span``: the candidates first, then the named documents.

        A span that runs across a chunk boundary is located in the concatenated document and
        mapped to the chunks it overlaps.
        """
        found = self.chunks_containing(span, within=candidates)
        if found:
            return found
        sources = set(source_ids)
        structural = [c.chunk_id for c in self.structural if c.source_id in sources]
        found = self.chunks_containing(span, within=structural)
        if found:
            return found
        needle = squash(span)
        if len(needle) < 20:
            return []
        for source_id in sorted(sources):
            ordered = self.of_source(source_id)
            offsets, whole = [], ""
            for c in ordered:
                offsets.append((len(whole), c.chunk_id))
                whole += self._squashed[c.chunk_id]
            pos = whole.find(needle)
            if pos < 0:
                continue
            stop = pos + len(needle)
            bounds = [*(o for o, _ in offsets[1:]), len(whole)]
            return [
                cid for (lo, cid), hi in zip(offsets, bounds, strict=True) if lo < stop and hi > pos
            ]
        return []

    # -- lexical search (T6 "nearest evidence" for the critic) -----------------------------

    @cached_property
    def _bm25(self) -> _BM25:
        return _BM25([(c.chunk_id, content_tokens(c.text)) for c in self.structural])

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        """Top-``k`` structural chunks by BM25 over content tokens (deterministic ties by id)."""
        return [self.by_id[cid] for cid in self._bm25.top(content_tokens(query), k)]


class _BM25:
    def __init__(self, docs: Sequence[tuple[str, list[str]]], k1: float = 1.2, b: float = 0.75):
        self.ids = [d for d, _ in docs]
        self.tf = [Counter(toks) for _, toks in docs]
        self.len = [len(toks) for _, toks in docs]
        self.avg = (sum(self.len) / len(self.len)) if self.len else 0.0
        df: Counter[str] = Counter()
        for counts in self.tf:
            df.update(counts.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.k1, self.b = k1, b

    def top(self, query: list[str], k: int) -> list[str]:
        terms = [t for t in dict.fromkeys(query) if t in self.idf]
        scored = []
        for i, counts in enumerate(self.tf):
            score = 0.0
            for t in terms:
                f = counts.get(t, 0)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * self.len[i] / (self.avg or 1.0))
                    score += self.idf[t] * f * (self.k1 + 1) / norm
            if score > 0:
                scored.append((-score, self.ids[i]))
        return [cid for _, cid in sorted(scored)[:k]]
