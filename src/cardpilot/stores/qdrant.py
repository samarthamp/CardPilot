"""Qdrant collections for the vector store: one per (chunker × embedder).

Each collection is named ``chunks__<strategy>__<embedder>`` (never the project name; see the
shared contracts) and holds every chunk of that strategy with

* a named dense vector ``dense`` (cosine) from the embedder,
* a named sparse vector ``bm25`` (fastembed ``Qdrant/bm25`` term weights, with Qdrant applying
  IDF through ``Modifier.IDF``), and
* a payload carrying the chunk and its source's metadata, so searches can filter by source,
  kind, issuer, card, paragraph id or effective date.

Point ids are ``uuid5(NAMESPACE_URL, "chunk:<chunk_id>")``, so a rebuild writes the same ids.
A build drops and recreates the collection, so it is idempotent.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client import models as qm

from cardpilot.ingest.chunk import Chunk, Strategy
from cardpilot.ingest.manifest import Source, load_manifest
from cardpilot.paths import CHUNKS_DIR
from cardpilot.retrieval.embed import (
    DenseEncoder,
    EmbeddingCache,
    Matrix,
    SparseEncoder,
    SparseVec,
    encode_documents_cached,
)

log = logging.getLogger(__name__)

STRATEGIES: tuple[Strategy, ...] = ("structural", "fixed")
DENSE = "dense"
SPARSE = "bm25"

_NAME_PART = re.compile(r"[a-z0-9][a-z0-9.-]*")

# Payload fields with an index (filters on them stay fast as the store grows).
KEYWORD_FIELDS = ("chunk_id", "source_id", "kind", "issuer", "cards", "para_ids")
DATETIME_FIELDS = ("effective_from",)


def collection_name(strategy: str, embedder: str) -> str:
    """``chunks__structural__bge-base``: the contract name of one (chunker × embedder) index."""
    for part in (strategy, embedder):
        if not _NAME_PART.fullmatch(part):
            raise ValueError(f"invalid collection name part {part!r}")
    return f"chunks__{strategy}__{embedder}"


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"chunk:{chunk_id}"))


def build_payload(chunk: Chunk, source: Source | None) -> dict[str, Any]:
    """The stored payload: the chunk itself plus its source's kind, issuer, cards and date."""
    effective = source.effective_from if source else None
    return {
        "chunk_id": chunk.chunk_id,
        "source_id": chunk.source_id,
        "strategy": chunk.strategy,
        "kind": source.kind if source else None,
        "issuer": source.issuer if source else None,
        "cards": list(source.cards) if source else [],
        "para_ids": list(chunk.para_ids),
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "section": chunk.section,
        "effective_from": effective.isoformat() if effective else None,
        "text": chunk.text,
    }


def load_chunks(strategy: str, directory: Path = CHUNKS_DIR) -> list[Chunk]:
    path = directory / f"{strategy}.jsonl"
    with path.open(encoding="utf-8") as handle:
        return [Chunk.model_validate(json.loads(line)) for line in handle if line.strip()]


def count_chunk_lines(strategy: str, directory: Path = CHUNKS_DIR) -> int:
    path = directory / f"{strategy}.jsonl"
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def sources_by_id() -> dict[str, Source]:
    return {source.id: source for source in load_manifest()}


def get_client(url: str, timeout: int = 60) -> QdrantClient:
    return QdrantClient(url=url, timeout=timeout)


def sparse_vector(vec: SparseVec) -> qm.SparseVector:
    return qm.SparseVector(indices=vec.indices, values=vec.values)


def recreate_collection(client: QdrantClient, name: str, dim: int) -> None:
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        collection_name=name,
        vectors_config={DENSE: qm.VectorParams(size=dim, distance=qm.Distance.COSINE)},
        sparse_vectors_config={SPARSE: qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
    )
    for field in KEYWORD_FIELDS:
        client.create_payload_index(name, field, qm.PayloadSchemaType.KEYWORD)
    for field in DATETIME_FIELDS:
        client.create_payload_index(name, field, qm.PayloadSchemaType.DATETIME)


def build_points(
    chunks: Sequence[Chunk],
    dense: Matrix,
    sparse: Sequence[SparseVec],
    sources: dict[str, Source],
) -> list[qm.PointStruct]:
    if not len(chunks) == len(dense) == len(sparse):
        raise ValueError(f"{len(chunks)} chunks, {len(dense)} dense, {len(sparse)} sparse vectors")
    unknown = sorted({c.source_id for c in chunks} - sources.keys())
    if unknown:
        log.warning("chunks from sources missing in the manifest: %s", unknown)
    return [
        qm.PointStruct(
            id=point_id(chunk.chunk_id),
            vector={DENSE: dense[i].tolist(), SPARSE: sparse_vector(sparse[i])},
            payload=build_payload(chunk, sources.get(chunk.source_id)),
        )
        for i, chunk in enumerate(chunks)
    ]


@dataclass(frozen=True)
class IndexReport:
    collection: str
    points: int
    chunks: int
    dim: int
    cache_hit: bool
    dense_s: float
    sparse_s: float
    upsert_s: float
    total_s: float


def build_index(
    client: QdrantClient,
    strategy: str,
    embedder: DenseEncoder,
    sparse: SparseEncoder,
    *,
    chunks: Sequence[Chunk] | None = None,
    sources: dict[str, Source] | None = None,
    cache: EmbeddingCache | None = None,
    batch_size: int = 128,
) -> IndexReport:
    """(Re)build ``chunks__<strategy>__<embedder>`` from the chunk file; returns timings."""
    start = time.perf_counter()
    chunks = list(chunks) if chunks is not None else load_chunks(strategy)
    sources = sources if sources is not None else sources_by_id()
    name = collection_name(strategy, embedder.name)
    ids = [c.chunk_id for c in chunks]
    texts = [c.text for c in chunks]

    t = time.perf_counter()
    dense, hit = encode_documents_cached(embedder, ids, texts, cache)
    dense_s = time.perf_counter() - t
    t = time.perf_counter()
    sparse_vecs = sparse.encode_documents(texts)
    sparse_s = time.perf_counter() - t

    t = time.perf_counter()
    points = build_points(chunks, dense, sparse_vecs, sources)
    recreate_collection(client, name, int(dense.shape[1]))
    for i in range(0, len(points), batch_size):
        client.upsert(name, points=points[i : i + batch_size], wait=True)
    upsert_s = time.perf_counter() - t
    count = collection_count(client, name) or 0
    if count != len(chunks):
        raise RuntimeError(f"{name}: {count} points after upsert, expected {len(chunks)}")
    return IndexReport(
        collection=name,
        points=count,
        chunks=len(chunks),
        dim=int(dense.shape[1]),
        cache_hit=hit,
        dense_s=dense_s,
        sparse_s=sparse_s,
        upsert_s=upsert_s,
        total_s=time.perf_counter() - start,
    )


def collection_count(client: QdrantClient, name: str) -> int | None:
    """Exact point count, or None when the collection does not exist."""
    if not client.collection_exists(name):
        return None
    return int(client.count(name, exact=True).count)
