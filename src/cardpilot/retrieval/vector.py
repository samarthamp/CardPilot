"""Vector retrieval over the Qdrant chunk collections, with the switches experiment E0 ablates.

* ``mode``: ``bm25`` (sparse only), ``dense`` (embedder only) or ``hybrid`` (both, fused by
  reciprocal-rank fusion in Qdrant's Query API: two prefetches and a ``FusionQuery(RRF)``).
* ``rerank``: score the ``candidate_pool`` best candidates with the cross-encoder, keep the top k.
* ``strategy`` × ``embedder`` pick the collection (``chunks__<strategy>__<embedder>``). BM25 lives
  in every collection, so ``bm25`` mode gives the same ranking whichever embedder is named.

Hits carry the evidence id ``chunk:<chunk_id>`` used for citations. Timings are reported
separately: query encoding, the Qdrant search and the reranking.
"""

from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field
from qdrant_client import QdrantClient
from qdrant_client import models as qm

from cardpilot.ingest.chunk import Strategy
from cardpilot.stores.qdrant import DENSE, SPARSE, collection_name, get_client, sparse_vector

from .embed import DenseEncoder, Scorer, SparseEncoder

Mode = Literal["bm25", "dense", "hybrid"]


class VectorConfig(BaseModel):
    """One retrieval configuration (an E0 arm)."""

    strategy: Strategy = "structural"
    embedder: str = "bge-base"
    mode: Mode = "hybrid"
    rerank: bool = False
    k: int = Field(default=5, ge=1, le=200)
    candidate_pool: int = Field(default=30, ge=1, le=500)

    @property
    def collection(self) -> str:
        return collection_name(self.strategy, self.embedder)

    @property
    def label(self) -> str:
        return f"{self.strategy}/{self.embedder}/{self.mode}{'+rerank' if self.rerank else ''}"

    @property
    def search_limit(self) -> int:
        """How many points the search returns: the rerank pool, or just k."""
        return max(self.candidate_pool, self.k) if self.rerank else self.k


class SearchFilter(BaseModel):
    """Payload filters; each list matches any of its values, and all given lists must match."""

    source_ids: list[str] | None = None
    kinds: list[str] | None = None
    issuers: list[str] | None = None
    card_ids: list[str] | None = None

    def to_qdrant(self) -> qm.Filter | None:
        fields = {
            "source_id": self.source_ids,
            "kind": self.kinds,
            "issuer": self.issuers,
            "cards": self.card_ids,
        }
        must: list[qm.Condition] = [
            qm.FieldCondition(key=key, match=qm.MatchAny(any=values))
            for key, values in fields.items()
            if values
        ]
        return qm.Filter(must=must) if must else None


class VectorHit(BaseModel):
    chunk_id: str
    rank: int
    score: float  # the reranker's score when reranked, else Qdrant's (cosine, BM25 or RRF)
    retrieval_score: float  # Qdrant's score, before any reranking
    text: str
    payload: dict[str, Any]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def evidence_id(self) -> str:
        return f"chunk:{self.chunk_id}"


class VectorResult(BaseModel):
    query: str
    config: VectorConfig
    hits: list[VectorHit]
    encode_ms: float  # query embedding (dense and/or sparse)
    search_ms: float  # the Qdrant query
    rerank_ms: float  # cross-encoder scoring; 0 without reranking

    @property
    def retrieval_ms(self) -> float:
        return self.encode_ms + self.search_ms + self.rerank_ms

    @property
    def evidence_ids(self) -> list[str]:
        return [hit.evidence_id for hit in self.hits]


def build_query(
    config: VectorConfig,
    dense: list[float] | None,
    sparse: qm.SparseVector | None,
    query_filter: qm.Filter | None,
) -> dict[str, Any]:
    """Keyword arguments for ``QdrantClient.query_points`` for this configuration."""
    limit = config.search_limit
    base: dict[str, Any] = {
        "collection_name": config.collection,
        "query_filter": query_filter,
        "limit": limit,
        "with_payload": True,
    }
    if config.mode == "dense":
        if dense is None:
            raise ValueError("dense mode needs a dense query vector")
        return {**base, "query": dense, "using": DENSE}
    if config.mode == "bm25":
        if sparse is None:
            raise ValueError("bm25 mode needs a sparse query vector")
        return {**base, "query": sparse, "using": SPARSE}
    if dense is None or sparse is None:
        raise ValueError("hybrid mode needs both query vectors")
    prefetch_limit = max(config.candidate_pool, limit)
    return {
        **base,
        "prefetch": [
            qm.Prefetch(query=dense, using=DENSE, filter=query_filter, limit=prefetch_limit),
            qm.Prefetch(query=sparse, using=SPARSE, filter=query_filter, limit=prefetch_limit),
        ],
        "query": qm.FusionQuery(fusion=qm.Fusion.RRF),
    }


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


class VectorRetriever:
    """Searches one collection; encoders are injected (see :meth:`from_settings`)."""

    def __init__(
        self,
        config: VectorConfig,
        client: QdrantClient,
        *,
        embedder: DenseEncoder | None = None,
        sparse: SparseEncoder | None = None,
        reranker: Scorer | None = None,
    ) -> None:
        if config.mode in ("dense", "hybrid") and embedder is None:
            raise ValueError(f"{config.mode} mode needs a dense embedder")
        if config.mode in ("bm25", "hybrid") and sparse is None:
            raise ValueError(f"{config.mode} mode needs the BM25 encoder")
        if config.rerank and reranker is None:
            raise ValueError("rerank=True needs a reranker")
        if embedder is not None and embedder.name != config.embedder:
            raise ValueError(f"embedder {embedder.name!r} does not match {config.embedder!r}")
        self.config = config
        self.client = client
        self.embedder = embedder
        self.sparse = sparse
        self.reranker = reranker

    @classmethod
    def from_settings(
        cls, config: VectorConfig, client: QdrantClient | None = None
    ) -> VectorRetriever:
        """Wire the process-wide encoders (loaded lazily, once) and the configured Qdrant."""
        from cardpilot.config import get_settings

        from .embed import get_embedder, get_reranker, get_sparse_encoder

        return cls(
            config,
            client or get_client(get_settings().retrieval.qdrant_url),
            embedder=get_embedder(config.embedder) if config.mode != "bm25" else None,
            sparse=get_sparse_encoder() if config.mode != "dense" else None,
            reranker=get_reranker() if config.rerank else None,
        )

    def search(self, query: str, filters: SearchFilter | None = None) -> VectorResult:
        config = self.config
        start = time.perf_counter()
        dense: list[float] | None = None
        sparse: qm.SparseVector | None = None
        if self.embedder is not None and config.mode != "bm25":
            dense = self.embedder.encode_queries([query])[0].tolist()
        if self.sparse is not None and config.mode != "dense":
            sparse = sparse_vector(self.sparse.encode_query(query))
        encode_ms = _ms(start)

        if sparse is not None and not sparse.indices and config.mode == "bm25":
            # Only stop words: BM25 has nothing to match on.
            return VectorResult(
                query=query, config=config, hits=[], encode_ms=encode_ms, search_ms=0, rerank_ms=0
            )

        start = time.perf_counter()
        kwargs = build_query(config, dense, sparse, filters.to_qdrant() if filters else None)
        points = self.client.query_points(**kwargs).points
        search_ms = _ms(start)

        hits = [
            VectorHit(
                chunk_id=str((p.payload or {})["chunk_id"]),
                rank=i + 1,
                score=float(p.score),
                retrieval_score=float(p.score),
                text=str((p.payload or {}).get("text", "")),
                payload=dict(p.payload or {}),
            )
            for i, p in enumerate(points)
        ]

        rerank_ms = 0.0
        if config.rerank and self.reranker is not None and hits:
            start = time.perf_counter()
            scores = self.reranker.score(query, [hit.text for hit in hits])
            order = sorted(range(len(hits)), key=lambda i: (-scores[i], hits[i].rank))
            hits = [
                hits[i].model_copy(update={"score": scores[i], "rank": rank + 1})
                for rank, i in enumerate(order[: config.k])
            ]
            rerank_ms = _ms(start)
        else:
            hits = hits[: config.k]

        return VectorResult(
            query=query,
            config=config,
            hits=hits,
            encode_ms=encode_ms,
            search_ms=search_ms,
            rerank_ms=rerank_ms,
        )
