"""Vector store and retriever: naming, payloads, cache keys, query wiring (no Qdrant or GPU)."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from qdrant_client import models as qm

from cardpilot.ingest.chunk import Chunk
from cardpilot.ingest.manifest import Source
from cardpilot.retrieval.embed import (
    PROMPTS,
    EmbeddingCache,
    Matrix,
    SparseVec,
    cache_key,
    chunk_set_sha256,
    encode_documents_cached,
)
from cardpilot.retrieval.vector import (
    SearchFilter,
    VectorConfig,
    VectorHit,
    VectorRetriever,
    build_query,
)
from cardpilot.stores.qdrant import build_payload, build_points, collection_name, point_id


class FakeEmbedder:
    def __init__(self, name: str = "bge-base", dim: int = 4) -> None:
        self.name = name
        self.model_id = "fake/model"
        self.revision = "abc123"
        self.dim = dim
        self.document_calls = 0
        self.queries: list[str] = []

    def cache_fields(self) -> dict[str, Any]:
        return {"model": self.model_id, "revision": self.revision}

    def encode_documents(self, texts: Sequence[str]) -> Matrix:
        self.document_calls += 1
        return np.arange(len(texts) * self.dim, dtype=np.float32).reshape(len(texts), self.dim)

    def encode_queries(self, texts: Sequence[str]) -> Matrix:
        self.queries.extend(texts)
        return np.ones((len(texts), self.dim), dtype=np.float32)


class FakeSparse:
    def encode_documents(self, texts: Sequence[str]) -> list[SparseVec]:
        return [SparseVec([i], [1.0]) for i, _ in enumerate(texts)]

    def encode_query(self, text: str) -> SparseVec:
        return SparseVec([] if text == "the" else [7, 9], [] if text == "the" else [1.0, 1.0])


class FakeReranker:
    """Scores a text by how many times it contains the word 'late'."""

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(t.count("late")) for t in texts]


class FakePoint:
    def __init__(self, chunk_id: str, score: float, text: str) -> None:
        self.score = score
        self.payload = {"chunk_id": chunk_id, "text": text, "source_id": "s"}


class FakeClient:
    def __init__(self, points: list[FakePoint]) -> None:
        self.points = points
        self.calls: list[dict[str, Any]] = []

    def query_points(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)

        class Response:
            points = self.points[: kwargs["limit"]]

        return Response()


def _chunk(i: int = 0, source_id: str = "rbi-x", para_ids: list[str] | None = None) -> Chunk:
    return Chunk(
        chunk_id=f"{source_id}:structural:{i:04d}",
        source_id=source_id,
        strategy="structural",
        ordinal=i,
        text=f"text {i}",
        page_start=1,
        page_end=2,
        section="D. Billing",
        para_ids=para_ids or [],
    )


def _source() -> Source:
    return Source(
        id="hdfc-mitc",
        title="t",
        kind="mitc",
        publisher="HDFC",
        url="https://example.com",
        format="pdf",
        issuer="hdfc",
        cards=["hdfc-millennia"],
        effective_from=date(2025, 4, 1),
        licence_note="n",
    )


# --- naming and payloads ------------------------------------------------------------------------


def test_collection_name_follows_contract() -> None:
    assert collection_name("structural", "bge-base") == "chunks__structural__bge-base"
    assert collection_name("fixed", "qwen3-0.6b") == "chunks__fixed__qwen3-0.6b"
    assert "cardpilot" not in collection_name("fixed", "bge-base")
    with pytest.raises(ValueError, match="invalid"):
        collection_name("Structural", "bge base")


def test_point_ids_are_deterministic_uuids() -> None:
    a = point_id("rbi-x:structural:0001")
    assert a == point_id("rbi-x:structural:0001")
    assert a != point_id("rbi-x:structural:0002")
    assert uuid.UUID(a).version == 5


def test_payload_carries_chunk_and_source_metadata() -> None:
    payload = build_payload(_chunk(3, "hdfc-mitc", ["23", "23(5)"]), _source())
    assert payload["chunk_id"] == "hdfc-mitc:structural:0003"
    assert payload["kind"] == "mitc"
    assert payload["issuer"] == "hdfc"
    assert payload["cards"] == ["hdfc-millennia"]
    assert payload["para_ids"] == ["23", "23(5)"]
    assert payload["effective_from"] == "2025-04-01"
    assert (payload["page_start"], payload["page_end"], payload["section"]) == (1, 2, "D. Billing")
    assert payload["text"] == "text 3"
    # A chunk whose source is missing from the manifest still gets a complete payload.
    orphan = build_payload(_chunk(), None)
    assert orphan["kind"] is None
    assert orphan["cards"] == []
    assert orphan["effective_from"] is None


def test_build_points_names_both_vectors() -> None:
    chunks = [_chunk(0), _chunk(1)]
    dense = np.zeros((2, 3), dtype=np.float32)
    points = build_points(chunks, dense, [SparseVec([1], [0.5]), SparseVec([2], [1.0])], {})
    assert [p.id for p in points] == [point_id(c.chunk_id) for c in chunks]
    vector = points[1].vector
    assert isinstance(vector, dict)
    assert set(vector) == {"dense", "bm25"}
    assert vector["bm25"] == qm.SparseVector(indices=[2], values=[1.0])
    with pytest.raises(ValueError, match="chunks"):
        build_points(chunks, dense[:1], [SparseVec([], [])] * 2, {})


# --- embedding cache ------------------------------------------------------------------------------


def test_chunk_set_hash_depends_on_ids_texts_and_order() -> None:
    base = chunk_set_sha256(["a", "b"], ["x", "y"])
    assert base == chunk_set_sha256(["a", "b"], ["x", "y"])
    assert base != chunk_set_sha256(["b", "a"], ["y", "x"])
    assert base != chunk_set_sha256(["a", "b"], ["x", "y!"])
    assert base != chunk_set_sha256(["a", "c"], ["x", "y"])


def test_cache_key_includes_model_and_revision() -> None:
    fields = {"model": "m", "revision": "r1"}
    assert cache_key(fields, "h") != cache_key({**fields, "revision": "r2"}, "h")
    assert cache_key(fields, "h") != cache_key({**fields, "model": "n"}, "h")
    assert cache_key(fields, "h") != cache_key(fields, "h2")


def test_encode_documents_cached_reuses_embeddings(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path)
    embedder = FakeEmbedder()
    first, hit = encode_documents_cached(embedder, ["a", "b"], ["x", "y"], cache)
    assert not hit
    second, hit = encode_documents_cached(embedder, ["a", "b"], ["x", "y"], cache)
    assert hit
    assert embedder.document_calls == 1
    np.testing.assert_array_equal(first, second)
    # A changed chunk set is a miss; a new revision is a miss.
    encode_documents_cached(embedder, ["a", "b"], ["x", "z"], cache)
    embedder.revision = "def456"
    encode_documents_cached(embedder, ["a", "b"], ["x", "y"], cache)
    assert embedder.document_calls == 3
    assert len(list(tmp_path.glob("*.npy"))) == 3
    assert len(list(tmp_path.glob("*.json"))) == 3


def test_every_configured_embedder_has_prompts() -> None:
    from cardpilot.config import RetrievalSettings

    for model_id in RetrievalSettings().embedders.values():
        assert model_id in PROMPTS
    assert PROMPTS["Qwen/Qwen3-Embedding-0.6B"].document == ""
    assert PROMPTS["Qwen/Qwen3-Embedding-0.6B"].query.startswith("Instruct:")


# --- query wiring --------------------------------------------------------------------------------


def test_build_query_dense_and_bm25_use_named_vectors() -> None:
    sparse = qm.SparseVector(indices=[1], values=[1.0])
    dense_q = build_query(VectorConfig(mode="dense"), [0.1, 0.2], None, None)
    assert dense_q["using"] == "dense"
    assert dense_q["collection_name"] == "chunks__structural__bge-base"
    assert dense_q["limit"] == 5
    bm25_q = build_query(VectorConfig(mode="bm25", strategy="fixed"), None, sparse, None)
    assert bm25_q["using"] == "bm25"
    assert bm25_q["query"] == sparse
    assert bm25_q["collection_name"] == "chunks__fixed__bge-base"


def test_build_query_hybrid_fuses_two_prefetches_with_rrf() -> None:
    sparse = qm.SparseVector(indices=[1], values=[1.0])
    flt = SearchFilter(kinds=["regulation"]).to_qdrant()
    config = VectorConfig(mode="hybrid", rerank=True, k=5, candidate_pool=40)
    query = build_query(config, [0.1], sparse, flt)
    assert query["query"] == qm.FusionQuery(fusion=qm.Fusion.RRF)
    assert [p.using for p in query["prefetch"]] == ["dense", "bm25"]
    assert all(p.limit == 40 and p.filter == flt for p in query["prefetch"])
    assert query["limit"] == 40  # the rerank pool; trimmed to k after reranking
    assert query["query_filter"] == flt
    assert (
        build_query(config.model_copy(update={"rerank": False}), [0.1], sparse, None)["limit"] == 5
    )
    with pytest.raises(ValueError, match="both"):
        build_query(config, None, sparse, None)


def test_search_filter_builds_match_any_conditions() -> None:
    assert SearchFilter().to_qdrant() is None
    flt = SearchFilter(issuers=["hdfc", "axis"], card_ids=["hdfc-millennia"]).to_qdrant()
    assert flt is not None
    assert isinstance(flt.must, list)
    keys = {c.key: c.match for c in flt.must if isinstance(c, qm.FieldCondition)}
    assert keys == {
        "issuer": qm.MatchAny(any=["hdfc", "axis"]),
        "cards": qm.MatchAny(any=["hdfc-millennia"]),
    }


def test_retriever_reranks_pool_then_keeps_top_k() -> None:
    points = [
        FakePoint("c1", 0.9, "nothing"),
        FakePoint("c2", 0.8, "late"),
        FakePoint("c3", 0.7, "late late"),
        FakePoint("c4", 0.6, "nothing"),
    ]
    client = FakeClient(points)
    config = VectorConfig(mode="hybrid", rerank=True, k=2, candidate_pool=4)
    retriever = VectorRetriever(
        config,
        client,  # type: ignore[arg-type]
        embedder=FakeEmbedder(),
        sparse=FakeSparse(),
        reranker=FakeReranker(),
    )
    result = retriever.search("late fee")
    assert [h.chunk_id for h in result.hits] == ["c3", "c2"]
    assert [h.rank for h in result.hits] == [1, 2]
    assert result.hits[0].retrieval_score == pytest.approx(0.7)
    assert result.hits[0].score == 2.0
    assert result.evidence_ids == ["chunk:c3", "chunk:c2"]
    assert client.calls[0]["limit"] == 4
    assert result.rerank_ms >= 0
    assert result.search_ms >= 0


def test_retriever_without_rerank_returns_search_order() -> None:
    client = FakeClient([FakePoint("c1", 0.9, "a"), FakePoint("c2", 0.8, "b")])
    retriever = VectorRetriever(
        VectorConfig(mode="dense", k=1),
        client,  # type: ignore[arg-type]
        embedder=FakeEmbedder(),
    )
    result = retriever.search("q")
    assert [h.chunk_id for h in result.hits] == ["c1"]
    assert result.rerank_ms == 0
    assert isinstance(result.hits[0], VectorHit)
    assert result.hits[0].model_dump()["evidence_id"] == "chunk:c1"


def test_bm25_with_only_stop_words_returns_nothing() -> None:
    client = FakeClient([FakePoint("c1", 0.9, "a")])
    retriever = VectorRetriever(
        VectorConfig(mode="bm25"),
        client,  # type: ignore[arg-type]
        sparse=FakeSparse(),
    )
    assert retriever.search("the").hits == []
    assert client.calls == []


def test_retriever_checks_its_encoders() -> None:
    client: Any = FakeClient([])
    with pytest.raises(ValueError, match="dense embedder"):
        VectorRetriever(VectorConfig(mode="dense"), client)
    with pytest.raises(ValueError, match="BM25"):
        VectorRetriever(VectorConfig(mode="hybrid"), client, embedder=FakeEmbedder())
    with pytest.raises(ValueError, match="reranker"):
        VectorRetriever(VectorConfig(mode="bm25", rerank=True), client, sparse=FakeSparse())
    with pytest.raises(ValueError, match="does not match"):
        VectorRetriever(
            VectorConfig(mode="dense", embedder="qwen3-0.6b"), client, embedder=FakeEmbedder()
        )
