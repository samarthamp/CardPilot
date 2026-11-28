"""Experiment E0 (retrieval ablation): relevance by quote containment, the spanning rule, metric
aggregation, cache keys, model grouping, paired-statistics wiring, and the run end to end with a
fake backend (no Qdrant, no models)."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cardpilot.evaluation import e0
from cardpilot.evaluation.e0 import (
    ChunkIndex,
    E0Config,
    E0Error,
    E0Options,
    RetrievalCache,
    SearchOutcome,
    SearchSpec,
)
from cardpilot.evaluation.golden.corpus import squash
from cardpilot.evaluation.schema import GoldenItem, golden_sha256, save_golden
from cardpilot.evaluation.stats import holm_adjust, mcnemar_exact
from cardpilot.ingest.chunk import Chunk
from cardpilot.ingest.manifest import Source
from cardpilot.retrieval.vector import VectorConfig, VectorRetriever

# --- builders -----------------------------------------------------------------------------------


def chunk(cid: str, text: str, source: str = "doc-a") -> Chunk:
    strategy = "fixed" if ":fixed:" in cid else "structural"
    return Chunk(
        chunk_id=cid,
        source_id=source,
        strategy=strategy,  # type: ignore[arg-type]
        ordinal=int(cid.rsplit(":", 1)[1]),
        text=text,
        page_start=1,
        page_end=1,
    )


def item(
    qid: str,
    qtype: str = "T1",
    *,
    quote: str | None = None,
    quotes: dict[str, str] | None = None,
    sources: Sequence[str] = ("doc-a",),
    question: str | None = None,
) -> GoldenItem:
    meta: dict[str, Any] = {}
    if quote is not None:
        meta["support_quote"] = quote
    if quotes is not None:
        meta["support_quotes"] = quotes
    return GoldenItem.model_validate(
        {
            "qid": qid,
            "type": qtype,
            "question": question or f"question {qid}?",
            "gold": {
                "answer": "a",
                "value_type": "text",
                "evidence_ids": ["chunk:doc-a:structural:0000"],
                "stores": ["vector"],
            },
            "source_ids": list(sources),
            "meta": meta,
        }
    )


# --- quotes and containment ---------------------------------------------------------------------


def test_item_quotes_t1_t4_and_missing() -> None:
    assert e0.item_quotes(item("t1-a", quote="The fee is Rs. 500")) == ["The fee is Rs. 500"]
    t4 = item("t4-a", "T4", quote="new text", quotes={"old": "", "new": "new text"})
    assert e0.item_quotes(t4) == ["new text"]  # empty old dropped, no duplicate of new
    both = item("t4-b", "T4", quotes={"old": "old words", "new": "New words"})
    assert e0.item_quotes(both) == ["old words", "New words"]
    same = item("t4-c", "T4", quotes={"old": "Same text.", "new": "same  TEXT"})
    assert e0.item_quotes(same) == ["Same text."]  # equal after squashing: one unit
    assert e0.item_quotes(item("t1-b")) == []
    assert e0.item_quotes(item("t1-c", quote="  ...  ")) == []


def test_full_containment_is_case_whitespace_and_punctuation_insensitive() -> None:
    index = ChunkIndex(
        [
            chunk(
                "doc-a:structural:0000", "Intro.\nThe late-payment\nfee shall be ₹500 per month."
            ),
            chunk("doc-a:structural:0001", "Unrelated paragraph about rewards."),
            chunk("doc-a:fixed:0000", "...THE LATE PAYMENT FEE shall be 500 per month; more"),
        ]
    )
    m = e0.match_quote("the late payment fee shall be 500", index, ["doc-a"], e0.STRATEGIES)
    assert m.chunks["structural"] == ("doc-a:structural:0000",)
    assert m.chunks["fixed"] == ("doc-a:fixed:0000",)
    assert m.rule == {"structural": "full", "fixed": "full"}


def test_full_containment_credits_other_documents_too() -> None:
    index = ChunkIndex(
        [
            chunk("doc-a:structural:0000", "the card issuer shall not levy any charge"),
            chunk("doc-b:structural:0000", "the card issuer shall not levy any charge", "doc-b"),
        ]
    )
    rels, _ = e0.build_relevance(
        [item("t1-a", quote="card issuer shall not levy")], index, ("structural",)
    )
    assert rels[0].covering("structural") == {
        "doc-a:structural:0000": ["quote:0"],
        "doc-b:structural:0000": ["quote:0"],
    }
    assert rels[0].outside_sources()
    strict, _ = e0.build_relevance(
        [item("t1-a", quote="card issuer shall not levy")],
        index,
        ("structural",),
        relevance="same-source",
    )
    assert strict[0].covering("structural") == {"doc-a:structural:0000": ["quote:0"]}
    assert not strict[0].outside_sources()


def test_longest_piece() -> None:
    assert e0.longest_piece("abcdef", "xxcdexx") == 3
    assert e0.longest_piece("abc", "zzz") == 0
    assert e0.longest_piece("abc", "abc") == 3


# --- the spanning rule --------------------------------------------------------------------------

QUOTE = "a" * 0 + "".join(f"w{i:02d}" for i in range(20))  # 60 squashed characters, distinct


def test_spanning_rule_credits_only_the_majority_side() -> None:
    cut = 42  # 70% / 30%
    index = ChunkIndex(
        [
            chunk("doc-a:structural:0000", "intro " + QUOTE[:cut]),
            chunk("doc-a:structural:0001", QUOTE[cut:] + " outro"),
        ]
    )
    m = e0.match_quote(QUOTE, index, ["doc-a"], ("structural",))
    assert m.rule["structural"] == "span"
    assert m.chunks["structural"] == ("doc-a:structural:0000",)
    assert math.isclose(m.best_fraction["structural"], 0.7)


def test_spanning_rule_threshold_is_sixty_percent() -> None:
    assert e0.span_threshold(100) == 60
    assert e0.span_threshold(10) == e0.SPAN_MIN_CHARS  # floor for short quotes
    exactly = math.ceil(0.6 * len(QUOTE))
    index = ChunkIndex(
        [
            chunk("doc-a:structural:0000", QUOTE[:exactly]),
            chunk("doc-a:structural:0001", QUOTE[exactly:]),
        ]
    )
    assert e0.match_quote(QUOTE, index, ["doc-a"], ("structural",)).chunks["structural"] == (
        "doc-a:structural:0000",
    )
    below = ChunkIndex(
        [
            chunk("doc-a:structural:0000", QUOTE[: exactly - 1]),
            chunk("doc-a:structural:0001", QUOTE[exactly - 1 :]),
        ]
    )
    # 59% / 41%: neither side qualifies, so the quote is unreachable for this chunker
    m = e0.match_quote(QUOTE, below, ["doc-a"], ("structural",))
    assert m.rule["structural"] == "none"
    assert m.chunks["structural"] == ()


def test_spanning_rule_only_when_no_chunk_holds_the_whole_quote() -> None:
    index = ChunkIndex(
        [
            chunk("doc-a:fixed:0000", "lead " + QUOTE + " tail"),
            chunk("doc-a:fixed:0001", QUOTE[:50]),  # 83% piece, but a full match exists
        ]
    )
    m = e0.match_quote(QUOTE, index, ["doc-a"], ("fixed",))
    assert m.rule["fixed"] == "full"
    assert m.chunks["fixed"] == ("doc-a:fixed:0000",)


def test_spanning_rule_looks_only_in_the_item_sources() -> None:
    index = ChunkIndex([chunk("doc-b:structural:0000", QUOTE[:50], "doc-b")])
    assert e0.match_quote(QUOTE, index, ["doc-a"], ("structural",)).rule["structural"] == "none"
    assert e0.match_quote(QUOTE, index, ["doc-b"], ("structural",)).rule["structural"] == "span"


def test_overlapping_windows_always_leave_a_qualifying_piece() -> None:
    """Fixed chunks overlap by o characters: any quote of length L <= 5 o that is not inside one
    window has a window holding >= 60% of it (the docstring's argument)."""
    text = "".join(f"t{i:04d}" for i in range(400))  # 2000 distinct-ish characters
    window, overlap = 300, 60
    windows = []
    start = 0
    while start < len(text):
        windows.append(text[start : start + window])
        if start + window >= len(text):
            break
        start += window - overlap
    for length in (61, 120, 200, 300):
        for pos in range(0, len(text) - length, 7):
            quote = text[pos : pos + length]
            if any(quote in w for w in windows):
                continue
            best = max(e0.longest_piece(quote, w) for w in windows)
            assert best >= e0.span_threshold(length), (length, pos)


def test_relevance_counts_span_and_unreachable_per_chunker() -> None:
    index = ChunkIndex(
        [
            chunk("doc-a:structural:0000", QUOTE[:30]),
            chunk("doc-a:structural:0001", QUOTE[30:]),
            chunk("doc-a:fixed:0000", QUOTE[:45]),
            chunk("doc-a:fixed:0001", QUOTE[15:]),
        ]
    )
    rels, excluded = e0.build_relevance(
        [item("t1-a", quote=QUOTE), item("t1-b")], index, e0.STRATEGIES
    )
    assert [i.qid for i in excluded] == ["t1-b"]
    (rel,) = rels
    assert rel.unreachable("structural")  # 50/50 split
    assert not rel.uses_span("structural")
    assert rel.uses_span("fixed")
    assert sorted(rel.covering("fixed")) == ["doc-a:fixed:0000", "doc-a:fixed:0001"]  # 75% each


# --- metric aggregation -------------------------------------------------------------------------


def test_scores_credit_each_quote_once() -> None:
    index = ChunkIndex(
        [
            chunk("doc-a:structural:0000", "old rule: fee is 100"),
            chunk("doc-a:structural:0001", "new rule: fee is 200"),
            chunk("doc-a:structural:0002", "repeat: new rule: fee is 200"),
            chunk("doc-a:structural:0003", "noise"),
        ]
    )
    t4 = item("t4-a", "T4", quotes={"old": "old rule: fee is 100", "new": "new rule: fee is 200"})
    (rel,) = e0.build_relevance([t4], index, ("structural",))[0]
    ranked = [
        "doc-a:structural:0003",
        "doc-a:structural:0001",
        "doc-a:structural:0002",
        "doc-a:structural:0000",
    ]
    s = e0.score_retrieved(ranked, rel, "structural")
    assert s["hit@1"] == 0.0
    assert s["hit@3"] == 1.0
    assert s["recall@3"] == 0.5  # the repeat of the new quote is not a second unit
    assert s["recall@5"] == 1.0
    assert s["mrr"] == 0.5
    assert s["precision@3"] == pytest.approx(2 / 3)
    idcg = 1 + 1 / math.log2(3)
    assert s["ndcg@10"] == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / idcg)


def test_scores_use_only_the_top_ten() -> None:
    index = ChunkIndex([chunk(f"doc-a:structural:{i:04d}", f"text {i} xyz") for i in range(12)])
    (rel,) = e0.build_relevance([item("t1-a", quote="text 11 xyz")], index, ("structural",))[0]
    ranked = [f"doc-a:structural:{i:04d}" for i in range(12)]
    s = e0.score_retrieved(ranked, rel, "structural")
    assert s["mrr"] == 0.0  # rank 12 is outside the top 10
    assert s["hit@10"] == 0.0


# --- configurations and comparisons -------------------------------------------------------------


def test_plan_has_bm25_once_per_chunker() -> None:
    configs = e0.plan_configs()
    assert len(configs) == 20
    labels = [c.label for c in configs]
    assert labels.count("structural/any/bm25") == 1
    assert labels.count("fixed/any/bm25+rerank") == 1
    assert not any("/bge-base/bm25" in label for label in labels)
    with pytest.raises(ValueError, match="bm25"):
        SearchSpec("structural", "bm25", "bge-base")
    with pytest.raises(ValueError, match="bm25"):
        SearchSpec("structural", "dense", None)


def test_planned_pairs_cover_the_five_families() -> None:
    pairs = e0.planned_pairs(e0.plan_configs())
    families: dict[str, int] = {}
    for family, a, b in pairs:
        families[family] = families.get(family, 0) + 1
        assert a != b
    assert families == {
        "hybrid vs dense": 8,
        "hybrid vs bm25": 8,
        "rerank vs none": 10,
        "structural vs fixed": 10,
        "qwen3-0.6b vs bge-base": 8,
    }
    assert ("hybrid vs bm25", "fixed/qwen3-0.6b/hybrid+rerank", "fixed/any/bm25+rerank") in pairs
    # a sub-grid only yields pairs whose both sides exist
    small = e0.plan_configs(("structural",), ("bge-base",), ("dense",), (False,))
    assert e0.planned_pairs(small) == []


def test_compare_pairs_wires_mcnemar_holm_and_bootstrap() -> None:
    def recs(hits: list[int], ndcg: list[float]) -> list[dict[str, Any]]:
        return [
            {"qid": f"q{i}", "scores": {"hit@5": float(h), "ndcg@10": n, "mrr": n}}
            for i, (h, n) in enumerate(zip(hits, ndcg, strict=True))
        ]

    a_hits = [1, 1, 1, 1, 1, 0, 1, 1]
    b_hits = [0, 0, 0, 0, 1, 0, 1, 0]
    c_hits = [1, 1, 0, 1, 1, 0, 1, 1]
    records = {
        "A": recs(a_hits, [float(h) for h in a_hits]),
        "B": recs(b_hits, [float(h) for h in b_hits]),
        "C": recs(c_hits, [float(h) for h in c_hits]),
    }
    clusters = ["s1", "s1", "s2", "s2", "s3", "s3", "s4", "s4"]
    pairs = [("f1", "A", "B"), ("f2", "A", "C")]
    rows = e0.compare_pairs(pairs, records, clusters, n_resamples=500, seed=1)
    m1 = mcnemar_exact([bool(x) for x in a_hits], [bool(x) for x in b_hits])
    m2 = mcnemar_exact([bool(x) for x in a_hits], [bool(x) for x in c_hits])
    assert (rows[0]["mcnemar"]["b"], rows[0]["mcnemar"]["c"]) == (m1.b, m1.c) == (5, 0)
    assert rows[0]["mcnemar"]["p"] == pytest.approx(m1.p_value)
    holm = holm_adjust([m1.p_value, m2.p_value])
    assert [r["mcnemar"]["p_holm"] for r in rows] == pytest.approx(holm)
    assert rows[0]["diff_ndcg@10"]["estimate"] == pytest.approx(5 / 8)
    assert rows[0]["diff_ndcg@10_cluster"]["n_clusters"] == 4
    with pytest.raises(ValueError, match="paired"):
        e0.compare_pairs(
            [("f", "A", "B")],
            {"A": records["A"], "B": records["B"][::-1]},
            clusters,
            n_resamples=10,
            seed=0,
        )


# --- cache keys ---------------------------------------------------------------------------------

FP = {"chunks_sha256": "abc", "points": 10}
MODELS = {"dense": "m@r", "query_prompt": "Q: "}


def test_search_key_changes_with_every_input() -> None:
    spec = SearchSpec("structural", "dense", "bge-base")
    key = e0.search_key(spec, "q", 30, FP, MODELS)
    assert key == e0.search_key(spec, "q", 30, dict(FP), dict(MODELS))
    assert key != e0.search_key(spec, "q2", 30, FP, MODELS)
    assert key != e0.search_key(spec, "q", 20, FP, MODELS)
    assert key != e0.search_key(spec, "q", 30, {**FP, "points": 11}, MODELS)
    assert key != e0.search_key(spec, "q", 30, {**FP, "chunks_sha256": "abd"}, MODELS)
    assert key != e0.search_key(spec, "q", 30, FP, {**MODELS, "dense": "m@r2"})
    assert key != e0.search_key(SearchSpec("fixed", "dense", "bge-base"), "q", 30, FP, MODELS)
    assert key != e0.search_key(
        SearchSpec("structural", "dense", "qwen3-0.6b"), "q", 30, FP, MODELS
    )
    rk = e0.rerank_key(key, "q", {"reranker": "r@1"})
    assert rk != e0.rerank_key(key, "q", {"reranker": "r@2"})
    assert rk != e0.rerank_key(e0.search_key(spec, "q2", 30, FP, MODELS), "q", {"reranker": "r@1"})


def test_retrieval_cache_persists_and_tolerates_a_torn_line(tmp_path: Path) -> None:
    path = tmp_path / "cache.jsonl"
    cache = RetrievalCache(path)
    cache.put({"key": "k1", "chunk_ids": ["a"]})
    cache.put({"key": "k1", "chunk_ids": ["b"]})
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"key": "k2", "chunk_')  # killed mid-write
    reloaded = RetrievalCache(path)
    assert len(reloaded) == 1
    assert reloaded.get("k1") == {"key": "k1", "chunk_ids": ["b"]}


# --- the retrieval loop with a fake backend -----------------------------------------------------


class FakeBackend:
    """Ranks chunk ids deterministically per (spec, query); tracks which models are resident."""

    def __init__(self, ranking: dict[str, list[str]] | None = None) -> None:
        self.ranking = ranking or {}
        self.searches: list[tuple[str, str]] = []
        self.reranks: list[str] = []
        self.loaded: set[str] = set()
        self.max_resident_embedders = 0
        self.events: list[str] = []

    def fingerprint(self, spec: SearchSpec) -> dict[str, Any]:
        return {"chunks_sha256": f"sha-{spec.strategy}", "points": 4}

    def model_fields(self, spec: SearchSpec) -> dict[str, Any]:
        fields: dict[str, Any] = {}
        if spec.mode != "dense":
            fields["sparse"] = "bm25@1"
        if spec.embedder:
            fields["dense"] = f"{spec.embedder}@1"
        return fields

    def reranker_fields(self) -> dict[str, Any]:
        return {"reranker": "rr@1"}

    def search(self, spec: SearchSpec, query: str, pool: int) -> SearchOutcome:
        if spec.embedder:
            self.loaded.add(spec.embedder)
            assert "reranker" not in self.loaded
        self.max_resident_embedders = max(
            self.max_resident_embedders, len(self.loaded - {"reranker"})
        )
        self.searches.append((spec.label, query))
        default = [f"doc-a:{spec.strategy}:{i:04d}" for i in range(4)]
        ids = self.ranking.get(f"{spec.label}|{query}", default)[:pool]
        return SearchOutcome(ids, [1.0 / (i + 1) for i in range(len(ids))], 1.0, 2.0)

    def load_reranker(self) -> None:
        assert not (self.loaded - {"reranker"}), "an embedder is still resident"
        self.events.append("load:reranker")
        self.loaded.add("reranker")

    def rerank(self, query: str, chunk_ids: Sequence[str]) -> list[float]:
        assert self.loaded == {"reranker"}, "rerank before load_reranker, or an embedder resident"
        self.reranks.append(query)
        return [float(i) for i in range(len(chunk_ids))]  # reverses the order

    def release(self, embedder: str | None) -> None:
        self.events.append(f"release:{embedder}")
        self.loaded.discard(embedder or "")

    def release_reranker(self) -> None:
        self.events.append("release:reranker")
        self.loaded.discard("reranker")


def test_bm25_runs_once_per_chunker_and_models_are_grouped() -> None:
    backend = FakeBackend()
    configs = e0.plan_configs()
    questions = {"t1-a": "alpha?", "t1-b": "beta?"}
    stats = e0.RetrievalStats()
    out = e0.collect_retrievals(questions, configs, backend, RetrievalCache(), stats=stats)
    bm25 = [s for s in backend.searches if "/bm25" in s[0]]
    assert len(bm25) == 2 * 2  # 2 chunkers x 2 questions, not x 2 embedders
    assert stats.searches_run == 2 * 5 * 2  # (bm25 + 2 modes x 2 embedders) per chunker
    assert stats.reranks_run == 10 * 2
    assert len(out) == 20 * 2
    assert backend.max_resident_embedders == 1
    assert backend.events == [
        "release:bge-base",
        "release:qwen3-0.6b",
        "load:reranker",
        "release:reranker",
    ]
    reranked = out[("structural/any/bm25+rerank", "t1-a")]
    plain = out[("structural/any/bm25", "t1-a")]
    assert reranked.chunk_ids == plain.chunk_ids[::-1]
    assert reranked.rerank_ms >= 0
    assert plain.rerank_ms == 0.0
    assert (reranked.encode_ms, reranked.search_ms) == (plain.encode_ms, plain.search_ms)


def test_second_run_is_served_from_the_cache(tmp_path: Path) -> None:
    configs = e0.plan_configs()
    questions = {"t1-a": "alpha?"}
    path = tmp_path / "c.jsonl"
    e0.collect_retrievals(questions, configs, FakeBackend(), RetrievalCache(path))
    again = FakeBackend()
    stats = e0.RetrievalStats()
    out = e0.collect_retrievals(questions, configs, again, RetrievalCache(path), stats=stats)
    assert again.searches == []
    assert again.reranks == []
    assert again.events == []  # nothing loaded, nothing released
    assert stats.searches_cached == 10
    assert stats.reranks_cached == 10
    assert all(r.cached for r in out.values())
    # a new question only computes its own entries
    more = FakeBackend()
    e0.collect_retrievals({**questions, "t1-b": "beta?"}, configs, more, RetrievalCache(path))
    assert {q for _, q in more.searches} == {"beta?"}
    # --refresh recomputes everything
    fresh = FakeBackend()
    e0.collect_retrievals(questions, configs, fresh, RetrievalCache(path), refresh=True)
    assert len(fresh.searches) == 10


def test_rerank_order_matches_vector_retriever() -> None:
    texts = ["late late", "none", "late", "late late", "late late late"]

    class Point:
        def __init__(self, i: int) -> None:
            self.score = 1.0 - i / 10
            self.payload = {"chunk_id": f"c{i}", "text": texts[i]}

    class Client:
        def query_points(self, **kwargs: Any) -> Any:
            response = SimpleNamespace(points=[Point(i) for i in range(len(texts))])
            return response

    class Sparse:
        def encode_documents(self, docs: Sequence[str]) -> list[Any]:
            return []

        def encode_query(self, text: str) -> Any:
            from cardpilot.retrieval.embed import SparseVec

            return SparseVec([1], [1.0])

    class Reranker:
        def score(self, query: str, docs: Sequence[str]) -> list[float]:
            return [float(d.count("late")) for d in docs]

    config = VectorConfig(mode="bm25", rerank=True, k=5, candidate_pool=5)
    retriever = VectorRetriever(config, Client(), sparse=Sparse(), reranker=Reranker())  # type: ignore[arg-type]
    expected = [h.chunk_id for h in retriever.search("q").hits]
    scores = Reranker().score("q", texts)
    assert [f"c{i}" for i in e0.rerank_order(scores)] == expected


# --- the experiment end to end (fake backend) ---------------------------------------------------


def _corpus() -> ChunkIndex:
    chunks = []
    for strategy in ("structural", "fixed"):
        chunks += [
            chunk(f"doc-a:{strategy}:0000", "The late fee is charged after three days."),
            chunk(f"doc-a:{strategy}:0001", "Reward points expire after two years."),
            chunk(f"doc-a:{strategy}:0002", "Interest is charged at 3.75 percent a month."),
            chunk(f"doc-a:{strategy}:0003", "Old rule: the fee was 100. New rule: it is 200."),
        ]
    return ChunkIndex(chunks)


def _items() -> list[GoldenItem]:
    return [
        item("t1-a", quote="late fee is charged after three days", question="When is a late fee?"),
        item("t1-b", quote="reward points expire after two years", question="Points expiry?"),
        item("t1-c", quote="charged at 3.75 percent", question="Interest rate?", sources=["doc-b"]),
        item("t1-d", question="No quote here?"),
        item(
            "t4-a",
            "T4",
            quotes={"old": "the fee was 100", "new": "it is 200"},
            question="Fee change?",
        ),
    ]


def _write(tmp_path: Path, sub: str) -> Path:
    path = tmp_path / sub / "questions.jsonl"
    save_golden(path, _items())
    return path


def _options(tmp_path: Path, golden: Path, **kw: Any) -> E0Options:
    base: dict[str, Any] = {
        "golden": [golden],
        "out_dir": tmp_path / "out",
        "cache_path": tmp_path / "cache.jsonl",
        "n_resamples": 200,
    }
    return E0Options(**{**base, **kw})


def test_run_refuses_an_unfrozen_golden_set(tmp_path: Path) -> None:
    golden = _write(tmp_path, "v9")
    with pytest.raises(E0Error, match="unfrozen"):
        e0.run_e0(_options(tmp_path, golden), backend=FakeBackend(), index=_corpus())
    with pytest.raises(E0Error, match="not the frozen"):
        e0.run_e0(
            _options(tmp_path, golden, sha256="0" * 64), backend=FakeBackend(), index=_corpus()
        )
    draft = _write(tmp_path, "draft")
    with pytest.raises(E0Error, match="draft"):
        e0.run_e0(
            _options(tmp_path, draft, sha256=golden_sha256(_items())),
            backend=FakeBackend(),
            index=_corpus(),
        )


def test_run_writes_pilot_outputs(tmp_path: Path) -> None:
    golden = _write(tmp_path, "draft")
    report = e0.run_e0(
        _options(tmp_path, golden, allow_unfrozen=True), backend=FakeBackend(), index=_corpus()
    )
    assert report.pilot
    assert report.n_items == {"T1": 3, "T4": 1}
    out = tmp_path / "out"
    records = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert len(records) == 20 * 4
    assert all(r["pilot"] for r in records)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["meta"]["pilot"] is True
    assert summary["relevance"]["excluded_no_quote"] == {"T1": 1, "T4": 0}
    assert summary["relevance"]["outside_sources"] == 1  # t1-c's quote lives in doc-a
    t1 = summary["slices"]["T1"]
    assert t1["n"] == 3
    assert len(t1["configs"]) == 20
    assert len(t1["comparisons"]) == 44
    # default fake ranking: ordinal order, so t1-a (chunk 0) is at rank 1, t1-b at rank 2
    bm25 = t1["configs"]["structural/any/bm25"]
    assert bm25["hit@1"]["estimate"] == pytest.approx(1 / 3)
    assert bm25["mrr"]["estimate"] == pytest.approx((1 + 1 / 2 + 1 / 3) / 3)
    md = (out / "summary.md").read_text()
    assert "PILOT" in md
    assert "structural/qwen3-0.6b/hybrid+rerank" in md


def test_same_source_rescoring_reuses_the_cache(tmp_path: Path) -> None:
    golden = _write(tmp_path, "draft")
    e0.run_e0(
        _options(tmp_path, golden, allow_unfrozen=True), backend=FakeBackend(), index=_corpus()
    )
    again = FakeBackend()
    report = e0.run_e0(
        _options(
            tmp_path, golden, allow_unfrozen=True, relevance="same-source", out_dir=tmp_path / "ss"
        ),
        backend=again,
        index=_corpus(),
    )
    assert again.searches == []
    assert again.reranks == []
    # t1-c's quote lives only in doc-a, but its source is doc-b: unreachable when strict
    assert report.summary["relevance"]["T1"]["unreachable"] == {"structural": 1, "fixed": 1}
    assert report.summary["relevance"]["mode"] == "same-source"


def test_run_on_a_frozen_set_is_not_a_pilot(tmp_path: Path) -> None:
    golden = _write(tmp_path, "v9")
    options = _options(
        tmp_path, golden, sha256=golden_sha256(_items()), out_dir=None, tag=None, limit=None
    )
    assert e0.golden_tag([golden], frozen=True, full=True) == "v9"
    options.out_dir = tmp_path / "frozen"
    report = e0.run_e0(options, backend=FakeBackend(), index=_corpus())
    assert not report.pilot
    assert "PILOT" not in (tmp_path / "frozen" / "summary.md").read_text()


def test_golden_tags() -> None:
    root = e0.GOLDEN_DIR
    drafts = [root / "v1" / "draft" / "t1.jsonl", root / "v1" / "draft" / "t4.jsonl"]
    assert e0.golden_tag(drafts, frozen=False, full=True) == "v1-draft-pilot"
    assert e0.golden_tag(drafts[:1], frozen=False, full=False) == "v1-draft-t1-pilot-partial"
    assert e0.golden_tag([root / "v1" / "questions.jsonl"], frozen=True, full=True) == "v1"


def test_limit_and_sub_grid(tmp_path: Path) -> None:
    golden = _write(tmp_path, "draft")
    backend = FakeBackend()
    options = _options(
        tmp_path,
        golden,
        allow_unfrozen=True,
        types=("T1",),
        limit=2,
        embedders=("bge-base",),
        modes=("dense",),
        rerank=(False,),
    )
    assert not options.full_design
    report = e0.run_e0(options, backend=backend, index=_corpus())
    assert report.n_items == {"T1": 2}
    assert report.n_configs == 2
    assert {label for label, _ in backend.searches} == {
        "structural/bge-base/dense",
        "fixed/bge-base/dense",
    }
    assert backend.reranks == []


def test_config_labels_are_stable() -> None:
    c = E0Config(SearchSpec("fixed", "hybrid", "qwen3-0.6b"), True)
    assert c.label == "fixed/qwen3-0.6b/hybrid+rerank"
    assert c.as_dict()["embedder"] == "qwen3-0.6b"
    assert E0Config(SearchSpec("fixed", "bm25", None), False).as_dict()["embedder"] == "any"
    assert squash("A-b c") == "abc"


# --- in-force relevance -------------------------------------------------------------------------


def source(
    sid: str,
    effective: date | None,
    *,
    supersedes: Sequence[str] = (),
    amends: Sequence[str] = (),
    kind: str = "regulation",
) -> Source:
    return Source.model_validate(
        {
            "id": sid,
            "title": sid,
            "kind": kind,
            "publisher": "p",
            "url": "https://example.com",
            "format": "pdf",
            "effective_from": effective,
            "supersedes": list(supersedes),
            "amends": list(amends),
            "licence_note": "n",
        }
    )


MANIFEST = [
    source("reg-2022", date(2022, 7, 1)),
    source("reg-2022-amd", date(2024, 3, 7), amends=["reg-2022"]),
    source("reg-2025", date(2025, 11, 28), supersedes=["reg-2022"]),
    source("reg-2026", date(2027, 4, 1), amends=["reg-2025"]),
    source("mitc", None, kind="mitc"),
    source("fees", date(2025, 4, 1), kind="fee_schedule"),
]
ANSWER = "the card issuer shall not levy charges on unpaid taxes"


def _copies(*docs: str) -> ChunkIndex:
    return ChunkIndex(
        [chunk(f"{d}:structural:0000", f"intro. {ANSWER}. outro", d) for d in docs]
        + [chunk(f"{d}:structural:0001", "something else entirely", d) for d in docs]
    )


def _credited(it: GoldenItem, index: ChunkIndex, mode: e0.RelevanceMode = "in-force") -> set[str]:
    (rel,), _ = e0.build_relevance(
        [it],
        index,
        ("structural",),
        relevance=mode,
        manifest=MANIFEST,
    )
    return {cid.split(":")[0] for cid in rel.covering("structural")}


def test_in_force_documents_by_date() -> None:
    today = date(2026, 11, 21)
    assert e0.out_of_force(MANIFEST, today) == {"reg-2022", "reg-2022-amd"}
    assert e0.in_force(MANIFEST, today) == {"reg-2025", "mitc", "fees"}  # reg-2026: not yet
    before = date(2025, 1, 1)
    assert e0.in_force(MANIFEST, before) == {"reg-2022", "reg-2022-amd", "mitc"}  # fees: later
    assert "reg-2026" in e0.in_force(MANIFEST, date(2027, 4, 1))


def test_in_force_excludes_a_superseded_copy_and_keeps_current_ones() -> None:
    index = _copies("reg-2025", "reg-2022", "reg-2022-amd", "mitc")
    t1 = item("t1-a", quote=ANSWER, sources=["reg-2025"])
    assert _credited(t1, index) == {"reg-2025", "mitc"}
    assert _credited(t1, index, "any") == {"reg-2025", "reg-2022", "reg-2022-amd", "mitc"}
    assert _credited(t1, index, "same-source") == {"reg-2025"}
    (rel,), _ = e0.build_relevance(
        [t1], index, ("structural",), relevance="in-force", manifest=MANIFEST
    )
    assert rel.excluded_copies() == 2


def test_in_force_keeps_a_copy_in_another_current_document() -> None:
    index = _copies("fees", "mitc")
    assert _credited(item("t1-a", quote=ANSWER, sources=["fees"]), index) == {"fees", "mitc"}


def test_in_force_keeps_the_own_source_even_if_not_yet_in_force() -> None:
    t1 = item("t1-a", quote=ANSWER, sources=["reg-2026"])
    assert _credited(t1, _copies("reg-2026")) == {"reg-2026"}
    assert _credited(t1, _copies("reg-2026", "reg-2025", "reg-2022")) == {"reg-2026", "reg-2025"}


def test_in_force_uses_the_item_as_of_date() -> None:
    t1 = item("t1-a", quote=ANSWER, sources=["reg-2025"])
    t1.meta["as_of_date"] = "2025-01-01"
    assert _credited(t1, _copies("reg-2025", "reg-2022")) == {"reg-2025", "reg-2022"}


def test_in_force_leaves_t4_items_alone() -> None:
    t4 = item("t4-a", "T4", quotes={"old": ANSWER, "new": "x"}, sources=["reg-2025"])
    index = _copies("reg-2025", "reg-2022", "reg-2022-amd")
    assert _credited(t4, index) == _credited(t4, index, "any")
    assert _credited(t4, index) == {"reg-2025", "reg-2022", "reg-2022-amd"}


def test_documents_missing_from_the_manifest_count_as_in_force() -> None:
    assert _credited(
        item("t1-a", quote=ANSWER, sources=["reg-2025"]), _copies("reg-2025", "zz")
    ) == {
        "reg-2025",
        "zz",
    }


def test_run_defaults_to_in_force(tmp_path: Path) -> None:
    golden = _write(tmp_path, "draft")
    report = e0.run_e0(
        _options(tmp_path, golden, allow_unfrozen=True),
        backend=FakeBackend(),
        index=_corpus(),
        manifest=[],
    )
    assert report.summary["relevance"]["mode"] == "in-force"
    assert "in-force" in (tmp_path / "out" / "summary.md").read_text()
    assert e0.E0Options().relevance == "in-force"
