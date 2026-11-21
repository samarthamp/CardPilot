"""Probe questions against the live Qdrant collections (needs `make services` and `make index`).

Each probe names the passage that answers it: a source, a short verbatim snippet (matched after
collapsing whitespace, so it works for both chunkers) and, for numbered regulations, the
paragraph id the structural chunker must have recorded. A hit is a retrieved chunk from that
source containing the snippet. The probes were written before looking at any retrieval output
and are not tuned to it.

Run ``pytest -m integration -s tests/integration/test_vector_probes.py`` to see the recall@5
table for every configuration (mode × rerank × chunker × embedder).
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache

import pytest
from qdrant_client import QdrantClient

from cardpilot.config import get_settings
from cardpilot.ingest.chunk import Chunk
from cardpilot.retrieval.vector import SearchFilter, VectorConfig, VectorHit, VectorRetriever
from cardpilot.stores.qdrant import (
    STRATEGIES,
    collection_count,
    collection_name,
    count_chunk_lines,
    get_client,
    load_chunks,
)

pytestmark = pytest.mark.integration

K = 5


@dataclass(frozen=True)
class Probe:
    question: str
    source_id: str
    snippet: str
    para_id: str | None = None


PROBES: tuple[Probe, ...] = (
    Probe(
        "When can a card issuer levy late payment charges?",
        "rbi-cc-dc-directions-2025",
        "for more than three days",
        "23(5)",
    ),
    Probe(
        "How quickly must a bank close my credit card after I ask it to?",
        "rbi-cc-dc-directions-2025",
        "Any request for closure of a credit card shall be honoured within seven working days",
        "19",
    ),
    Probe(
        "Can I change the billing cycle of my credit card?",
        "rbi-cc-dc-directions-2025",
        "option to modify the billing cycle",
        "29",
    ),
    Probe(
        "How soon must a credit balance on my card be refunded to my bank account on request?",
        "rbi-cc-dc-directions-2025",
        "within three working days from the receipt of such request",
        "31",
    ),
    Probe(
        "Is a bank allowed to send me a credit card I never applied for?",
        "rbi-cc-dc-directions-2025",
        "The issue of unsolicited cards / upgradation is strictly prohibited",
        "11(4)",
    ),
    Probe(
        "At what times of day may credit card telemarketers call customers?",
        "rbi-cc-dc-directions-2025",
        "only between 10:00 hrs and 19:00 hrs",
        "11(9)",
    ),
    Probe(
        "Which merchants earn 5% cashback on the HDFC Millennia card?",
        "hdfc-millennia-features",
        "5% CashBack on 10 online merchants",
    ),
    Probe(
        "How much cashback does the SBI Cashback card give on online spends?",
        "sbi-cashback-tnc",
        "cashback of 5% on online transactions",
    ),
    Probe(
        "What is the limit on the fuel surcharge waiver for the BPCL SBI Card?",
        "sbi-bpcl-tnc",
        "Fuel Surcharge Waiver applicable only on BPCL Fuel transactions upto",
    ),
    Probe(
        "What is the base cashback rate on the Axis ACE credit card?",
        "axis-ace-tnc",
        "will earn a base cashback of 1.5%",
    ),
)

MODES: tuple[tuple[str, bool], ...] = (
    ("bm25", False),
    ("dense", False),
    ("hybrid", False),
    ("hybrid", True),
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def is_gold(probe: Probe, source_id: str, text: str) -> bool:
    return source_id == probe.source_id and _norm(probe.snippet) in _norm(text)


def hit_is_gold(probe: Probe, hit: VectorHit) -> bool:
    return is_gold(probe, str(hit.payload.get("source_id")), hit.text)


@cache
def _chunks(strategy: str) -> tuple[Chunk, ...]:
    return tuple(load_chunks(strategy))


def all_configs() -> Iterator[VectorConfig]:
    pool = get_settings().retrieval.candidate_pool
    for strategy in STRATEGIES:
        for embedder in get_settings().retrieval.embedders:
            for mode, rerank in MODES:
                yield VectorConfig.model_validate(
                    {
                        "strategy": strategy,
                        "embedder": embedder,
                        "mode": mode,
                        "rerank": rerank,
                        "k": K,
                        "candidate_pool": pool,
                    }
                )


@pytest.fixture(scope="module")
def client() -> QdrantClient:
    qdrant = get_client(get_settings().retrieval.qdrant_url)
    try:
        qdrant.get_collections()
    except Exception as error:  # pragma: no cover - only without the services
        pytest.skip(f"Qdrant is not reachable ({error}); run `make services`")
    return qdrant


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_every_probe_has_exactly_located_gold(strategy: str) -> None:
    """The probes themselves: each snippet occurs in its source, under the stated paragraph."""
    for probe in PROBES:
        gold = [c for c in _chunks(strategy) if is_gold(probe, c.source_id, c.text)]
        assert gold, f"{strategy}: no chunk contains the snippet of {probe.question!r}"
        if strategy == "structural" and probe.para_id:
            assert any(probe.para_id in c.para_ids for c in gold), (probe.question, gold)


def test_collections_match_chunk_files(client: QdrantClient) -> None:
    for strategy in STRATEGIES:
        expected = count_chunk_lines(strategy)
        for embedder in get_settings().retrieval.embedders:
            name = collection_name(strategy, embedder)
            assert collection_count(client, name) == expected, f"{name}: run `make index`"


def recall_at_k(config: VectorConfig, client: QdrantClient) -> tuple[float, list[str]]:
    retriever = VectorRetriever.from_settings(config, client)
    missed = []
    for probe in PROBES:
        hits = retriever.search(probe.question).hits
        if not any(hit_is_gold(probe, hit) for hit in hits[:K]):
            missed.append(probe.question)
    return 1 - len(missed) / len(PROBES), missed


def test_recall_at_5_per_configuration(client: QdrantClient) -> None:
    results = {config.label: recall_at_k(config, client) for config in all_configs()}
    print(f"\nrecall@{K} on {len(PROBES)} probes")
    for label, (recall, missed) in results.items():
        print(f"  {label:<40} {recall:.2f}  missed: {missed}")
    # Acceptance: the full pipeline finds the right passage for most probes.
    for embedder in get_settings().retrieval.embedders:
        recall, missed = results[f"structural/{embedder}/hybrid+rerank"]
        assert recall >= 0.8, (embedder, missed)


def test_payload_filters_restrict_hits(client: QdrantClient) -> None:
    config = VectorConfig(strategy="structural", embedder="bge-base", mode="hybrid", k=10)
    retriever = VectorRetriever.from_settings(config, client)
    hdfc = retriever.search("late payment charges", SearchFilter(issuers=["hdfc"])).hits
    assert hdfc
    assert all(hit.payload["issuer"] == "hdfc" for hit in hdfc)
    regulation = retriever.search("late payment charges", SearchFilter(kinds=["regulation"])).hits
    assert regulation
    assert all(hit.payload["kind"] == "regulation" for hit in regulation)
    millennia = retriever.search("cashback", SearchFilter(card_ids=["hdfc-millennia"])).hits
    assert millennia
    assert all("hdfc-millennia" in hit.payload["cards"] for hit in millennia)


def test_hits_carry_contract_evidence_ids(client: QdrantClient) -> None:
    config = VectorConfig(strategy="structural", embedder="bge-base", mode="bm25", k=3)
    result = VectorRetriever.from_settings(config, client).search(PROBES[0].question)
    assert len(result.hits) == 3
    for hit in result.hits:
        assert hit.evidence_id == f"chunk:{hit.chunk_id}"
        assert hit.chunk_id.split(":")[1] == "structural"
