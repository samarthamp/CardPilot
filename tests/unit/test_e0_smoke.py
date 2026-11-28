"""E0 end to end against the live Qdrant collections and the real bge-base / BM25 encoders, on 5
draft T1 items (no qwen, no reranker). Needs `make services` and `make index`; loads one small
model (~1.4 GB RSS). Run: ``uv run pytest -m integration tests/unit/test_e0_smoke.py``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cardpilot.config import REPO_ROOT, get_settings
from cardpilot.evaluation import e0

pytestmark = pytest.mark.integration

DRAFT_T1 = REPO_ROOT / "evals" / "golden" / "v1" / "draft" / "t1.jsonl"


def _qdrant_up() -> bool:
    try:
        from cardpilot.stores.qdrant import get_client

        get_client(get_settings().retrieval.qdrant_url, timeout=3).get_collections()
    except Exception:
        return False
    return True


@pytest.mark.skipif(not DRAFT_T1.exists(), reason="no draft T1 golden file")
def test_e0_smoke_bge_base(tmp_path: Path) -> None:
    if not _qdrant_up():
        pytest.skip("Qdrant is not running")
    options = e0.E0Options(
        golden=[DRAFT_T1],
        allow_unfrozen=True,
        types=("T1",),
        limit=5,
        embedders=("bge-base",),
        rerank=(False,),
        out_dir=tmp_path / "out",
        cache_path=tmp_path / "cache.jsonl",
        n_resamples=500,
    )
    report = e0.run_e0(options)
    assert report.pilot
    assert report.n_items == {"T1": 5}
    assert report.n_configs == 6  # bm25 once per chunker + dense/hybrid x bge-base
    assert report.stats.searches_run == 30
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    configs = summary["slices"]["T1"]["configs"]
    assert set(configs) == {
        f"{s}/{e}/{m}"
        for s in ("structural", "fixed")
        for e, m in (("any", "bm25"), ("bge-base", "dense"), ("bge-base", "hybrid"))
    }
    assert all(0.0 <= c["ndcg@10"]["estimate"] <= 1.0 for c in configs.values())
    # the second run is served entirely from the cache, without loading a model
    again = e0.run_e0(options)
    assert again.stats.searches_run == 0
    assert again.stats.searches_cached == 30
