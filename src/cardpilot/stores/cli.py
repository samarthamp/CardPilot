"""`cardpilot index ...`: build and inspect the Qdrant chunk collections."""

from __future__ import annotations

import time

import typer
from rich.console import Console
from rich.table import Table

from cardpilot.config import get_settings
from cardpilot.stores.qdrant import (
    STRATEGIES,
    build_index,
    collection_count,
    collection_name,
    count_chunk_lines,
    get_client,
    load_chunks,
    sources_by_id,
)

app = typer.Typer(
    help="Vector index (Qdrant): build and check the collections.", no_args_is_help=True
)
console = Console()


def _pick(value: str | None, allowed: list[str], what: str) -> list[str]:
    if value is None:
        return allowed
    if value not in allowed:
        raise typer.BadParameter(f"unknown {what} {value!r}; choose from {allowed}")
    return [value]


@app.command()
def build(
    strategy: str | None = typer.Option(None, help="structural or fixed (default: both)."),
    embedder: str | None = typer.Option(None, help="Embedder short name (default: all)."),
) -> None:
    """(Re)build one collection per (chunker × embedder). Embeddings are cached on disk."""
    from cardpilot.retrieval.embed import get_embedder, get_sparse_encoder, vram_peak_mib

    settings = get_settings().retrieval
    strategies = _pick(strategy, list(STRATEGIES), "strategy")
    embedders = _pick(embedder, list(settings.embedders), "embedder")
    client = get_client(settings.qdrant_url)
    sources = sources_by_id()
    chunks = {s: load_chunks(s) for s in strategies}
    sparse = get_sparse_encoder()

    table = Table(title="Qdrant collections")
    for column in ("collection", "points", "dim", "dense s", "bm25 s", "upsert s", "total s"):
        table.add_column(column, no_wrap=column == "collection")
    for name in embedders:
        start = time.perf_counter()
        dense = get_embedder(name)
        for s in strategies:
            report = build_index(client, s, dense, sparse, chunks=chunks[s], sources=sources)
            table.add_row(
                report.collection,
                str(report.points),
                str(report.dim),
                f"{report.dense_s:.1f}" + (" (cached)" if report.cache_hit else ""),
                f"{report.sparse_s:.1f}",
                f"{report.upsert_s:.1f}",
                f"{report.total_s:.1f}",
            )
        console.print(f"{name}: {time.perf_counter() - start:.1f} s including the model load")
    console.print(table)
    peak = vram_peak_mib()
    if peak:  # None without a GPU, 0 when every embedding came from the cache
        console.print(f"Peak VRAM allocated by PyTorch: {peak:,.0f} MiB")


@app.command()
def status() -> None:
    """Point count of every expected collection against its chunk file."""
    settings = get_settings().retrieval
    client = get_client(settings.qdrant_url)
    table = Table(title=f"Qdrant at {settings.qdrant_url}")
    for column in ("collection", "points", "chunks", "ok"):
        table.add_column(column, no_wrap=column == "collection")
    all_ok = True
    for s in STRATEGIES:
        expected = count_chunk_lines(s)
        for name in settings.embedders:
            collection = collection_name(s, name)
            count = collection_count(client, collection)
            ok = count == expected
            all_ok &= ok
            table.add_row(
                collection,
                "missing" if count is None else str(count),
                str(expected),
                "yes" if ok else "NO",
            )
    console.print(table)
    if not all_ok:
        raise typer.Exit(code=1)


@app.command()
def search(
    query: str = typer.Argument(..., help="The question."),
    strategy: str = typer.Option("structural"),
    embedder: str = typer.Option("bge-base"),
    mode: str = typer.Option("hybrid", help="bm25, dense or hybrid."),
    rerank: bool = typer.Option(False, "--rerank/--no-rerank"),
    k: int = typer.Option(5),
) -> None:
    """Run one query against a collection and print the hits (for manual checks)."""
    from cardpilot.retrieval.vector import VectorConfig, VectorRetriever

    if mode not in ("bm25", "dense", "hybrid"):
        raise typer.BadParameter(f"unknown mode {mode!r}")
    config = VectorConfig.model_validate(
        {
            "strategy": strategy,
            "embedder": embedder,
            "mode": mode,
            "rerank": rerank,
            "k": k,
            "candidate_pool": get_settings().retrieval.candidate_pool,
        }
    )
    result = VectorRetriever.from_settings(config).search(query)
    table = Table(title=f"{config.label}: {query}")
    for column in ("#", "score", "evidence", "paras", "text"):
        table.add_column(column, no_wrap=column != "text")
    for hit in result.hits:
        paras = ",".join(hit.payload.get("para_ids") or [])
        table.add_row(
            str(hit.rank),
            f"{hit.score:.3f}",
            hit.evidence_id,
            paras,
            hit.text[:120].replace("\n", " "),
        )
    console.print(table)
    console.print(
        f"encode {result.encode_ms:.0f} ms · search {result.search_ms:.0f} ms · "
        f"rerank {result.rerank_ms:.0f} ms"
    )
