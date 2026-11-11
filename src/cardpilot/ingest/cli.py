"""`cardpilot data ...`: fetch, parse and chunk the source documents."""

from __future__ import annotations

import json

import typer
from rich.console import Console
from rich.table import Table

from cardpilot.ingest.chunk import Strategy, chunk_document
from cardpilot.ingest.fetch import fetch_all
from cardpilot.ingest.manifest import load_lock, load_manifest, save_lock
from cardpilot.ingest.parse import ParsedDocument, parse_source
from cardpilot.paths import CHUNKS_DIR, PARSED_DIR
from cardpilot.synth.cli import synth

app = typer.Typer(
    help="Source documents (fetch, parse, chunk) and the synthetic warehouse (synth).",
    no_args_is_help=True,
)
app.command("synth")(synth)
console = Console()


@app.command()
def fetch(
    only: list[str] = typer.Option([], "--only", help="Fetch only these source ids."),
    force: bool = typer.Option(False, help="Download again even if the file is unchanged."),
) -> None:
    """Download manifest sources into data/raw/ and update sources.lock.json."""
    sources = [s for s in load_manifest() if not only or s.id in only]
    lock = load_lock()
    results = fetch_all(sources, lock, force=force)
    save_lock(lock)
    table = Table(title="Fetch results")
    for column in ("source", "status", "bytes", "detail"):
        table.add_column(column)
    for r in results:
        colour = {"downloaded": "green", "cached": "cyan"}.get(r.status, "red")
        size = f"{r.entry.bytes:,}" if r.entry else "-"
        table.add_row(r.source_id, f"[{colour}]{r.status}[/]", size, r.detail)
    console.print(table)
    if any(r.status == "failed" for r in results):
        raise typer.Exit(code=1)


@app.command()
def parse(
    only: list[str] = typer.Option([], "--only", help="Parse only these source ids."),
) -> None:
    """Extract page-numbered text (and PDF tables) into data/interim/parsed/."""
    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    table = Table(title="Parsed documents")
    for column in ("source", "pages", "characters", "tables"):
        table.add_column(column)
    for source in load_manifest():
        if only and source.id not in only:
            continue
        document = parse_source(source)
        (PARSED_DIR / f"{source.id}.json").write_text(document.model_dump_json(indent=1))
        tables = sum(len(page.tables) for page in document.pages)
        table.add_row(source.id, str(len(document.pages)), f"{len(document.text):,}", str(tables))
    console.print(table)


def load_parsed(source_id: str) -> ParsedDocument:
    return ParsedDocument.model_validate_json((PARSED_DIR / f"{source_id}.json").read_text())


@app.command()
def chunk() -> None:
    """Chunk every parsed document with both strategies into data/processed/chunks/."""
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    strategies: tuple[Strategy, ...] = ("structural", "fixed")
    counts: dict[str, dict[str, int]] = {}
    handles = {s: (CHUNKS_DIR / f"{s}.jsonl").open("w", encoding="utf-8") for s in strategies}
    try:
        for source in load_manifest():
            document = load_parsed(source.id)
            for strategy in strategies:
                chunks = chunk_document(document, strategy)
                counts.setdefault(source.id, {})[strategy] = len(chunks)
                for c in chunks:
                    handles[strategy].write(json.dumps(c.model_dump(), ensure_ascii=False) + "\n")
    finally:
        for handle in handles.values():
            handle.close()
    table = Table(title="Chunks per source")
    for column in ("source", *strategies):
        table.add_column(column)
    for source_id, by_strategy in counts.items():
        table.add_row(source_id, *(str(by_strategy[s]) for s in strategies))
    console.print(table)
