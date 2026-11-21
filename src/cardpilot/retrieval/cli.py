"""`cardpilot models ...`: download the local retrieval models."""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from cardpilot.config import get_settings
from cardpilot.retrieval.models import MODELS_LOCK, download_all

app = typer.Typer(help="Local retrieval models (embedders, reranker).", no_args_is_help=True)
console = Console()


@app.command()
def download() -> None:
    """Download the embedders, reranker and BM25 model; pin their revisions in the lock file."""
    lock = download_all(get_settings().retrieval)
    table = Table(title=f"Models ({MODELS_LOCK.name})")
    for column in ("model", "revision"):
        table.add_column(column)
    for repo_id, entry in lock.items():
        table.add_row(repo_id, entry["revision"][:12])
    console.print(table)
