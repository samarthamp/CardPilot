"""`cardpilot sql ...`: ask the text-to-SQL retriever a question as one user (manual checks)."""

from __future__ import annotations

import json
import time

import typer
from rich.console import Console
from rich.markup import escape
from rich.syntax import Syntax
from rich.table import Table

from cardpilot.config import get_settings

app = typer.Typer(
    help="Text-to-SQL over the warehouse (LIVE: uses query_gen).", no_args_is_help=True
)
console = Console()


@app.command()
def ask(
    question: str = typer.Argument(..., help="The question, in the user's words."),
    user: str = typer.Option(..., "--user", "-u", help="Answer as this user, e.g. u0001."),
    rows: int = typer.Option(20, help="Rows to print."),
    as_json: bool = typer.Option(False, "--json", help="Print the full result as JSON."),
) -> None:
    """LIVE (unless cached): generate, validate and run SQL for one user's question."""
    from cardpilot.llm.client import LLMClient
    from cardpilot.retrieval.sql import SQLRetriever

    settings = get_settings()
    client = LLMClient(settings.llm, run_id=f"sql-ask-{time.strftime('%Y%m%d-%H%M%S')}")
    retriever = SQLRetriever(client, user, settings=settings.sql)
    result = retriever.ask(question)
    if as_json:
        console.print_json(json.dumps(result.model_dump(mode="json")))
        raise typer.Exit(1 if result.error else 0)

    for i, attempt in enumerate(result.attempts, 1):
        status = "[green]ok[/]" if attempt.stage == "ok" else f"[red]{attempt.stage}[/]"
        console.print(f"[bold]Attempt {i}[/] {status}: {escape(attempt.explanation)}")
        if attempt.sql:
            console.print(Syntax(attempt.sql, "sql", word_wrap=True))
        if attempt.error:
            console.print(f"[red]{escape(attempt.error)}[/]")
    if result.error:
        console.print(f"[red]Failed:[/] {escape(result.error)}")
    else:
        table = Table(title=f"{result.row_count} rows{' (truncated)' if result.truncated else ''}")
        for column in result.columns:
            table.add_column(column)
        for row in result.rows[:rows]:
            table.add_row(*("" if row[c] is None else escape(str(row[c])) for c in result.columns))
        console.print(table)
        shown = result.evidence_ids[:10]
        more = f" (+{len(result.evidence_ids) - 10})" if len(result.evidence_ids) > 10 else ""
        console.print(f"evidence: {', '.join(shown)}{more}")
    tokens = result.tokens
    console.print(
        f"llm calls {result.llm_calls} (cache hits {result.cache_hits}), retried {result.retried}, "
        f"tokens in {tokens['in']} / cache read {tokens['cache_read']} / cache write "
        f"{tokens['cache_write']} / out {tokens['out']}, notional ${result.notional_usd:.4f}, "
        f"llm {result.llm_ms:.0f} ms, exec {result.exec_ms:.0f} ms"
    )
    if result.error:
        raise typer.Exit(1)
