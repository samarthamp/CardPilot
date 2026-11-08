"""`cardpilot llm ...`: smoke test, dry run and usage ledger."""

from __future__ import annotations

import time
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from cardpilot.config import get_settings, resolve_path
from cardpilot.llm.client import LLMClient
from cardpilot.llm.ledger import read_entries, summarize
from cardpilot.llm.smoke import (
    estimate_overhead,
    project_usage,
    run_dry_run,
    run_smoke,
    save_report,
    summarize_dry_run,
)

app = typer.Typer(help="LLM layer: smoke test, dry run and usage ledger.", no_args_is_help=True)
console = Console()


def client_for_run(prefix: str) -> LLMClient:
    """An LLMClient whose ledger file is named after this run."""
    client = LLMClient(get_settings().llm, run_id=f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}")
    console.print(f"Claude Code CLI [bold]{client.cli_version}[/] at {client.binary}")
    return client


@app.command()
def smoke() -> None:
    """LIVE: one short call per model, a structured-output call and the sealing canary."""
    client = client_for_run("smoke")
    results = run_smoke(client)
    table = Table(title="LLM smoke test")
    for column in ("check", "result", "model", "in", "cache read", "cache write", "out"):
        table.add_column(column)
    for column in ("notional $", "cli ms"):
        table.add_column(column)
    table.add_column("detail", overflow="fold")
    for r in results:
        table.add_row(
            r.name,
            "[green]PASS[/]" if r.ok else "[red]FAIL[/]",
            r.model,
            str(r.input_tokens),
            str(r.cache_read_tokens),
            str(r.cache_creation_tokens),
            str(r.output_tokens),
            f"{r.notional_cost_usd:.4f}",
            str(r.cli_duration_ms),
            escape(r.detail),
        )
    console.print(table)
    console.print(f"Ledger: {client.ledger.path}")
    if not all(r.ok for r in results):
        raise typer.Exit(code=1)


@app.command("dry-run")
def dry_run(
    total: int = typer.Option(
        50, "--total", "-n", min=10, help="Requests to make, including 4 cache-hit checks."
    ),
) -> None:
    """LIVE: representative calls of every type; tokens per call and a budget projection."""
    client = client_for_run("dryrun")
    console.print(f"Up to {client.settings.max_concurrency} calls in parallel ...")
    report = run_dry_run(client, total=total)
    path = save_report(report, resolve_path(Path("runs/dry_run")))

    table = Table(title="Per call type (means over live calls)")
    for column in ("shape", "model", "effort", "calls", "input (all)", "of which cache read"):
        table.add_column(column)
    for column in ("output", "turns", "cli ms", "notional $"):
        table.add_column(column)
    for row in summarize_dry_run(report):
        table.add_row(
            row["shape"],
            row["model"],
            str(row["effort"]),
            str(row["calls"]),
            f"{row['mean_total_input']:,.0f}",
            f"{row['mean_cache_read']:,.0f}",
            f"{row['mean_output']:,.0f}",
            f"{row['mean_turns']:.1f}",
            f"{row['mean_cli_ms']:,.0f}",
            f"{row['mean_notional_usd']:.4f}",
        )
    console.print(table)
    overhead, chars_per_token = estimate_overhead(report)
    console.print(
        f"Fit over live calls: fixed CLI context ~{overhead:,.0f} input tokens per call; "
        f"~{chars_per_token:.2f} prompt characters per token"
    )

    projection = Table(title="Projection for the planned experiment matrix (no cache sharing)")
    for column in ("tier", "calls", "tokens", "notional $"):
        projection.add_column(column)
    for tier, values in project_usage(report).items():
        projection.add_row(
            tier,
            f"{values['calls']:,.0f}",
            f"{values['tokens'] / 1e6:,.1f}M",
            f"{values['notional_usd']:,.2f}",
        )
    console.print(projection)
    console.print(
        f"Cache check: {report.cache_check_hits}/{report.cache_check_total} repeated requests "
        "were served from the cache"
    )
    console.print(f"Report: {path}\nLedger: {client.ledger.path}")
    if report.errors:
        for error in report.errors:
            console.print(f"[red]error[/] {escape(error)}")
        raise typer.Exit(code=1)


@app.command()
def usage(
    run_id: str | None = typer.Argument(None, help="Only this run (default: every run)."),
) -> None:
    """Summarise the usage ledger: requests, cache hits, tokens and notional cost per model."""
    ledger_dir = resolve_path(get_settings().llm.ledger_dir)
    paths = [ledger_dir / f"{run_id}.jsonl"] if run_id else sorted(ledger_dir.glob("*.jsonl"))
    rows = summarize(read_entries(path for path in paths if path.exists()))
    table = Table(title=f"LLM usage ({run_id or 'all runs'})")
    columns = ("model", "requests", "hits", "errors", "input", "cache read", "cache write")
    for column in (*columns, "output", "notional $", "p50 ms", "p95 ms"):
        table.add_column(column)
    for row in rows:
        table.add_row(
            row["model"],
            str(row["requests"]),
            str(row["cache_hits"]),
            str(row["errors"]),
            f"{row['input_tokens']:,}",
            f"{row['cache_read_tokens']:,}",
            f"{row['cache_creation_tokens']:,}",
            f"{row['output_tokens']:,}",
            f"{row['notional_cost_usd']:.4f}",
            f"{row['p50_wall_ms']:,.0f}",
            f"{row['p95_wall_ms']:,.0f}",
        )
    console.print(table)
