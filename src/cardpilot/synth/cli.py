"""`cardpilot data synth`: build the synthetic warehouse and verify it against the billing rules."""

from __future__ import annotations

import time
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from cardpilot.catalog.build import load_catalog
from cardpilot.catalog.schema import load_target_cards
from cardpilot.config import get_settings
from cardpilot.paths import DATA_DIR, PROCESSED_DIR
from cardpilot.synth.build import build_warehouse
from cardpilot.synth.checks import compare_with_labels, load_warehouse, run_all_checks
from cardpilot.synth.rules import build_card_rules

console = Console()


def synth(
    seed: int | None = typer.Option(None, help="Override synth.seed."),
    users: int | None = typer.Option(None, "--users", help="Override synth.n_users."),
    months: int | None = typer.Option(None, help="Override synth.months."),
    out: Path = typer.Option(PROCESSED_DIR, help="Output directory."),
    check: bool = typer.Option(True, help="Re-check every statement against rules 1-10."),
) -> None:
    """Generate the synthetic warehouse (DuckDB + Parquet), labels.duckdb and the manifest."""
    settings = get_settings().synth
    updates = {"seed": seed, "n_users": users, "months": months}
    settings = settings.model_copy(update={k: v for k, v in updates.items() if v is not None})
    began = time.perf_counter()
    readme = DATA_DIR / "README.md" if out.resolve() == PROCESSED_DIR.resolve() else None
    result = build_warehouse(settings, out, readme_path=readme)
    elapsed = time.perf_counter() - began

    table = Table(title=f"Synthetic warehouse ({elapsed:.1f} s) -> {out}")
    table.add_column("table")
    table.add_column("rows", justify="right")
    for name, rows in result.row_counts.items():
        table.add_row(name, f"{rows:,}")
    console.print(table)
    anomalies = Table(title="Injected anomalies")
    anomalies.add_column("type")
    anomalies.add_column("count", justify="right")
    for kind, count in result.anomaly_counts.items():
        anomalies.add_row(kind, str(count))
    total = sum(result.anomaly_counts.values())
    anomalies.add_row(
        "[bold]statements affected[/]",
        f"{total} / {result.n_statements} = {total / max(1, result.n_statements):.2%}",
    )
    console.print(anomalies)

    if not check:
        return
    rules, _ = build_card_rules(load_catalog(), load_target_cards())
    results = run_all_checks(load_warehouse(out / "warehouse.duckdb"), rules, settings.start)
    verdict = compare_with_labels(results, out / "labels.duckdb")
    report = Table(title="Rule checks (flagged statements vs injected labels)")
    for column in ("check", "flagged", "unexpected", "missed"):
        report.add_column(column)
    bad = False
    for name, (unexpected, missed) in verdict.items():
        bad |= bool(unexpected or missed)
        colour = "red" if unexpected or missed else "green"
        report.add_row(
            name,
            str(len({v.statement_id for v in results[name]})),
            f"[{colour}]{len(unexpected)}[/]",
            f"[{colour}]{len(missed)}[/]",
        )
    console.print(report)
    if bad:
        raise typer.Exit(code=1)
