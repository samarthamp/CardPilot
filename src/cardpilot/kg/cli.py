"""`cardpilot kg ...`: build and inspect the Neo4j knowledge graph."""

from __future__ import annotations

from collections import Counter

import typer
from rich.console import Console
from rich.table import Table

from cardpilot.kg.build import PARTS, REVIEW_SAMPLE, BuildReport, build, kg_dir
from cardpilot.kg.extract import flag_rate, migrate_to_locators
from cardpilot.kg.locator import SourceTexts
from cardpilot.stores.neo4j import driver_session, graph_counts

app = typer.Typer(help="Knowledge graph (Neo4j): build and inspect.", no_args_is_help=True)
console = Console()


def _counts_tables(nodes: Counter[str], rels: Counter[str]) -> None:
    for title, counter in (("Nodes by label", nodes), ("Relationships by type", rels)):
        table = Table(title=title)
        table.add_column("name")
        table.add_column("count", justify="right")
        for name, count in sorted(counter.items()):
            table.add_row(name, str(count))
        table.add_row("[bold]total[/]", f"[bold]{sum(counter.values())}[/]")
        console.print(table)


def _extraction_summary(report: BuildReport) -> None:
    if report.raws and not report.llm_used:
        console.print(
            f"Links rebuilt from {kg_dir() / 'extractions.jsonl'} "
            f"({len(report.raws)} recorded batches); no LLM call made."
        )
    elif report.raws:
        table = Table(title="kg_extractor calls (this build)")
        for column in ("batch", "items", "model", "cache", "in", "cache read", "cache write"):
            table.add_column(column)
        table.add_column("out", justify="right")
        table.add_column("notional $", justify="right")
        for raw in report.raws:
            table.add_row(
                raw.batch_id,
                str(len(raw.items)),
                raw.model,
                "hit" if raw.cache_hit else "live",
                str(raw.usage["input"]),
                str(raw.usage["cache_read"]),
                str(raw.usage["cache_creation"]),
                str(raw.usage["output"]),
                f"{raw.notional_usd:.3f}",
            )
        console.print(table)
        live = [r for r in report.raws if not r.cache_hit]
        console.print(
            f"{len(report.raws)} batches, {len(live)} live calls, notional "
            f"${sum(r.notional_usd for r in report.raws):.2f} (cache hits cost nothing)"
        )
    if report.links:
        by_rel = Counter(link.rel for link in report.links)
        rates = ", ".join(f"{task} {rate:.1%}" for task, rate in flag_rate(report.links).items())
        console.print(f"Extracted links: {dict(by_rel)}")
        console.print(f"Quote-check failures: {rates}")
        console.print(f"Spot-check sample (never overwritten): {kg_dir() / REVIEW_SAMPLE}")


@app.command("build")
def build_command(
    part: str = typer.Option("all", "--part", help="regulation | links | product | all"),
    no_llm: bool = typer.Option(
        False, "--no-llm", help="Reuse data/kg/extractions.jsonl; make no LLM call."
    ),
) -> None:
    """(Re)build one part of the graph, or all of it. Each part is wiped and reloaded."""
    if part != "all" and part not in PARTS:
        raise typer.BadParameter(f"choose one of {[*PARTS, 'all']}")
    parts = list(PARTS) if part == "all" else [part]
    client = None
    if "links" in parts and not no_llm:
        from cardpilot.llm.cli import client_for_run

        client = client_for_run("kg")
    with driver_session() as driver:
        report = build(driver, parts, client=client)
        nodes, rels = graph_counts(driver)
    _extraction_summary(report)
    if report.product_skipped:
        console.print(f"[yellow]{len(report.product_skipped)} catalog facts not mapped:[/]")
        for line in report.product_skipped:
            console.print(f"  {line}")
    if client is not None:
        console.print(f"Ledger: {client.ledger.path}")
    _counts_tables(nodes, rels)


@app.command()
def status() -> None:
    """Node counts by label and relationship counts by type."""
    with driver_session() as driver:
        nodes, rels = graph_counts(driver)
    _counts_tables(nodes, rels)


@app.command("migrate-locators")
def migrate_locators_command() -> None:
    """One-off: replace verbatim source passages in data/kg/*.jsonl with locators (no LLM)."""
    counts = migrate_to_locators(kg_dir(), SourceTexts())
    for name, count in counts.items():
        console.print(f"{kg_dir() / name}: {count} passages replaced by locators")
