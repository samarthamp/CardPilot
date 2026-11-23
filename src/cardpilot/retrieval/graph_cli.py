"""`cardpilot graph ...`: ask the graph retriever, or run one template (manual checks)."""

from __future__ import annotations

import json
import time
from typing import Literal

import typer
from rich.console import Console
from rich.markup import escape
from rich.syntax import Syntax
from rich.table import Table

from cardpilot.config import get_settings

app = typer.Typer(
    help="Graph retrieval over Neo4j: Cypher templates and Text2Cypher (LIVE: uses query_gen).",
    no_args_is_help=True,
)
console = Console()

Mode = Literal["templates", "text2cypher", "both"]


@app.command()
def ask(
    question: str = typer.Argument(..., help="The question, in the user's words."),
    mode: str = typer.Option(
        None, "--mode", "-m", help="templates | text2cypher | both (default: config graph.mode)."
    ),
    rows: int = typer.Option(15, help="Rows to print."),
    as_json: bool = typer.Option(False, "--json", help="Print the full result as JSON."),
) -> None:
    """LIVE (unless cached): answer one question from the knowledge graph."""
    from cardpilot.llm.client import LLMClient
    from cardpilot.retrieval.graph import open_retriever

    if mode is not None and mode not in ("templates", "text2cypher", "both"):
        raise typer.BadParameter("mode must be templates, text2cypher or both")
    settings = get_settings()
    client = LLMClient(settings.llm, run_id=f"graph-ask-{time.strftime('%Y%m%d-%H%M%S')}")
    retriever, close = open_retriever(client)
    try:
        result = retriever.ask(question, mode=mode)  # type: ignore[arg-type]
    finally:
        close()
    if as_json:
        console.print_json(json.dumps(result.model_dump(mode="json")))
        raise typer.Exit(1 if result.error else 0)

    for i, attempt in enumerate(result.attempts, 1):
        status = "[green]ok[/]" if attempt.stage == "ok" else f"[red]{attempt.stage}[/]"
        what = (
            f"template {attempt.template_id} {json.dumps(attempt.params, sort_keys=True)}"
            if attempt.path == "template"
            else "text2cypher"
        )
        console.print(
            f"[bold]Attempt {i}[/] {status} {escape(what)}: {escape(attempt.explanation)}"
        )
        if attempt.path == "text2cypher" and attempt.cypher:
            console.print(Syntax(attempt.cypher, "cypher", word_wrap=True))
        if attempt.error:
            console.print(f"[red]{escape(attempt.error)}[/]")
    if result.error:
        console.print(f"[red]Failed:[/] {escape(result.error)}")
    else:
        _print_rows(result.columns, result.rows[:rows], result.row_count, result.truncated)
        shown = result.evidence_ids[:12]
        more = f" (+{len(result.evidence_ids) - 12})" if len(result.evidence_ids) > 12 else ""
        console.print(f"evidence: {', '.join(shown)}{more}")
    tokens = result.tokens
    console.print(
        f"path {result.path}, fell back {result.fell_back}, llm calls {result.llm_calls} "
        f"(cache hits {result.cache_hits}), retried {result.retried}, tokens in {tokens['in']} / "
        f"cache read {tokens['cache_read']} / cache write {tokens['cache_write']} / out "
        f"{tokens['out']}, notional ${result.notional_usd:.4f}, llm {result.llm_ms:.0f} ms, "
        f"db {result.db_ms:.0f} ms"
    )
    if result.error:
        raise typer.Exit(1)


@app.command()
def template(
    template_id: str = typer.Argument(..., help="Template id (see `cardpilot graph templates`)."),
    params: str = typer.Argument("{}", help='Parameters as JSON, e.g. \'{"card": "axis-ace"}\'.'),
    rows: int = typer.Option(15, help="Rows to print."),
) -> None:
    """Run one template directly (no LLM call)."""
    from cardpilot.retrieval.graph import GraphRetriever, Neo4jExecutor, rows_and_evidence
    from cardpilot.stores.neo4j import get_driver

    settings = get_settings()
    driver = get_driver(settings.kg)
    try:
        retriever = GraphRetriever(
            None,  # no LLM needed to run a template
            settings=settings.graph,
            executor=Neo4jExecutor(driver, settings.kg),
        )
        values, raw = retriever.run_template(template_id, json.loads(params))
        result_rows, evidence = rows_and_evidence(
            raw.keys, raw.records, retriever.vocab, settings.graph.max_text_chars
        )
    finally:
        driver.close()
    console.print(f"params: {json.dumps(values, sort_keys=True)}")
    _print_rows(raw.keys, result_rows[:rows], len(result_rows), raw.truncated)
    console.print(f"evidence: {', '.join(evidence[:12])}" + (" ..." if len(evidence) > 12 else ""))


@app.command("templates")
def list_templates() -> None:
    """List the template catalogue."""
    from cardpilot.kg.templates import TEMPLATES

    table = Table(title=f"{len(TEMPLATES)} Cypher templates")
    for column in ("id", "type", "parameters", "description"):
        table.add_column(column)
    for t in TEMPLATES:
        params = ", ".join(p.name + ("" if p.required else "?") for p in t.params)
        table.add_row(t.id, t.qtype, params, t.description)
    console.print(table)


def _print_rows(columns: list[str], rows: list[dict[str, object]], total: int, cut: bool) -> None:
    if len(columns) > 6:  # too wide for a table: one block per row
        console.print(f"[bold]{total} rows{' (truncated)' if cut else ''}[/]")
        for i, row in enumerate(rows, 1):
            cells = [f"{c}={_cell(row.get(c))}" for c in columns if row.get(c) not in (None, "")]
            console.print(f"[bold]{i}.[/] " + escape("; ".join(cells)))
        return
    table = Table(title=f"{total} rows{' (truncated)' if cut else ''}")
    for column in columns:
        table.add_column(column, overflow="fold", max_width=40)
    for row in rows:
        table.add_row(*(escape(_cell(row.get(c))) for c in columns))
    console.print(table)


def _cell(value: object) -> str:
    if value is None:
        return ""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return text if len(text) <= 120 else text[:119] + "…"
