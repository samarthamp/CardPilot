"""Command line entry point: run ``cardpilot --help``. Each package adds one command group."""

from __future__ import annotations

import logging

import typer
from rich.console import Console
from rich.logging import RichHandler

from cardpilot.agent.cli import ask as ask_command
from cardpilot.api.cli import app as api_app
from cardpilot.audit.cli import app as audit_app
from cardpilot.catalog.cli import app as catalog_app
from cardpilot.evaluation.cli import app as eval_app
from cardpilot.evaluation.golden.cli import app as golden_app
from cardpilot.ingest.cli import app as data_app
from cardpilot.kg.cli import app as kg_app
from cardpilot.llm.cli import app as llm_app
from cardpilot.mcp_server.cli import app as mcp_app
from cardpilot.retrieval.cli import app as models_app
from cardpilot.retrieval.graph_cli import app as graph_app
from cardpilot.retrieval.sql_cli import app as sql_app
from cardpilot.stores.cli import app as index_app

app = typer.Typer(
    help="CardPilot: agentic credit-card copilot over vector, graph and SQL stores.",
    no_args_is_help=True,
)
app.add_typer(llm_app, name="llm")
app.add_typer(data_app, name="data")
app.add_typer(catalog_app, name="catalog")
app.add_typer(models_app, name="models")
app.add_typer(index_app, name="index")
app.add_typer(sql_app, name="sql")
app.add_typer(audit_app, name="audit")
app.add_typer(kg_app, name="kg")
app.add_typer(graph_app, name="graph")
app.add_typer(eval_app, name="eval")
app.add_typer(golden_app, name="golden")
app.add_typer(mcp_app, name="mcp")
app.add_typer(api_app, name="api")

app.command("ask")(ask_command)


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v", help="Debug logging.")) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=Console(stderr=True), show_path=False)],
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per request is noise


if __name__ == "__main__":
    app()
