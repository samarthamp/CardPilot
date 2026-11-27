"""`cardpilot mcp ...`: run the MCP server on stdio."""

from __future__ import annotations

import logging

import typer

app = typer.Typer(help="MCP server exposing the stores as read-only tools (stdio).")


@app.command()
def serve(
    user: str = typer.Option(
        None,
        "--user",
        "-u",
        help="Cardholder id (e.g. u0001) fixed for the session; default $CARDPILOT_MCP_USER. "
        "Without one the SQL tools are off.",
    ),
    warmup: bool = typer.Option(
        False, help="Load the retrieval models at start-up instead of on the first search."
    ),
) -> None:
    """Serve the tools over stdio (no network listener, no LLM calls); an MCP client starts it."""
    from cardpilot.mcp_server.server import serve as run

    # stdout carries the protocol; logs go to stderr only.
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        run(user, warmup=warmup)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
