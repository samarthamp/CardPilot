"""`cardpilot api serve`: the local demo API (FastAPI + SSE) on 127.0.0.1."""

from __future__ import annotations

import typer

app = typer.Typer(help="The local demo API (POST /ask, SSE). Never exposed beyond this machine.")

LOOPBACK = ("127.0.0.1", "localhost", "::1")


@app.command("serve")
def serve(
    port: int = typer.Option(8000, "--port", "-p", help="Port on 127.0.0.1."),
    host: str = typer.Option("127.0.0.1", "--host", help="Loopback address only."),
) -> None:
    """Serve the demo API. Arms load on first use (A5 loads the retrieval models, ~3 GB)."""
    import uvicorn

    if host not in LOOPBACK:
        raise typer.BadParameter("the demo is local only; use 127.0.0.1", param_hint="--host")
    uvicorn.run(
        "cardpilot.api.app:create_app",
        factory=True,
        host=host,
        port=port,
        workers=1,
        log_level="info",
    )
