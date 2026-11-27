"""``python -m cardpilot.mcp_server [--user u0001]``: the same as ``cardpilot mcp serve``."""

from cardpilot.mcp_server.cli import app

if __name__ == "__main__":
    app(prog_name="cardpilot-mcp")
