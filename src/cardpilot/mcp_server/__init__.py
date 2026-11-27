"""An MCP server exposing CardPilot's stores as read-only tools (see ``docs/mcp.md``).

:mod:`.tools` holds the tools as plain methods (no MCP types), :mod:`.server` registers them with
the ``mcp`` SDK and opens the live stores, :mod:`.cli` is ``cardpilot mcp serve``.
"""
