# MCP server

CardPilot exposes its three stores to any MCP client (Claude Code, Claude Desktop, or the E6
"Claude Code headless + CardPilot's MCP tools" arm) as read-only tools. The server is built on the
official `mcp` Python SDK (2.x) and lives in `src/cardpilot/mcp_server/`.

- **Transport:** stdio only. The client starts the server as a subprocess; no port is opened.
- **No LLM calls:** the tools retrieve, the client model reasons.
- **One cardholder per server:** the cardholder is fixed at start-up (`--user u0001` or
  `CARDPILOT_MCP_USER`) and no tool takes a user id. Without a cardholder the SQL tools are not
  offered; documents and the graph still work.
- **Same safety path as the pipelines:** SQL goes through `validate_sql`, per-user `scope_query`
  CTEs and the locked-down read-only warehouse; Cypher goes through `validate_cypher`, Neo4j's
  `EXPLAIN` read-only check and a read transaction; templates go through `validate_params`.
- **Output is data:** every result wraps retrieved content in `<data source="...">` blocks after
  the standard "untrusted data" preamble and ends with the evidence ids to cite.

## Tools

| Tool | What it does |
|---|---|
| `search_documents(query, k?, filters?)` | Hybrid BM25 + dense search with reranking (the A1 configuration, `arms.a1.vector`) over RBI and bank document passages. `filters`: `source_ids`, `kinds`, `issuers`, `card_ids`. Hits carry `chunk:` ids, source title, URL and pages |
| `list_graph_templates()` | The Cypher template catalogue and the graph vocabulary (cards, issuers, categories, fee kinds, topics, regulations, merchants) |
| `run_graph_template(template_id, params)` | One template with validated parameters; rows with `kg:` ids (and `chunk:` ids for clause text) |
| `graph_schema()` | The Text2Cypher schema card (labels, properties, relationships, conventions, examples) and the rules `run_cypher` enforces |
| `run_cypher(cypher)` | One read-only Cypher query through the Text2Cypher validator, minus the LLM |
| `sql_schema()` | The warehouse schema card and example queries (cardholder only) |
| `run_sql(sql)` | One DuckDB `SELECT`, validated, scoped to the cardholder, row-capped; `sql:` ids (cardholder only) |
| `get_evidence(evidence_id)` | Resolves `chunk:<id>`, `kg:<Label>:<key>` or `sql:<table>:<id>` to its content; `sql:query:<hash>` re-runs a query this server ran. Records only for the server's cardholder |

The first `search_documents` call loads the retrieval models (about 3 GB of RAM, a few seconds
on the GPU); pass `--warmup` to load them at start-up instead.

## Running it

The stores must be up (`make services`, with `make index`, `make kg` and `make synth` done).

```bash
uv run cardpilot mcp serve --user u0001     # what a client runs; speaks MCP on stdin/stdout
make mcp CARDHOLDER=u0001               # the same through make
uv run python -m cardpilot.mcp_server       # without a cardholder (no SQL tools)
```

## Client configuration

A project-scoped `.mcp.json` (Claude Code reads it from the project root; adjust the path):

```json
{
  "mcpServers": {
    "cardpilot": {
      "command": "uv",
      "args": [
        "run", "--quiet", "--directory", "/path/to/cardpilot",
        "cardpilot", "mcp", "serve", "--user", "u0001"
      ]
    }
  }
}
```

The equivalent Claude Code command (not run by the project; register it yourself if you want it):

```text
claude mcp add cardpilot --scope project -- uv run --quiet --directory /path/to/cardpilot cardpilot mcp serve --user u0001
```

Claude Desktop takes the same `command` / `args` under `mcpServers` in its own config file.

## Tests

- `tests/unit/test_mcp_server.py`: every tool over fakes, and the MCP layer in-process (tools
  listed, validation errors returned as tool errors, user scoping, row caps).
- `tests/integration/test_mcp_stdio.py` (`pytest -m integration`): launches the server over
  stdio with the SDK's client, lists the tools and calls each one against the live stores.
