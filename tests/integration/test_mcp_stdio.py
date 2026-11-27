"""The MCP server end to end: launched over stdio by the SDK's own client,
tools listed, every tool called against the live stores (needs `make services`, `make index`,
`make kg` and `make synth`). No LLM calls; the first document search loads the retrieval models
(~3 GB RAM) in the server process.

Run ``pytest -m integration -s tests/integration/test_mcp_stdio.py``.
"""

from __future__ import annotations

import sys
from typing import Any

import anyio
import pytest
from mcp import Client, StdioServerParameters

from cardpilot.config import REPO_ROOT
from cardpilot.mcp_server.server import TOOL_NAMES

pytestmark = pytest.mark.integration

USER = "u0001"
TIMEOUT_S = 300.0  # the first search loads the embedder and the reranker


def text_of(result: Any) -> str:
    return "\n".join(c.text for c in result.content)


def evidence_ids(text: str) -> list[str]:
    line = text.rsplit("Evidence ids (cite these): ", 1)[1]
    return [] if line == "(none)" else line.split(", ")


async def session(user: str | None, body: Any) -> Any:
    args = ["-m", "cardpilot.mcp_server", *(["--user", user] if user else [])]
    params = StdioServerParameters(command=sys.executable, args=args, cwd=str(REPO_ROOT))
    async with Client(params, read_timeout_seconds=TIMEOUT_S) as client:
        return await body(client)


def test_stdio_round_trip_lists_and_calls_every_tool() -> None:
    async def body(client: Client) -> dict[str, Any]:
        out: dict[str, Any] = {"tools": (await client.list_tools()).tools}
        calls: dict[str, tuple[str, dict[str, Any]]] = {
            "search": (
                "search_documents",
                {"query": "late payment charges only after three days past due", "k": 3},
            ),
            "filtered": (
                "search_documents",
                {"query": "annual fee waiver", "k": 2, "filters": {"issuers": ["hdfc"]}},
            ),
            "templates": ("list_graph_templates", {}),
            "template": (
                "run_graph_template",
                {"template_id": "card_fee_schedule", "params": {"card": "hdfc-millennia"}},
            ),
            "graph_schema": ("graph_schema", {}),
            "cypher": (
                "run_cypher",
                {"cypher": "MATCH (c:Card) RETURN c.card_id AS card_id ORDER BY card_id LIMIT 3"},
            ),
            "cypher_write": ("run_cypher", {"cypher": "MATCH (c:Card) DETACH DELETE c"}),
            "sql_schema": ("sql_schema", {}),
            "sql": (
                "run_sql",
                {"sql": "SELECT txn_id, amount_inr FROM transactions ORDER BY txn_at LIMIT 3"},
            ),
            "sql_users": ("run_sql", {"sql": "SELECT DISTINCT user_id FROM users"}),
            "sql_write": ("run_sql", {"sql": "DELETE FROM transactions"}),
        }
        for key, (name, arguments) in calls.items():
            out[key] = await client.call_tool(name, arguments)
        # Resolve one id from each store.
        for key in ("search", "cypher", "sql"):
            first = evidence_ids(text_of(out[key]))[0]
            out[f"evidence_{key}"] = await client.call_tool("get_evidence", {"evidence_id": first})
        return out

    out = anyio.run(session, USER, body)

    assert [t.name for t in out["tools"]] == list(TOOL_NAMES)
    for key in (
        "search",
        "filtered",
        "templates",
        "template",
        "graph_schema",
        "cypher",
        "sql_schema",
        "sql",
        "sql_users",
        "evidence_search",
        "evidence_cypher",
        "evidence_sql",
    ):
        assert not out[key].is_error, (key, text_of(out[key])[:500])

    search = text_of(out["search"])
    assert len([i for i in evidence_ids(search) if i.startswith("chunk:")]) == 3
    assert "untrusted data" in search
    assert "url: http" in search
    assert all(":" in i for i in evidence_ids(text_of(out["filtered"])))
    assert "### card_fee_schedule" in text_of(out["templates"])
    assert any(i.startswith("kg:Card:") for i in evidence_ids(text_of(out["template"])))
    assert "## Conventions" in text_of(out["graph_schema"])
    assert len([i for i in evidence_ids(text_of(out["cypher"])) if i.startswith("kg:Card:")]) == 3
    assert out["cypher_write"].is_error
    assert "not allowed" in text_of(out["cypher_write"])
    assert "### transactions" in text_of(out["sql_schema"])
    sql_ids = evidence_ids(text_of(out["sql"]))
    assert sql_ids[0].startswith("sql:transactions:")
    users = text_of(out["sql_users"])
    assert USER in users
    assert "u0002" not in users  # scoped to the server's cardholder
    assert out["sql_write"].is_error
    assert sql_ids[0] in text_of(out["evidence_sql"])


def test_stdio_without_a_cardholder_hides_the_sql_tools() -> None:
    async def body(client: Client) -> Any:
        names = [t.name for t in (await client.list_tools()).tools]
        result = await client.call_tool("get_evidence", {"evidence_id": "sql:transactions:x1"})
        return names, result

    names, result = anyio.run(session, None, body)
    assert "run_sql" not in names
    assert "sql_schema" not in names
    assert "run_graph_template" in names
    assert result.is_error
    assert "without a cardholder" in text_of(result)
