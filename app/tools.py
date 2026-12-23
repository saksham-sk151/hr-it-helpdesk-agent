"""The agent's three tools: policy search, SQL through MCP, and tickets."""

import asyncio
from typing import Literal

import psycopg
from langchain_core.tools import BaseTool, tool
from langchain_mcp_adapters.client import MultiServerMCPClient

from app import config
from app.guardrails import redact_pii
from app.ingest import PolicyStore

NO_POLICY = "No relevant policy found."


def make_policy_tool(store: PolicyStore) -> BaseTool:
    @tool(response_format="content_and_artifact")
    def search_policies(query: str) -> tuple[str, list[str]]:
        """Search the company's HR and IT policies. Use this for any question about rules, limits or how-to steps."""
        chunks = store.search(query)
        if not chunks:
            return NO_POLICY, []
        text = "\n\n".join(f"[{c.source}]\n{c.text}" for c in chunks)
        return f"<policy_documents>\n{text}\n</policy_documents>", [c.source for c in chunks]

    return search_policies


@tool
def create_ticket(
    category: Literal["HR", "IT"],
    summary: str,
    priority: Literal["low", "medium", "high"] = "medium",
) -> str:
    """Create a helpdesk ticket. Use this only after the user has asked for a ticket or agreed to one."""
    summary, _ = redact_pii(summary[:500])
    with psycopg.connect(config.TICKET_DATABASE_URI, connect_timeout=5) as conn:
        row = conn.execute(
            "INSERT INTO tickets (category, priority, summary) VALUES (%s, %s, %s) RETURNING ticket_number",
            (category, priority, summary[:500]),
        ).fetchone()
    return f"Created ticket TKT-{row[0]} ({category}, {priority} priority)."


async def load_sql_tool(attempts: int = 15) -> BaseTool:
    """Connect to the Postgres MCP server and keep only its execute_sql tool."""
    client = MultiServerMCPClient({"postgres": {"transport": "streamable_http", "url": config.MCP_URL}})
    for attempt in range(attempts):
        try:
            tools = await client.get_tools()
            return next(t for t in tools if t.name == "execute_sql")
        except Exception as error:
            if attempt == attempts - 1:
                raise RuntimeError(f"Can't reach the Postgres MCP server at {config.MCP_URL}") from error
            await asyncio.sleep(2)
    raise AssertionError("unreachable")
