"""Verify the MCP server and its middleware without involving a model.

Connects as each role, lists tools, then makes one permitted call and one
forbidden call. Useful for isolating a server problem from an agent problem:
if this passes, anything still broken is on the agent side.

Requires the server to be running:

    python -m mcp_server.server
    python verify_server.py
"""

import asyncio

from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport

from settings import SERVER_URL, TOKEN_FOR_ROLE


def client_for(role: str) -> Client:
    """Build a client that sends this role's token as a bearer header.

    Args:
        role: One of "viewer", "analyst", or "admin".

    Returns:
        A configured Client instance.
    """
    return Client(
        StreamableHttpTransport(
            SERVER_URL,
            headers={"Authorization": f"Bearer {TOKEN_FOR_ROLE[role]}"},
        )
    )


async def main() -> None:
    """List tools per role, then exercise one allowed and one denied call."""
    print("--- tools/list, filtered by on_list_tools ---")
    for role in ("viewer", "analyst", "admin"):
        async with client_for(role) as client:
            names = sorted(tool.name for tool in await client.list_tools())
            print(f"  {role:8} {names}")

    print("\n--- tools/call, enforced by on_call_tool ---")
    async with client_for("analyst") as client:
        result = await client.call_tool("get_transaction_summary", {"vendor": "AWS"})
        print("  allowed:", result.content[0].text)

        try:
            await client.call_tool(
                "create_expense_ticket",
                {
                    "vendor": "AWS",
                    "amount_usd": 48210.55,
                    "justification": "Q2 cloud",
                },
            )
        except Exception as exc:
            print("  denied: ", exc)


if __name__ == "__main__":
    asyncio.run(main())
