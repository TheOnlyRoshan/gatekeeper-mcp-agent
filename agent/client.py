"""MCP client setup for the Gatekeeper agent.

Connects to the Gatekeeper MCP server over HTTP and converts the tools it
exposes into LangChain tool objects.

The conversion is the whole point of MCP for this project: tools/list comes
back with a name, a description, and a JSON schema per tool, which is
exactly what a locally defined @tool would have produced. From the model's
point of view there is no difference. It never learns the tools arrived from
another process.
"""

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from settings import SERVER_URL, TOKEN_FOR_ROLE


async def load_tools(role: str) -> list[BaseTool]:
    """Fetch the tools this role is permitted to see from the MCP server.

    Sends tools/list with the role's bearer token. The server's auth
    middleware filters the response, so a viewer receives fewer tools than
    an admin and the difference never reaches the model's prompt.

    Args:
        role: One of "viewer", "analyst", or "admin".

    Returns:
        The permitted tools, as LangChain tool objects ready to bind.

    Raises:
        KeyError: If the role is not recognised. Failing loudly is
            deliberate, since a typo must not silently grant or deny access.
    """
    client = MultiServerMCPClient({
        "gatekeeper": {
            "url": SERVER_URL,
            "transport": "streamable_http",
            "headers": {"Authorization": f"Bearer {TOKEN_FOR_ROLE[role]}"},
        }
    })
    return await client.get_tools()
