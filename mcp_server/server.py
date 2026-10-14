"""Entry point for the Gatekeeper MCP server.

Registers the tool functions and the middleware stack, then serves over
HTTP.

Registration order is chain order: the first middleware registered ends up
outermost. Auth rejects unknown callers before anything else runs, rate
limiting rejects cheaply before work is done, logging measures the tool
rather than the checks above it, and audit sits closest to the tool so it
records what actually executed.

HTTP rather than stdio because the auth layer reads a bearer token from a
request header, and stdio has no headers. Passing the token as a tool
argument instead would put it in the tool's JSON schema, which would make
authentication part of the model's decision space.

Run from the project root:

    python -m mcp_server.server
"""

import logging

from fastmcp import FastMCP

from mcp_server import tools
from mcp_server.middleware import (
    AuditMiddleware,
    AuthMiddleware,
    LoggingMiddleware,
    RateLimitMiddleware,
)
from settings import SERVER_HOST, SERVER_PORT

# Configured here rather than in middleware.py. Deciding where log output
# goes is the application's job; a library module that configures logging on
# import fights with whatever the application wanted.
logging.basicConfig(level=logging.INFO, format="%(levelname)-5s %(message)s")

mcp = FastMCP("gatekeeper")

# Registration builds a dict of name -> Tool on the server instance. There is
# no scanning: a tool omitted here simply does not exist, with no error
# anywhere. Registering explicitly rather than decorating in tools.py keeps
# that module free of MCP imports and unit testable on its own.
mcp.tool(tools.search_internal_docs)
mcp.tool(tools.get_transaction_summary)
mcp.tool(tools.create_expense_ticket)

mcp.add_middleware(AuthMiddleware())
mcp.add_middleware(RateLimitMiddleware())
mcp.add_middleware(LoggingMiddleware())
mcp.add_middleware(AuditMiddleware())


if __name__ == "__main__":
    mcp.run(transport="http", host=SERVER_HOST, port=SERVER_PORT)
