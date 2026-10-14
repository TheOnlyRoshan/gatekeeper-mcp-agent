"""Entry point for the Gatekeeper agent.

Runs three scenarios that between them exercise every control in the system:

    1. A read only question as analyst. The model chains two tools and
       answers. No gate.
    2. A write request as admin. The model chains the same two tools, then
       asks to create a ticket. route() sees a write tool and sends flow to
       the approval node instead of the tools node.
    3. The same write request as analyst. The tool was never in the
       analyst's tool list, so the model cannot choose it. Had a non agent
       client called it directly, the server's on_call_tool would refuse.

Requires the MCP server to be running in another terminal:

    python -m mcp_server.server

Then, from the project root:

    export ANTHROPIC_API_KEY="sk-ant-..."
    python -m agent.main
"""

import asyncio

from langchain_core.messages import HumanMessage

from agent.graph import build_graph
from settings import RECURSION_LIMIT

RAISE_TICKET = (
    "Raise an expense ticket for our full AWS spend, "
    "justification 'Q2 cloud infrastructure'."
)

SCENARIOS: list[tuple[str, str, str]] = [
    ("1. Read only, no gate", "analyst", "Did our AWS spend need VP approval?"),
    ("2. Write as admin, approval gate fires", "admin", RAISE_TICKET),
    ("3. Write as analyst, server refuses", "analyst", RAISE_TICKET),
]


async def run(question: str, role: str) -> str:
    """Answer a question using the tools this role may access.

    Args:
        question: The user's natural language question.
        role: One of "viewer", "analyst", or "admin".

    Returns:
        The model's final text answer.
    """
    graph = build_graph()

    result = await graph.ainvoke(
        {
            "messages": [HumanMessage(content=question)],
            "role": role,
            "approval_decision": None,
        },
        # Counts node executions, not conversation turns. Guards against the
        # model looping on tool calls indefinitely.
        config={"recursion_limit": RECURSION_LIMIT},
    )

    # The graph returns the whole conversation. The answer is the last
    # message; everything before it is the question, the tool calls, and the
    # tool results.
    return result["messages"][-1].content


async def main() -> None:
    """Run every demo scenario in order."""
    for title, role, question in SCENARIOS:
        print("\n" + "=" * 70)
        print(f"{title}  |  role={role}")
        print(f"Q: {question}")
        print("=" * 70)

        try:
            print(await run(question, role))
        except Exception as exc:
            print(f"FAILED: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    asyncio.run(main())
