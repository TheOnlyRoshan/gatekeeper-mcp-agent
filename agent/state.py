"""State definition for the Gatekeeper agent graph.

The state is a single dictionary passed into every node. Each node returns
only the keys it changed and LangGraph merges that partial update into the
existing state, so a node return is a PATCH rather than a PUT.
"""

from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State threaded through every node in the agent graph.

    Attributes:
        messages: The full conversation so far. Annotated with add_messages,
            a reducer that appends rather than overwrites. Without it a node
            returning one message would replace the entire history and the
            model would lose all context between turns.
        role: The caller's role, which determines the tools loaded from the
            MCP server. One of "viewer", "analyst", or "admin".
        approval_decision: Set by the approval node to "approved" or
            "denied", and read by the edge leaving that node. None until an
            approval has been requested. No reducer, so it overwrites.
    """

    messages: Annotated[list, add_messages]
    role: str
    approval_decision: str | None
