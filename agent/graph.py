"""Graph construction for the Gatekeeper agent.

Three nodes and two conditional edges. The shape is the standard ReAct loop
with one addition: a route from the agent to an approval node, taken when
the model has asked for something a human should see first.

    agent -> route -> tools    -> back to agent
                   -> approval -> tools (approved) or agent (denied)
                   -> END

The backward edge from tools to agent is the cycle. It is the thing a
LangChain chain cannot express, and the reason this is a graph rather than a
pipeline.

create_react_agent from langgraph.prebuilt builds the same loop in one line,
but it has only a model node and a tools node. It cannot hold the approval
branch, which is why the graph is built by hand here.
"""

from langgraph.graph import END, StateGraph

from agent.nodes import (
    agent_node,
    approval_node,
    route,
    route_after_approval,
    tools_node,
)
from agent.state import AgentState


def build_graph():
    """Wire the nodes into a compiled LangGraph application.

    Returns:
        The compiled graph, ready to invoke with an initial state.
    """
    builder = StateGraph(AgentState)

    builder.add_node("agent", agent_node)
    builder.add_node("tools", tools_node)
    builder.add_node("approval", approval_node)

    builder.set_entry_point("agent")

    # The model has replied. Decide in Python whether its tool choice may
    # execute directly, needs a human, or whether it is finished.
    builder.add_conditional_edges(
        "agent",
        route,
        {"tools": "tools", "approval": "approval", END: END},
    )

    # The human has answered. Approved calls execute; denied ones go back to
    # the model, which reads the refusal and explains it.
    builder.add_conditional_edges(
        "approval",
        route_after_approval,
        {"tools": "tools", "agent": "agent"},
    )

    # Unconditional: after running tools, always return to the model.
    builder.add_edge("tools", "agent")

    return builder.compile()
