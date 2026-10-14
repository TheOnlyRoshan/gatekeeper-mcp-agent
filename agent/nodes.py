"""Nodes and routing functions for the Gatekeeper agent graph.

Every node is a plain function taking the state and returning a partial
update. LangGraph stores references to these functions and calls them; it
does not require classes, so wrapping them in one would be ceremony with no
payoff.

Two kinds of decision live in this file, and keeping them apart is the point
of the whole design:

    Model driven: which tool to call and with what arguments, decided inside
        agent_node by the model reading the descriptions it received over
        MCP. Flexible, and non deterministic.
    Code driven: whether that choice may execute unsupervised, decided by
        route(), which is ordinary Python with no model call. Deterministic,
        and unit testable with a plain dictionary.

Anything with a correctness or safety requirement belongs in the second
category.
"""

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END

from agent.client import load_tools
from agent.state import AgentState
from settings import APPROVAL_THRESHOLD_USD, MODEL_NAME, WRITE_TOOLS

SYSTEM_PROMPT = (
    "You are an internal finance and documentation assistant. "
    "Use the available tools rather than answering from memory. "
    "Answer the question fully before responding: if you need a second "
    "tool to complete the answer, call it rather than asking the user. "
    "Only ask a clarifying question if no available tool could resolve "
    "the ambiguity. "
    "If no tool fits the question, say so plainly instead of guessing."
)

# Tools are fetched once per role and reused. Without this, every turn of
# the loop would send a fresh tools/list request to the server.
_TOOL_CACHE: dict[str, list[BaseTool]] = {}


async def _tools_for(role: str) -> list[BaseTool]:
    """Return the MCP tools for a role, fetching them only once.

    Args:
        role: One of "viewer", "analyst", or "admin".

    Returns:
        The permitted tools as LangChain tool objects.
    """
    if role not in _TOOL_CACHE:
        _TOOL_CACHE[role] = await load_tools(role)
    return _TOOL_CACHE[role]


def needs_approval(call: dict) -> bool:
    """Check whether a single tool call requires human sign off.

    The core policy decision of the project, and deliberately free of any
    model call. The model chose the tool and produced the arguments; this
    decides whether that choice may take effect without a human seeing it.

    Two independent triggers: a write tool is always gated, and any call
    carrying an amount over the threshold is gated even if the tool is not
    a write.

    Note this is a separate control from the server's role based access.
    An admin passes RBAC for create_expense_ticket and still lands here.
    Permission to act is not permission to act unsupervised.

    Args:
        call: A tool call dict with "name" and "args" keys, in the form
            LangChain produces after parsing the model's reply.

    Returns:
        True if the call must be routed to the approval node.
    """
    if call["name"] in WRITE_TOOLS:
        return True

    amount = call.get("args", {}).get("amount_usd")
    return amount is not None and float(amount) > APPROVAL_THRESHOLD_USD


async def agent_node(state: AgentState) -> dict:
    """Call the model with the tools this role is permitted to use.

    The tool list comes from the MCP server already filtered by the server's
    auth middleware, so a viewer's model never sees the finance tools at
    all and cannot choose one.

    Args:
        state: Current state. Reads messages and role.

    Returns:
        A partial update appending the model's reply to messages.
    """
    tools = await _tools_for(state["role"])
    llm = ChatAnthropic(model=MODEL_NAME).bind_tools(tools)

    # The system prompt is prepended fresh each turn rather than stored in
    # state, which keeps messages as pure conversation.
    reply = await llm.ainvoke(
        [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    )
    return {"messages": [reply]}


async def tools_node(state: AgentState) -> dict:
    """Execute the tool calls on the last message against the MCP server.

    Args:
        state: Current state. Reads role and the tool_calls on the last
            message.

    Returns:
        A partial update appending one ToolMessage per executed call, and
        clearing approval_decision so a later turn starts clean.
    """
    tools = await _tools_for(state["role"])
    registry = {tool.name: tool for tool in tools}

    last = state["messages"][-1]
    results = []

    for call in last.tool_calls:
        tool = registry.get(call["name"])

        if tool is None:
            output = f"Tool '{call['name']}' is not available to this role."
        else:
            try:
                output = await tool.ainvoke(call["args"])
            except Exception as exc:
                # Returned as text rather than raised. The model can read a
                # failure and correct itself; a raised exception would end
                # the run. This is how a server side refusal reaches the
                # user as an explanation rather than a stack trace.
                output = f"Tool call failed: {exc}"

        # tool_call_id must echo the id from the call. It is the correlation
        # id telling the model which result answers which request.
        results.append(ToolMessage(content=str(output), tool_call_id=call["id"]))

    return {"messages": results, "approval_decision": None}


def approval_node(state: AgentState) -> dict:
    """Pause the graph and ask a human to approve the pending tool calls.

    Approval is all or nothing for a given assistant turn: if any call in
    the turn needs sign off, the whole turn is presented together. On denial
    a ToolMessage is appended for every pending call, because the API
    requires a result for each tool call before the conversation can
    continue.

    Args:
        state: Current state. Reads the tool_calls on the last message.

    Returns:
        A partial update setting approval_decision, plus refusal messages
        when the human declines.
    """
    last = state["messages"][-1]

    print("\n" + "!" * 66)
    print("APPROVAL REQUIRED")
    for call in last.tool_calls:
        print(f"  tool: {call['name']}")
        print(f"  args: {call['args']}")
    print("!" * 66)

    approved = input("Approve? [y/N]: ").strip().lower() == "y"

    if approved:
        return {"approval_decision": "approved"}

    refusals = [
        ToolMessage(
            content="Refused: a human reviewer declined this action.",
            tool_call_id=call["id"],
        )
        for call in last.tool_calls
    ]
    return {"approval_decision": "denied", "messages": refusals}


def route(state: AgentState) -> str:
    """Decide where flow goes after the agent node.

    Ordinary Python: no model call, no randomness, and testable with a plain
    dictionary and no API key. See tests/test_route.py.

    Args:
        state: Current state. Reads the tool calls on the last message.

    Returns:
        "approval" if any pending call needs human sign off, "tools" if the
        calls may run directly, or END if the model asked for no tools.
    """
    last = state["messages"][-1]

    if not last.tool_calls:
        return END

    if any(needs_approval(call) for call in last.tool_calls):
        return "approval"

    return "tools"


def route_after_approval(state: AgentState) -> str:
    """Decide where flow goes after the human has answered.

    Args:
        state: Current state. Reads approval_decision.

    Returns:
        "tools" if approved, so the calls execute. "agent" if denied, so the
        model reads the refusal and explains it to the user in words.
    """
    return "tools" if state["approval_decision"] == "approved" else "agent"
