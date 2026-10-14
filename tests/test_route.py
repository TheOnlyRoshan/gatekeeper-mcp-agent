"""Unit tests for the deterministic routing logic.

These tests need no API key, no network, and no running MCP server. That
is the entire argument for putting the approval decision in a conditional
edge rather than asking the model to make it: the decision is a pure
function of the state and can be pinned down by assertion.
"""

from dataclasses import dataclass, field

from langgraph.graph import END

from agent.nodes import needs_approval, route, route_after_approval


@dataclass
class FakeMessage:
    """Stands in for an AIMessage carrying tool calls.

    Only the tool_calls attribute is read by route, so nothing else needs
    to exist. Building a real AIMessage would pull in the model client for
    no benefit.

    Attributes:
        tool_calls: The tool calls the model asked for, in LangChain's
            parsed dict form.
    """

    tool_calls: list[dict] = field(default_factory=list)


def call(name: str, **args) -> dict:
    """Build a tool call dict in the shape LangChain produces.

    Args:
        name: Tool name.
        **args: Arguments the model supplied.

    Returns:
        A tool call dict with name, args, and id.
    """
    return {"name": name, "args": args, "id": "toolu_test"}


def state_with(*calls: dict) -> dict:
    """Build a minimal state whose last message carries the given calls.

    Args:
        *calls: Tool call dicts, or none for a plain text reply.

    Returns:
        A state dict suitable for passing to route.
    """
    return {"messages": [FakeMessage(tool_calls=list(calls))]}


# --- route ---------------------------------------------------------------


def test_no_tool_calls_ends_the_graph():
    assert route(state_with()) == END


def test_read_only_call_goes_straight_to_tools():
    assert route(state_with(call("get_transaction_summary", vendor="AWS"))) == "tools"


def test_write_tool_is_always_gated():
    pending = call("create_expense_ticket", vendor="AWS", amount_usd=10.0)
    assert route(state_with(pending)) == "approval"


def test_amount_over_threshold_is_gated():
    pending = call("some_other_tool", amount_usd=25_000.01)
    assert route(state_with(pending)) == "approval"


def test_amount_exactly_at_threshold_is_not_gated():
    pending = call("some_other_tool", amount_usd=25_000.0)
    assert route(state_with(pending)) == "tools"


def test_one_gated_call_gates_the_whole_turn():
    safe = call("get_transaction_summary", vendor="AWS")
    gated = call("create_expense_ticket", vendor="AWS", amount_usd=5.0)
    assert route(state_with(safe, gated)) == "approval"


# --- needs_approval ------------------------------------------------------


def test_missing_amount_is_not_treated_as_zero():
    assert needs_approval(call("get_transaction_summary", vendor="AWS")) is False


def test_string_amount_is_still_compared_numerically():
    assert needs_approval(call("some_other_tool", amount_usd="48210.55")) is True


# --- route_after_approval ------------------------------------------------


def test_approved_runs_the_tools():
    assert route_after_approval({"approval_decision": "approved"}) == "tools"


def test_denied_returns_to_the_model():
    assert route_after_approval({"approval_decision": "denied"}) == "agent"
