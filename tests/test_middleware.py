"""Unit tests for the middleware stack.

Middleware is testable without a running server because call_next is just
a callable the test supplies. Passing in a spy tells you whether the
middleware let the request through or short circuited it.

asyncio.run is used directly rather than pytest-asyncio, to avoid an extra
dependency.
"""

import asyncio
from dataclasses import dataclass
from typing import Any

import pytest

from fastmcp.exceptions import ToolError

from mcp_server import middleware as mw


@dataclass
class FakeMessage:
    """Stands in for a tools/call message.

    Attributes:
        name: The tool being called.
        arguments: The arguments the model produced.
    """

    name: str
    arguments: dict


@dataclass
class FakeContext:
    """Stands in for a MiddlewareContext.

    Attributes:
        message: The request payload.
    """

    message: FakeMessage


class Spy:
    """A stand in for call_next that records whether it was invoked.

    Attributes:
        called: How many times the middleware called through.
        raises: If set, the exception to raise instead of returning.
    """

    def __init__(self, raises: BaseException | None = None) -> None:
        self.called = 0
        self.raises = raises

    async def __call__(self, context: Any) -> str:
        self.called += 1
        if self.raises is not None:
            raise self.raises
        return "downstream result"


def context_for(tool: str, **args) -> FakeContext:
    """Build a fake tools/call context.

    Args:
        tool: Tool name.
        **args: Tool arguments.

    Returns:
        A context object exposing message.name and message.arguments.
    """
    return FakeContext(message=FakeMessage(name=tool, arguments=args))


@pytest.fixture
def as_analyst(monkeypatch):
    """Make role_from_header return "analyst" without an HTTP request.

    The real function reads a bearer token from the live request, which
    does not exist in a unit test. Patching it isolates the middleware
    logic from the transport.
    """
    monkeypatch.setattr(mw, "role_from_header", lambda: "analyst")


# --- AuthMiddleware ------------------------------------------------------


def test_auth_allows_a_permitted_tool(as_analyst):
    spy = Spy()
    auth = mw.AuthMiddleware()

    result = asyncio.run(
        auth.on_call_tool(context_for("get_transaction_summary", vendor="AWS"), spy)
    )

    assert result == "downstream result"
    assert spy.called == 1


def test_auth_blocks_a_forbidden_tool(as_analyst):
    spy = Spy()
    auth = mw.AuthMiddleware()

    with pytest.raises(ToolError):
        asyncio.run(
            auth.on_call_tool(context_for("create_expense_ticket"), spy)
        )

    # The point of short circuiting: the tool was never reached.
    assert spy.called == 0


# --- RateLimitMiddleware -------------------------------------------------


def test_rate_limit_allows_calls_under_the_cap(as_analyst):
    spy = Spy()
    limiter = mw.RateLimitMiddleware(max_per_minute=2)
    ctx = context_for("get_transaction_summary", vendor="AWS")

    asyncio.run(limiter.on_call_tool(ctx, spy))
    asyncio.run(limiter.on_call_tool(ctx, spy))

    assert spy.called == 2


def test_rate_limit_rejects_the_call_over_the_cap(as_analyst):
    spy = Spy()
    limiter = mw.RateLimitMiddleware(max_per_minute=2)
    ctx = context_for("get_transaction_summary", vendor="AWS")

    asyncio.run(limiter.on_call_tool(ctx, spy))
    asyncio.run(limiter.on_call_tool(ctx, spy))

    with pytest.raises(ToolError):
        asyncio.run(limiter.on_call_tool(ctx, spy))

    assert spy.called == 2


def test_rejected_calls_do_not_consume_budget(as_analyst):
    """A rejected call must not extend the lockout window."""
    spy = Spy()
    limiter = mw.RateLimitMiddleware(max_per_minute=1)
    ctx = context_for("get_transaction_summary", vendor="AWS")

    asyncio.run(limiter.on_call_tool(ctx, spy))

    for _ in range(3):
        with pytest.raises(ToolError):
            asyncio.run(limiter.on_call_tool(ctx, spy))

    assert len(limiter.calls["analyst"]) == 1


# --- AuditMiddleware -----------------------------------------------------


def test_audit_skips_non_financial_tools(as_analyst, capsys):
    spy = Spy()
    audit = mw.AuditMiddleware()

    asyncio.run(audit.on_call_tool(context_for("search_internal_docs", query="x"), spy))

    assert "AUDIT" not in capsys.readouterr().out
    assert spy.called == 1


def test_audit_records_a_financial_success(as_analyst, capsys):
    spy = Spy()
    audit = mw.AuditMiddleware()

    asyncio.run(
        audit.on_call_tool(context_for("get_transaction_summary", vendor="AWS"), spy)
    )

    out = capsys.readouterr().out
    assert "AUDIT" in out
    assert '"outcome": "success"' in out


def test_audit_records_a_financial_failure(as_analyst, capsys):
    """Attempted access is the signal an audit trail exists to catch."""
    spy = Spy(raises=ToolError("nope"))
    audit = mw.AuditMiddleware()

    with pytest.raises(ToolError):
        asyncio.run(
            audit.on_call_tool(context_for("get_transaction_summary", vendor="AWS"), spy)
        )

    assert '"outcome": "failed"' in capsys.readouterr().out
