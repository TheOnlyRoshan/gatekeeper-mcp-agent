"""Middleware for the Gatekeeper MCP server.

Four layers wrap every request the server handles: authentication and
authorization, rate limiting, request logging, and an audit trail for
financial tools.

Each layer receives the request and a call_next callable holding the rest
of the chain. Code before `await call_next(context)` runs on the way in,
code after runs on the way out, and not calling it rejects the request
without the tool ever executing.

The chain is built by nesting the middleware around the real handler in
reverse registration order, so the first registered ends up outermost.
Registration happens in server.py.
"""

import json
import logging
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone

from fastmcp.exceptions import ToolError
from fastmcp.server.dependencies import get_http_headers
from fastmcp.server.middleware import Middleware, MiddlewareContext

from settings import AUDITED_TOOLS, RATE_LIMIT_PER_MINUTE, ROLES, TOKENS

log = logging.getLogger("gatekeeper")


def role_from_header() -> str:
    """Read the bearer token from the current request and map it to a role.

    Returns:
        The caller's role name, one of the keys of ROLES.

    Raises:
        ToolError: If the Authorization header is absent, or the token is
            not recognised.
    """
    # include_all=True is required: get_http_headers strips the
    # authorization header by default, because it is built for safely
    # forwarding headers to upstream APIs.
    headers = get_http_headers(include_all=True)

    raw = headers.get("authorization")
    if not raw:
        raise ToolError("Missing Authorization header.")

    token = raw.removeprefix("Bearer ").strip()

    role = TOKENS.get(token)
    if role is None:
        # The token is deliberately not echoed back.
        raise ToolError("Invalid token.")
    return role


class AuthMiddleware(Middleware):
    """Authenticate the caller and enforce role based tool access.

    Registered outermost, so a rejected request consumes no further work
    and cannot spend a real caller's rate limit budget. The tradeoff is
    that rejected requests never reach the logging or audit layers.

    Two hooks, doing opposite things around call_next:

        on_call_tool checks first, then proceeds. This is the security
            boundary. A client can send tools/call for any name it likes,
            whether or not that name was ever listed.
        on_list_tools proceeds first, then edits the result. This is an
            optimisation: it keeps schemas the caller cannot use out of the
            model's prompt.
    """

    async def on_call_tool(self, context: MiddlewareContext, call_next):
        """Reject the call if the caller's role does not permit this tool.

        Args:
            context: The incoming tools/call request. The tool name is at
                context.message.name.
            call_next: Runs the next middleware, or the tool itself.

        Returns:
            The downstream result, unmodified, when the call is permitted.

        Raises:
            ToolError: If the caller is unauthenticated, or their role does
                not include the requested tool.
        """
        role = role_from_header()
        tool_name = context.message.name

        if tool_name not in ROLES[role]:
            raise ToolError(f"Role '{role}' may not call '{tool_name}'.")

        return await call_next(context)

    async def on_list_tools(self, context: MiddlewareContext, call_next):
        """Remove tools the caller's role may not use from the tool list.

        Not the security boundary. Hiding a tool does not stop anyone
        calling it; on_call_tool is what enforces access. This is the
        equivalent of greying out a button.

        Args:
            context: The incoming tools/list request.
            call_next: Runs the next middleware, or the real handler.

        Returns:
            The downstream tool list, filtered to the caller's permitted set.
        """
        role = role_from_header()

        result = await call_next(context)
        permitted = ROLES[role]

        return [tool for tool in result if tool.name in permitted]


class RateLimitMiddleware(Middleware):
    """Cap how many tool calls one caller may make per rolling minute.

    A model in a tool calling loop can call a tool as fast as the network
    allows, so an unlucky prompt can turn an agent into a denial of service
    against its own backend. The agent's recursion limit is the client side
    guard; this is the server side one, inside the trust boundary.

    Registered after authentication so unauthenticated requests cannot
    consume a real caller's budget, and before logging and audit so a
    rejected call costs almost nothing.
    """

    def __init__(self, max_per_minute: int = RATE_LIMIT_PER_MINUTE) -> None:
        """Initialise the limiter.

        State is per instance rather than module level so that a test can
        build a limiter with a small cap without affecting anything else.

        Args:
            max_per_minute: Calls allowed per caller in any rolling sixty
                second window.
        """
        self.max_per_minute = max_per_minute
        self.calls: dict[str, list[float]] = defaultdict(list)

    async def on_call_tool(self, context: MiddlewareContext, call_next):
        """Reject the call if the caller is over their quota.

        Args:
            context: The incoming tools/call request.
            call_next: Runs the next middleware, or the tool itself.

        Returns:
            The downstream result, unmodified, when within quota.

        Raises:
            ToolError: If the caller has exceeded max_per_minute.
        """
        caller = role_from_header()
        now = time.time()

        # Prune, check, record, commit. Rejecting before recording matters:
        # if rejected attempts were counted, tripping the limit would extend
        # the lockout past the sixty second window.
        recent = [t for t in self.calls[caller] if now - t < 60]

        if len(recent) >= self.max_per_minute:
            raise ToolError(
                f"Rate limit exceeded for role '{caller}'. "
                f"Maximum {self.max_per_minute} calls per minute."
            )

        recent.append(now)
        self.calls[caller] = recent

        return await call_next(context)


class LoggingMiddleware(Middleware):
    """Log every tool call with a correlation id and its duration.

    Registered after auth and rate limiting so that recorded durations
    measure the tool rather than the permission checks above it. The
    tradeoff is that requests rejected upstream produce no log line at all.
    Moving this layer first would capture failed auth attempts at the cost
    of noisier timings.

    Arguments are deliberately not logged. They come from the model and can
    contain anything a user pasted in; the audit trail is the controlled
    destination for that, not the application log.
    """

    async def on_call_tool(self, context: MiddlewareContext, call_next):
        """Record the call before and after, with a shared correlation id.

        Args:
            context: The incoming tools/call request.
            call_next: Runs the next middleware, or the tool itself.

        Returns:
            The downstream result, unmodified.

        Raises:
            Exception: Re-raises anything raised downstream, after logging
                the failure and its duration.
        """
        request_id = str(uuid.uuid4())[:8]
        tool_name = context.message.name

        # perf_counter, not time(): a monotonic counter cannot jump backwards
        # if the system clock is adjusted mid request.
        started = time.perf_counter()
        log.info("[%s] -> %s", request_id, tool_name)

        try:
            result = await call_next(context)
        except Exception as exc:
            # Without this branch a failing tool would produce an opening
            # line and no closing one, so timing data would silently cover
            # successes only.
            log.error(
                "[%s] <- %s FAILED after %.4fs: %s",
                request_id,
                tool_name,
                time.perf_counter() - started,
                exc,
                exc_info=True,
            )
            raise

        log.info(
            "[%s] <- %s OK after %.4fs",
            request_id,
            tool_name,
            time.perf_counter() - started,
        )
        return result


class AuditMiddleware(Middleware):
    """Record an audit entry whenever a financial tool is accessed.

    Registered innermost so the record reflects what actually executed.

    Unlike the other three layers this one is deliberately not uniform:
    only tools in AUDITED_TOOLS produce a record. That asymmetry is the
    argument for middleware over a shared helper function. Middleware is
    where per tool policy lives, and the tools cannot opt out of it.

    The result is not recorded, only the access. Writing spend figures into
    the audit trail would copy sensitive data into a second store with
    different access controls.
    """

    async def on_call_tool(self, context: MiddlewareContext, call_next):
        """Audit financial tool calls, passing all others straight through.

        Both successful and failed calls are recorded, with an outcome
        field, because a caller repeatedly attempting a tool they are not
        permitted to use is exactly the signal an audit trail exists to
        catch.

        Args:
            context: The incoming tools/call request.
            call_next: Runs the next middleware, or the tool itself.

        Returns:
            The downstream result, unmodified.

        Raises:
            Exception: Re-raises anything raised downstream, after writing
                an audit record with outcome "failed".
        """
        tool_name = context.message.name

        if tool_name not in AUDITED_TOOLS:
            return await call_next(context)

        record = {
            "who": role_from_header(),
            "tool": tool_name,
            "args": context.message.arguments,
            "when": datetime.now(timezone.utc).isoformat(),
        }

        try:
            result = await call_next(context)
        except Exception:
            record["outcome"] = "failed"
            print("AUDIT", json.dumps(record))
            raise

        record["outcome"] = "success"
        print("AUDIT", json.dumps(record))
        return result
