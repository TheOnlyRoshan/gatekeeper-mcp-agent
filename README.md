# Gatekeeper

An MCP tool server with a middleware stack, and a LangGraph agent that uses
it. The model chooses tools freely, but every write above a threshold routes
to a human before it executes.

Two processes. The server owns the data and the access policy. The agent owns
the conversation and the control flow. Neither imports the other's internals.

```
              agent process                        server process
 ┌──────────────────────────────┐    ┌─────────────────────────────────────┐
 │  LangGraph                   │    │  AuthMiddleware                     │
 │    agent ─ route ─→ tools    │    │    RateLimitMiddleware              │
 │                  ─→ approval │    │      LoggingMiddleware              │
 │                  ─→ END      │    │        AuditMiddleware              │
 │  MCP client                  │    │          search_internal_docs       │
 │                              │    │          get_transaction_summary    │
 │                              │    │          create_expense_ticket      │
 └──────────────────────────────┘    └─────────────────────────────────────┘
               │                                        ▲
               └──── JSON-RPC over HTTP, bearer token ──┘
```

## Running it

```bash
pip install -r requirements.txt
```

Two terminals, both from the project root.

```bash
# terminal 1
python -m mcp_server.server

# terminal 2
export ANTHROPIC_API_KEY="sk-ant-..."
python -m agent.main
```

Tests need neither a server nor an API key:

```bash
pytest tests/ -v
```

To check the server alone, without a model in the loop:

```bash
python verify_server.py
```

## What the demo shows

`agent/main.py` runs three scenarios.

**1. Read only, as analyst.** The model calls `search_internal_docs` for the
approval policy and `get_transaction_summary` for the amount, then answers.
Two iterations of the loop, no gate.

**2. Write, as admin.** The model chains the same two tools, then asks to call
`create_expense_ticket`. `route()` sees a write tool and sends flow to the
approval node instead of the tools node. The terminal pauses for a human.
Decline it and the model reads the refusal and explains it.

**3. Same write, as analyst.** The tool is not in the analyst's list, so the
model never sees it and cannot choose it. Had a non-agent client called it
directly, the server's `on_call_tool` would have refused.

## Layout

```
config.yaml            single source of truth, read by both processes
settings.py            loads config.yaml, exposes typed constants

mcp_server/
  tools.py             three plain functions, no MCP imports
  middleware.py        four layers: auth, rate limit, logging, audit
  server.py            registers tools and middleware, serves over HTTP
  data/                docs.json and ledger.json

agent/
  client.py            MCP client, converts MCP tools to LangChain tools
  state.py             AgentState TypedDict
  nodes.py             agent_node, tools_node, approval_node, route
  graph.py             wires the nodes into a compiled graph
  main.py              CLI entry point

tests/
  test_route.py        pure function tests, no network, no API key
  test_middleware.py   middleware tested with a spy for call_next
verify_server.py       server smoke test without a model
```

## Design decisions

### Two enforcement points for role based access

`on_list_tools` filters the discovery response, so tools a role cannot use
never enter the model's prompt. `on_call_tool` refuses the call itself.

Only the second is security. A client can send `tools/call` for a name that
was never listed. Filtering the list is the equivalent of greying out a
button: good for keeping the prompt clean and the token count down, worthless
against anyone who bypasses the UI.

### Middleware order

Registered auth, rate limit, logging, audit. First registered is outermost.

Auth first so a rejected request costs nothing and cannot spend a real
caller's rate limit budget. Rate limit second, another cheap rejection.
Logging third so its timings measure the tool rather than the permission
checks. Audit innermost so it records what actually executed.

The tradeoff, which is visible in the server log: a request rejected by auth
produces no log line and no audit record, because layers two through four
never run. If attempted access by unauthenticated callers had to be recorded,
audit would move above auth, and would then also be recording unauthenticated
traffic.

### Audit is deliberately not uniform

Logging applies to every tool. Audit applies to two of three. That asymmetry
is why this is middleware rather than a shared helper function: middleware is
where per tool policy lives, and the tools cannot opt out of it.

Audit records who, which tool, which arguments, when, and the outcome. It does
not record the result. Writing spend figures into the audit trail would copy
sensitive data into a second store with different access controls.

It records failures as well as successes, because a caller repeatedly
attempting a tool they are not permitted to use is exactly the signal an audit
trail exists to catch.

### Middleware rather than per tool decorators

A decorator is opt in, so forgetting it on a tool added later fails silently.
Middleware is unconditional. And a decorator only wraps a tool call, so it
cannot touch `tools/list`, which is not a tool call at all.

For a rule that genuinely belongs to one tool, a decorator is the better
choice. Middleware around a single tool is indirection with no payoff.

### HTTP rather than stdio

The auth layer reads a bearer token from a request header, and stdio has no
headers. Passing the token as a tool argument instead would put it in the
tool's JSON schema, which means the model would see it and have to supply it.
Authentication would become part of the model's decision space.

One trap worth recording: `get_http_headers()` strips the `Authorization`
header by default, because it is built for safely forwarding headers to
upstream APIs. `include_all=True` is required.

### Model driven versus code driven routing

The model chooses which tool to call, by reading the descriptions it received
over MCP. `route()` chooses whether that call may execute unsupervised, by
reading the state in ordinary Python.

Anything with a correctness or safety requirement is in the second category.
`route()` is a pure function testable with a plain dictionary: no API key, no
network, no mocking. `tests/test_route.py` runs in milliseconds.

Role based access and the approval gate are separate controls and they stack.
An admin passes RBAC for `create_expense_ticket` and still hits the approval
node. Permission to act is not permission to act unsupervised.

## Two findings from building it

**The tool description is the routing logic.** The agent initially called the
docs tool, found the approval policy, then asked the user for the amount
instead of calling the finance tool. Nothing was wrong with the graph or the
loop. The finance tool's docstring said "do not use this for questions about
policy or approval rules", and the question was about approval, so the
description was actively steering the model away. Two sentences changed in a
docstring fixed it, with no code change anywhere.

**Model routing is non deterministic.** The same question, same prompt, same
tools, behaved differently across two runs: one chained both tools and gave
the number, the other stopped and asked a clarifying question. That is the
argument for putting the approval gate in a conditional edge rather than
instructing the model to ask for sign off when it thinks it should.

## Known limitations

- Tokens are a dictionary lookup. Real authentication would be a signed JWT,
  or an OAuth token introspected against an identity provider.
- Rate limit state is in process memory, so it does not survive a restart and
  does not work across replicas. Redis would.
- Rate limiting keys on role, so users sharing a token share a budget. A per
  user identity in the token would fix it.
- `role_from_header()` is called by three middleware per request, so the
  header is parsed three times. Resolving the role once in the outermost
  layer and attaching it to the context would be better.
- Audit writes to stdout. A real system would use an append only store with
  its own retention policy and access controls.
- Document search is keyword matching over a JSON file. Retrieval quality is
  not what this project is demonstrating, and an embedding model would add
  install weight and startup latency for no benefit here.
- The approval node blocks on `input()`. A real deployment would use
  LangGraph's interrupt and checkpointing so the graph could be suspended and
  resumed across processes.
