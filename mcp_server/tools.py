"""Tool implementations for the Gatekeeper MCP server.

These are plain Python functions. They have no knowledge of MCP, LangChain,
LangGraph, or any model, and no import from this module reaches outside
mcp_server. The server module is responsible for exposing them over the
protocol.

Every return value is a short string rather than structured data. Tool
results are serialised straight into the next model prompt, so the shape of
what a tool returns is a prompt engineering decision as much as a data one.
"""

import json
import random
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"

DOCS: list[dict] = json.loads((DATA_DIR / "docs.json").read_text())
LEDGER: dict[str, list[dict]] = json.loads((DATA_DIR / "ledger.json").read_text())

# Built once at import so vendor lookup can be case insensitive while still
# reporting the correctly cased name back to the caller.
LEDGER_BY_LOWER: dict[str, str] = {name.lower(): name for name in LEDGER}


def search_internal_docs(query: str) -> str:
    """Search internal engineering and policy documentation.

    Use this when the user asks how something works, what a policy says,
    what the rules are, or where something is documented. When a question
    also depends on an actual amount, call the transaction tool as well.

    Args:
        query: Free text search query, for example "cloud spend approval".

    Returns:
        The matching documents, one per paragraph, each prefixed with its
        id and title. A message stating that nothing matched if there are
        no hits.
    """
    words = set(query.lower().split())
    matches = []

    for doc in DOCS:
        searchable = (doc["title"] + " " + doc["text"]).lower()
        if any(word in searchable for word in words):
            matches.append(f'{doc["id"]}: {doc["title"]}: {doc["text"]}')

    if not matches:
        return f'No documentation found for "{query}".'
    return "\n\n".join(matches)


def get_transaction_summary(vendor: str) -> str:
    """Return the total amount spent with a single vendor.

    Use this when the user asks how much was spent, what a vendor cost,
    or about invoices or payments. Also use it when a question about
    policy or approval depends on knowing an actual amount.

    Args:
        vendor: Vendor name exactly as it appears in the ledger, for
            example "AWS". Case insensitive.

    Returns:
        A single line with the vendor, the total in USD, and the invoice
        count. If the vendor is not in the ledger, a message naming the
        vendors that are, so the caller can retry with a valid name.
    """
    name = LEDGER_BY_LOWER.get(vendor.lower())

    if name is None:
        # Returned rather than raised on purpose. The model reads this,
        # sees the correct spelling, and retries. A raised exception would
        # end the run instead.
        known = ", ".join(LEDGER.keys())
        return f'Unknown vendor "{vendor}". Known vendors: {known}.'

    invoices = LEDGER[name]
    total = sum(item["amount_usd"] for item in invoices)
    return f"{name}: {total:,.2f} USD across {len(invoices)} invoices."


def create_expense_ticket(vendor: str, amount_usd: float, justification: str) -> str:
    """Create an expense approval ticket in the finance system.

    This writes to a live system and should only be used when the user
    explicitly asks to raise, file, or submit an expense request. Do not
    use it to answer a question about spend.

    Args:
        vendor: Vendor the expense is payable to.
        amount_usd: Amount in US dollars.
        justification: Business reason for the expense.

    Returns:
        A confirmation line containing the new ticket identifier and its
        status.
    """
    ticket_id = f"FIN-{random.randint(1000, 9999)}"
    return (
        f"Created ticket {ticket_id} for {vendor}, {amount_usd:,.2f} USD. "
        f"Status: pending. Justification: {justification}"
    )


if __name__ == "__main__":
    # Smoke test without a server, a model, or a network.
    print(search_internal_docs("cloud spend approval"))
    print(get_transaction_summary("aws"))
    print(get_transaction_summary("Amazon"))
    print(create_expense_ticket("AWS", 48210.55, "Q2 cloud infrastructure"))
