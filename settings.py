"""Configuration loader for Gatekeeper.

Reads config.yaml once at import and exposes the values as module level
constants. Both processes import from here, so the role table the server
enforces and the tokens the agent sends come from the same source.

Nothing in this project hardcodes a path, threshold, port, or token.
"""

from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).parent / "config.yaml"
CONFIG: dict = yaml.safe_load(CONFIG_PATH.read_text())

# --- server ---------------------------------------------------------------

SERVER_HOST: str = CONFIG["server"]["host"]
SERVER_PORT: int = CONFIG["server"]["port"]
SERVER_PATH: str = CONFIG["server"]["path"]
SERVER_URL: str = f"http://{SERVER_HOST}:{SERVER_PORT}{SERVER_PATH}"

# --- access control -------------------------------------------------------

# Stored as sets because every use is a membership test.
ROLES: dict[str, set[str]] = {
    role: set(tools) for role, tools in CONFIG["roles"].items()
}

# token -> role, the direction the server needs.
TOKENS: dict[str, str] = dict(CONFIG["tokens"])

# role -> token, the direction the agent needs.
TOKEN_FOR_ROLE: dict[str, str] = {role: token for token, role in TOKENS.items()}

# --- middleware -----------------------------------------------------------

RATE_LIMIT_PER_MINUTE: int = CONFIG["middleware"]["rate_limit_per_minute"]
AUDITED_TOOLS: set[str] = set(CONFIG["middleware"]["audited_tools"])

# --- agent ----------------------------------------------------------------

MODEL_NAME: str = CONFIG["agent"]["model"]
RECURSION_LIMIT: int = CONFIG["agent"]["recursion_limit"]
APPROVAL_THRESHOLD_USD: float = float(CONFIG["agent"]["approval"]["threshold_usd"])
WRITE_TOOLS: set[str] = set(CONFIG["agent"]["approval"]["write_tools"])
