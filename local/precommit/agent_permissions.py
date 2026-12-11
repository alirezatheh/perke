"""Read the single source of truth for what agents may run unattended.

Every coding agent keeps its allow-list in a different location and shape —
for example `.claude/settings.json` or VS Code's
`chat.tools.terminal.autoApprove` setting — so the list itself lives in
`local/agents/permissions.yaml` and each generator renders it for its own tool.
"""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
PERMISSIONS_SOURCE = REPO_ROOT / "local" / "agents" / "permissions.yaml"


def load_permissions() -> dict[str, list[str]]:
    """Load the command prefixes and external paths agents are allowed.

    Returns:
        The `shell` and `read` entries, each defaulting to an empty list.

    Raises:
        RuntimeError: If the source file is missing.
    """
    if not PERMISSIONS_SOURCE.is_file():
        raise RuntimeError(f"Missing permission source: {PERMISSIONS_SOURCE}")
    document = yaml.safe_load(PERMISSIONS_SOURCE.read_text()) or {}
    return {
        "shell": list(document.get("shell") or []),
        "read": list(document.get("read") or []),
    }
