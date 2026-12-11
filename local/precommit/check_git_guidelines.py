"""Validate git naming and commit message guidelines.

Enforced rules:
- Branch names should be lowercase and use `-` as separator when needed.
- Commit messages should be imperative/present tense.
"""

import argparse
import re
import subprocess  # nosec
import sys
from pathlib import Path

BRANCH_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")

PAST_TENSE_PREFIXES = {
    "added",
    "fixed",
    "updated",
    "removed",
    "moved",
    "refactored",
    "changed",
    "renamed",
    "implemented",
    "created",
}

THIRD_PERSON_PREFIXES = {
    "adds",
    "fixes",
    "updates",
    "removes",
    "moves",
    "refactors",
    "changes",
    "renames",
    "implements",
    "creates",
}


def check_branch_name() -> int:
    """Validate active branch name format."""
    try:
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()  # nosec
    except (subprocess.CalledProcessError, FileNotFoundError):
        return 0

    if branch in {"HEAD", ""}:
        return 0

    if BRANCH_NAME_RE.match(branch):
        return 0

    print(
        "Branch name guideline violation: "
        f"`{branch}` is invalid. Use lowercase names with `-` between words "
        "(e.g., `branch-1`)."
    )
    return 1


def _first_subject_line(message: str) -> str:
    for line in message.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            return stripped
    return ""


def check_commit_message(message_file: Path) -> int:
    """Validate commit message mood/tense from commit-msg file."""
    try:
        message = message_file.read_text(encoding="utf-8")
    except OSError:
        return 0

    subject = _first_subject_line(message=message)
    if not subject:
        return 0

    first_token = subject.split()[0].strip("[]():,.").lower()
    if first_token in PAST_TENSE_PREFIXES:
        print(
            "Commit message guideline violation: use present tense "
            f"(found `{first_token}`)."
        )
        return 1

    if first_token in THIRD_PERSON_PREFIXES:
        print(
            "Commit message guideline violation: use imperative mood "
            f"(found `{first_token}`)."
        )
        return 1

    return 0


def main(argv: list[str]) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-branch", action="store_true")
    parser.add_argument("--check-commit-message", type=Path)
    args = parser.parse_args(argv[1:])

    if args.check_branch:
        return check_branch_name()

    if args.check_commit_message is not None:
        return check_commit_message(message_file=args.check_commit_message)

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
