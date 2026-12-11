"""Reject user-defined inline comments in Python files.

Allows tooling directives that must remain inline, such as `# noqa`
and `# type: ignore`.
"""

import io
import re
import sys
import tokenize
from pathlib import Path

ALLOWED_INLINE_RE = re.compile(
    r"^#\s*(?:"
    r"noqa|nosec|pragma|type:\s*ignore|pyright:\s*ignore|pylint:|"
    r"fmt:\s*|ruff:|mypy:|spellchecker:"
    r")(?:\b|:)",
    re.IGNORECASE,
)


def find_violations(path: Path) -> list[tuple[int, str]]:
    """Find inline comments that violate repository guidelines."""
    try:
        source = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return []

    lines = source.splitlines(keepends=True)
    violations: list[tuple[int, str]] = []

    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    except (tokenize.TokenError, IndentationError):
        return []

    for token in tokens:
        if token.type != tokenize.COMMENT:
            continue

        line_no, col = token.start
        comment_text = token.string.strip()

        if ALLOWED_INLINE_RE.match(comment_text):
            continue

        line = lines[line_no - 1]
        if line[:col].strip() == "":
            continue

        violations.append((line_no, comment_text))

    return violations


def should_skip(path: Path) -> bool:
    """Skip paths outside enforcement scope."""
    return path.suffix != ".py"


def main(argv: list[str]) -> int:
    """CLI entrypoint."""
    had_violations = False

    for filename in argv[1:]:
        path = Path(filename)
        if should_skip(path):
            continue

        violations = find_violations(path)
        for line_no, comment_text in violations:
            had_violations = True
            print(
                f"{path}:{line_no}: inline comment is not allowed; "
                "move comment to the line above "
                f"({comment_text})"
            )

    return 1 if had_violations else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
