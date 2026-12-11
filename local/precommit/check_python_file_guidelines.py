"""Reject Python files that break the repository's coding guidelines.

Rules enforced:

* No file starts with a shebang. Nothing in this repository is run as
  `./script.py`; every entrypoint goes through `python -m` or a console
  script, so a shebang is noise that also drifts out of date.
* An `__init__.py` may not be empty. A package marker that carries no
  code still has to say why it exists, so that nobody deletes it while
  tidying up. The repository's wording is a module docstring reading
  `NOTE: Do not remove this file.`
* No `from __future__ import annotations`. Write standard type
  annotations directly and quote forward references when needed.
* Use Typer for CLI tools instead of `argparse` or `click` (tooling
  scripts under `local/precommit/` and `local/devtools/` stay stdlib-only
  and are exempt).
* Use `pathlib` instead of `os.path`.
* Use `os.getenv` instead of reading from `os.environ`.
* Use standard third-party aliases (`import pandas as pd`,
  `import numpy as np`).
* Use absolute imports for local modules outside `tests/`.
* Use built-in generic types (`list`, `dict`, `set`, `tuple`,
  `frozenset`, `type`) instead of deprecated `typing` aliases.
* Use `%s` lazy formatting in `logging` calls instead of f-strings,
  `.format()`, or eager `%` interpolation.
"""

import ast
import sys
from pathlib import Path

NOTE = 'a "NOTE: Do not remove this file." docstring'

REQUIRED_ALIASES = {
    "pandas": "pd",
    "numpy": "np",
}

DEPRECATED_TYPING_GENERICS = {
    "Dict": "dict",
    "FrozenSet": "frozenset",
    "List": "list",
    "Set": "set",
    "Tuple": "tuple",
    "Type": "type",
}

LOG_METHODS = frozenset(
    {
        "debug",
        "info",
        "warning",
        "warn",
        "error",
        "critical",
        "exception",
        "log",
    }
)


def _is_typer_exempt(path: Path) -> bool:
    """Return True when `path` is exempt from requiring Typer."""
    parts = path.parts
    for index in range(len(parts) - 1):
        if parts[index] == "local" and parts[index + 1] in {"precommit", "devtools"}:
            return True
    return False


def _is_test_file(path: Path) -> bool:
    """Return True when `path` is inside a `tests/` directory."""
    return "tests" in path.parts


def _is_os_attribute(node: ast.AST, attr: str) -> bool:
    """Return True when `node` represents `os.<attr>`."""
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
        and node.attr == attr
    )


LOGGER_NAMES = frozenset({"logging", "logger", "log", "_logger", "_log"})


def _is_logger_name(name: str) -> bool:
    """Return True when `name` is a logger identifier."""
    lowered = name.lower()
    return lowered in LOGGER_NAMES or lowered.endswith("_logger")


def _is_get_logger_call(node: ast.AST) -> bool:
    """Return True when `node` calls `getLogger(...)`."""
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
    return name == "getLogger"


def _collect_bound_loggers(tree: ast.AST) -> tuple[frozenset[str], frozenset[str]]:
    """Collect variable and attribute names assigned from `getLogger(...)`."""
    bound_names: set[str] = set()
    bound_attrs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and _is_get_logger_call(node.value):
            targets = node.targets
        elif (
            isinstance(node, ast.AnnAssign)
            and node.value is not None
            and _is_get_logger_call(node.value)
        ):
            targets = [node.target]
        else:
            continue

        for target in targets:
            if isinstance(target, ast.Name):
                bound_names.add(target.id)
            elif isinstance(target, ast.Attribute):
                bound_attrs.add(target.attr)

    return frozenset(bound_names), frozenset(bound_attrs)


def _is_logger_receiver(
    node: ast.AST,
    bound_names: frozenset[str] = frozenset(),
    bound_attrs: frozenset[str] = frozenset(),
) -> bool:
    """Return True when `node` looks like a logger or the `logging` module."""
    if isinstance(node, ast.Name):
        return _is_logger_name(node.id) or node.id in bound_names
    if isinstance(node, ast.Attribute):
        return _is_logger_name(node.attr) or node.attr in bound_attrs
    if isinstance(node, ast.Call):
        return _is_get_logger_call(node)
    return False


def _extract_log_message(node: ast.Call) -> ast.AST | None:
    """Return the message argument node of a logging call, if present."""
    msg_index = (
        1 if isinstance(node.func, ast.Attribute) and node.func.attr == "log" else 0
    )
    if len(node.args) > msg_index:
        return node.args[msg_index]
    for keyword in node.keywords:
        if keyword.arg == "msg":
            return keyword.value
    return None


def _is_eager_log_format(node: ast.AST) -> bool:
    """Return True when a log message uses f-strings, `.format()`, or `%`."""
    if isinstance(node, ast.JoinedStr):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _is_eager_log_format(node.left) or _is_eager_log_format(node.right)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "format"
        and isinstance(node.func.value, ast.Constant)
        and isinstance(node.func.value.value, str)
    ):
        return True
    if (
        isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.Mod)
        and isinstance(node.left, ast.Constant)
        and isinstance(node.left.value, str)
    ):
        return True
    return False


def _check_import_node(node: ast.Import, path: Path) -> list[str]:
    """Check an `ast.Import` node against repository import rules."""
    problems: list[str] = []
    typer_exempt = _is_typer_exempt(path)

    for alias in node.names:
        name = alias.name
        if name == "os.path" or name in {"posixpath", "ntpath"}:
            problems.append(f"{path}:{node.lineno}: use `pathlib` instead of `{name}`")
        elif not typer_exempt and (name == "argparse" or name.startswith("argparse.")):
            problems.append(f"{path}:{node.lineno}: use `typer` instead of `argparse`")
        elif not typer_exempt and (name == "click" or name.startswith("click.")):
            problems.append(f"{path}:{node.lineno}: use `typer` instead of `click`")
        elif name in REQUIRED_ALIASES and alias.asname != REQUIRED_ALIASES[name]:
            expected = REQUIRED_ALIASES[name]
            problems.append(f"{path}:{node.lineno}: import `{name}` as `{expected}`")

    return problems


def _check_import_from_node(node: ast.ImportFrom, path: Path) -> list[str]:
    """Check an `ast.ImportFrom` node against repository import rules."""
    problems: list[str] = []
    module = node.module or ""
    imported_names = [alias.name for alias in node.names]
    typer_exempt = _is_typer_exempt(path)
    is_test = _is_test_file(path)

    if module == "__future__" and "annotations" in imported_names:
        problems.append(
            f"{path}:{node.lineno}: do not use `from __future__ import annotations`"
        )

    if node.level > 0 and not is_test:
        problems.append(
            f"{path}:{node.lineno}: use absolute imports instead of relative imports"
        )

    if module in {"os.path", "posixpath", "ntpath"} or (
        module == "os" and "path" in imported_names
    ):
        problems.append(f"{path}:{node.lineno}: use `pathlib` instead of `os.path`")

    if module == "os" and "environ" in imported_names:
        problems.append(
            f"{path}:{node.lineno}: use `os.getenv` instead of `os.environ`"
        )

    if not typer_exempt and (module == "argparse" or module.startswith("argparse.")):
        problems.append(f"{path}:{node.lineno}: use `typer` instead of `argparse`")

    if not typer_exempt and (module == "click" or module.startswith("click.")):
        allowed_test_unstyle = (
            is_test and module == "click" and imported_names == ["unstyle"]
        )
        if not allowed_test_unstyle:
            problems.append(f"{path}:{node.lineno}: use `typer` instead of `click`")

    if module == "typing":
        for name in imported_names:
            if name in DEPRECATED_TYPING_GENERICS:
                builtin = DEPRECATED_TYPING_GENERICS[name]
                problems.append(
                    f"{path}:{node.lineno}: use built-in `{builtin}` "
                    f"instead of `typing.{name}`"
                )

    return problems


def _check_ast(tree: ast.AST, path: Path) -> list[str]:
    """Inspect a parsed AST for coding guideline violations."""
    problems: list[str] = []
    bound_names, bound_attrs = _collect_bound_loggers(tree)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            problems.extend(_check_import_node(node=node, path=path))
        elif isinstance(node, ast.ImportFrom):
            problems.extend(_check_import_from_node(node=node, path=path))
        elif isinstance(node, ast.Attribute):
            if _is_os_attribute(node=node, attr="path"):
                problems.append(
                    f"{path}:{node.lineno}: use `pathlib` instead of `os.path`"
                )
            elif (
                isinstance(node.value, ast.Name)
                and node.value.id == "typing"
                and node.attr in DEPRECATED_TYPING_GENERICS
            ):
                builtin = DEPRECATED_TYPING_GENERICS[node.attr]
                problems.append(
                    f"{path}:{node.lineno}: use built-in `{builtin}` "
                    f"instead of `typing.{node.attr}`"
                )
        elif isinstance(node, ast.Subscript):
            if isinstance(node.ctx, ast.Load) and _is_os_attribute(
                node=node.value, attr="environ"
            ):
                problems.append(
                    f"{path}:{node.lineno}: use `os.getenv` instead of "
                    "`os.environ[...]`"
                )
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "get" and _is_os_attribute(
                node=node.func.value, attr="environ"
            ):
                problems.append(
                    f"{path}:{node.lineno}: use `os.getenv` instead of "
                    "`os.environ.get(...)`"
                )
            elif node.func.attr in LOG_METHODS and _is_logger_receiver(
                node=node.func.value,
                bound_names=bound_names,
                bound_attrs=bound_attrs,
            ):
                message_node = _extract_log_message(node)
                if message_node is not None and _is_eager_log_format(message_node):
                    problems.append(
                        f"{path}:{node.lineno}: use `%s` lazy formatting "
                        "in logging calls instead of f-strings or `.format()`"
                    )

    return problems


def check(path: Path) -> list[str]:
    """Report every guideline rule the given Python file breaks.

    Args:
        path: The Python file to inspect.

    Returns:
        One message per violation, empty when the file is fine.
    """
    try:
        source = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return []

    problems = []

    if source.startswith("#!"):
        problems.append(
            f"{path}:1: shebang lines are not used in this repository; remove it"
        )

    if path.name == "__init__.py" and not source.strip():
        problems.append(
            f"{path}: an empty __init__.py is not allowed; delete it, or "
            f"say why it has to stay with {NOTE}"
        )

    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError:
        return problems

    problems.extend(_check_ast(tree=tree, path=path))
    return sorted(problems)


def main(argv: list[str]) -> int:
    """CLI entrypoint."""
    problems = []
    for filename in argv[1:]:
        path = Path(filename)
        if path.suffix == ".py":
            problems.extend(check(path))

    for problem in problems:
        print(problem)

    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
