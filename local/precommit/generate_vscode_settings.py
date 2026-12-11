"""Render `.vscode/settings.json` from the repo's own configuration.

The editor has to be told the same things the tooling already knows: which
`src/` roots are importable, and which arguments black, flake8 and isort run
with. Keeping a second hand-written copy in `.vscode/settings.json` means the
two drift apart, so the file is generated and gitignored instead.

Derived from:
- `src` for `python.analysis.extraPaths`.
- The black, flake8 and isort hooks in `.pre-commit-config.yaml` for the
  matching formatter and linter extension arguments.
- flake8's `--max-doc-length` and black's line length for `editor.rulers`.
- `local/agents/permissions.yaml` for the commands chat may run unattended.

Everything that has no other source of truth (formatter bindings, excluded
files) is declared in `EDITOR_SETTINGS` below.
"""

import argparse
import json
import sys
from pathlib import Path

import yaml
from agent_permissions import load_permissions

REPO_ROOT = Path(__file__).resolve().parents[2]
PRE_COMMIT_CONFIG = REPO_ROOT / ".pre-commit-config.yaml"
OUTPUT = REPO_ROOT / ".vscode" / "settings.json"

SOURCE_ROOT_GLOBS = ("src",)

HOOK_ARG_SETTINGS = {
    "black": "black-formatter.args",
    "flake8": "flake8.args",
    "isort": "isort.args",
}

BLACK_DEFAULT_LINE_LENGTH = 88

EDITOR_SETTINGS = {
    "python.envFile": "${workspaceFolder}/.env",
    "python.analysis.typeCheckingMode": "basic",
    "python.analysis.aiCodeActions": {"implementAbstractClasses": True},
    "python.testing.pytestArgs": ["."],
    "python.testing.unittestEnabled": False,
    "[python]": {
        "diffEditor.ignoreTrimWhitespace": False,
        "editor.formatOnType": True,
        "editor.defaultFormatter": "ms-python.black-formatter",
        "editor.formatOnSave": True,
        "editor.codeActionsOnSave": {"source.organizeImports": "explicit"},
    },
    "files.exclude": {
        "**/__pycache__": True,
        "**/.*cache*": True,
        "**/*.egg-info": True,
        "**/*.coverage*": True,
    },
}


def _source_roots() -> list[str]:
    """Collect the importable source roots present in the repo.

    Returns:
        Workspace-relative paths prefixed with `./`, sorted for stability.
    """
    roots = set()
    for pattern in SOURCE_ROOT_GLOBS:
        for path in REPO_ROOT.glob(pattern):
            if path.is_dir():
                roots.add(f"./{path.relative_to(REPO_ROOT).as_posix()}")
    return sorted(roots)


def _normalize_arg(arg: str) -> str:
    """Collapse a pre-commit list-style argument into a flat value.

    A few hooks spell their comma-separated values as an indented YAML block,
    which folds into one scalar with stray `-` item markers in it. flake8
    tolerates that because it splits on whitespace too, but the editor
    extensions are cleaner with a plain comma-separated value.

    Args:
        arg: A single argument as parsed from the hook configuration.

    Returns:
        The argument with any folded list rewritten as `key=a,b,c`.
    """
    prefix, separator, value = arg.partition("=")
    if not separator or "-" not in value:
        return arg
    items = [item for item in value.split() if item != "-"]
    if not items:
        return arg
    return f"{prefix}={','.join(items)}"


def _hook_args() -> dict[str, list[str]]:
    """Read the formatter and linter arguments out of the pre-commit config.

    Returns:
        Each VS Code settings key from `HOOK_ARG_SETTINGS` mapped to the
        arguments its corresponding pre-commit hook runs with.

    Raises:
        RuntimeError: If a hook named in `HOOK_ARG_SETTINGS` is missing.
    """
    config = yaml.safe_load(PRE_COMMIT_CONFIG.read_text(encoding="utf-8"))
    found = {}
    for repository in config["repos"]:
        for hook in repository["hooks"]:
            setting = HOOK_ARG_SETTINGS.get(hook["id"])
            if setting is not None:
                found[setting] = [_normalize_arg(arg) for arg in hook.get("args", [])]
    missing = set(HOOK_ARG_SETTINGS.values()) - set(found)
    if missing:
        raise RuntimeError(
            f"{PRE_COMMIT_CONFIG.name} is missing hooks for:"
            f" {', '.join(sorted(missing))}"
        )
    return found


def _arg_value(args: list[str], *names: str) -> str | None:
    """Look up the value of a command line option.

    Args:
        args: The arguments a hook runs with.
        *names: The option spellings to accept, e.g. `--line-length` and `-l`.

    Returns:
        The value given for the first matching option, whether it was written
        as `--option=value` or as two separate arguments, or `None` if none of
        the options are present.
    """
    for index, arg in enumerate(args):
        name, separator, value = arg.partition("=")
        if name not in names:
            continue
        if separator:
            return value
        if index + 1 < len(args):
            return args[index + 1]
    return None


def _rulers(hook_args: dict[str, list[str]]) -> list[int]:
    """Derive the Python editor rulers from the linter and formatter limits.

    Args:
        hook_args: The mapping returned by `_hook_args`.

    Returns:
        The doc length flake8 enforces and the line length black wraps at.

    Raises:
        RuntimeError: If the flake8 hook declares no `--max-doc-length`.
    """
    doc_length = _arg_value(hook_args["flake8.args"], "--max-doc-length")
    if doc_length is None:
        raise RuntimeError(
            f"{PRE_COMMIT_CONFIG.name} is missing a flake8 --max-doc-length"
        )
    line_length = _arg_value(hook_args["black-formatter.args"], "--line-length", "-l")
    return [
        int(doc_length),
        int(line_length) if line_length else BLACK_DEFAULT_LINE_LENGTH,
    ]


def _build() -> dict:
    """Assemble the full settings document.

    Returns:
        The settings mapping, ordered so the derived Python analysis and
        tooling keys come before the hand-declared editor preferences.
    """
    hook_args = _hook_args()
    settings = {"python.analysis.extraPaths": _source_roots()}
    settings.update(hook_args)
    settings.update(EDITOR_SETTINGS)
    settings["chat.tools.terminal.autoApprove"] = {
        prefix: True for prefix in load_permissions()["shell"]
    }
    settings["[python]"] = EDITOR_SETTINGS["[python]"] | {
        "editor.rulers": _rulers(hook_args)
    }
    return settings


def main() -> int:
    """Write `.vscode/settings.json`.

    Returns:
        The process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress the path of the generated file.",
    )
    args = parser.parse_args()

    banner = {
        "//": "Generated by local/precommit/generate_vscode_settings.py. Do not edit."
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(banner | _build(), indent=2) + "\n",
        encoding="utf-8",
    )

    if not args.quiet:
        print(OUTPUT.relative_to(REPO_ROOT).as_posix())
    return 0


if __name__ == "__main__":
    sys.exit(main())
