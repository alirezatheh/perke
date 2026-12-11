"""Report cyclomatic complexity for production functions and methods."""

import argparse
import ast
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from radon.complexity import cc_rank, cc_visit_ast

REPO_ROOT = Path(__file__).resolve().parents[2]
EXCLUDED_PARTS = {"tests", "__pycache__"}


def _functions(
    node: ast.AST,
    scope: tuple[str, ...] = (),
) -> Iterator[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]:
    for child in ast.iter_child_nodes(node):
        nested = scope
        if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            nested = (*scope, child.name)
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield ".".join(nested), child
        yield from _functions(node=child, scope=nested)


def _scan(
    root: Path,
    sources: list[Path],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    paths = sorted({path for source in sources for path in source.rglob("*.py")})
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    scanned = 0
    for path in paths:
        relative = path.relative_to(root)
        if EXCLUDED_PARTS.intersection(relative.parts):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for name, node in _functions(tree):
                score = cc_visit_ast(ast_node=node)[0].complexity
                rows.append(
                    {
                        "path": relative.as_posix(),
                        "name": name,
                        "line": node.lineno,
                        "end_line": node.end_lineno,
                        "complexity": score,
                        "rank": cc_rank(cc=score),
                    }
                )
            scanned += 1
        except (SyntaxError, UnicodeError, OSError) as error:
            errors.append({"path": relative.as_posix(), "error": str(error)})
    rows.sort(key=lambda row: (-row["complexity"], row["path"], row["line"]))
    return rows, errors, scanned


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Top 20 Function and Method Complexities",
        "",
        f"Status: {report['status']}. Metric: Radon cyclomatic complexity.",
        (
            f"Scanned {report['files_scanned']} files and "
            f"{len(report['functions'])} functions/methods; tests are excluded."
        ),
        "",
        "| # | Function / Method | Location | Complexity | Rank |",
        "|---|-------------------|----------|------------|------|",
    ]
    for index, row in enumerate(report["functions"][:20], start=1):
        lines.append(
            f"| {index} | `{row['name']}` | `{row['path']}:{row['line']}` | "
            f"{row['complexity']} | {row['rank']} |"
        )
    if not report["functions"]:
        lines.extend(["", "No functions or methods found in the selected sources."])
    if report["errors"]:
        lines.extend(["", "Errors (the report is incomplete):"])
        for error in report["errors"]:
            lines.append(f"- {error['path']}: {error['error']}")
    return "\n".join(lines) + "\n"


def main() -> int:
    """Write a full JSON inventory and the twenty highest complexity scores.

    Returns:
        Zero on a complete scan, one on a source or parsing error.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--source", type=Path, action="append")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    sources = args.source or [Path("src")]
    resolved = [(root / source).resolve() for source in sources]
    if any(not path.is_relative_to(root) or not path.is_dir() for path in resolved):
        parser.error("Every source must be an existing directory inside --root")
    rows, errors, scanned = _scan(root=root, sources=resolved)
    report = {
        "status": "error" if errors else "completed",
        "metric": "cyclomatic_complexity",
        "sources": [path.relative_to(root).as_posix() for path in resolved],
        "files_scanned": scanned,
        "functions": rows,
        "errors": errors,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "complexity.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    markdown = _markdown(report)
    (args.output / "complexity-top20.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
