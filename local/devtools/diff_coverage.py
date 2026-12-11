"""Fail when a line this branch added or changed is not fully covered.

This is the branch diff-coverage gate. `pyproject.toml` does not set
`fail_under`, so filtered local runs (`pytest -k ... --cov`) stay usable
while CI enforces `--cov-fail-under=100` on the full suite. Locally, run
this script against a branch's diff to confirm every added or changed
line ran and took both sides of every branch:

    pytest --cov
    python local/devtools/diff_coverage.py --base main
"""

import argparse
import json
import re
import subprocess  # nosec B404
import sys
import tempfile
from fnmatch import fnmatch
from pathlib import Path

import coverage

HUNK_HEADER = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def _run_git(*args: str) -> str:
    result = subprocess.run(  # nosec B603 B607
        ["git", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def _merge_base(base: str) -> str | None:
    result = subprocess.run(  # nosec B603 B607
        ["git", "merge-base", base, "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def added_lines(base: str) -> dict[Path, set[int]]:
    """Map each changed file to the line numbers this branch introduced.

    Args:
        base: The git ref to compare against, such as `main`.

    Returns:
        A mapping of absolute path to the set of added or modified line
        numbers, taken from the diff against the merge base so that
        commits landed on `base` since branching are not counted. Every
        line of an untracked file counts as added.
    """
    top = Path(_run_git("rev-parse", "--show-toplevel").strip())
    start = _merge_base(base) or base
    diff = _run_git("diff", "--unified=0", "--no-color", start, "--")
    changed: dict[Path, set[int]] = {}
    current: Path | None = None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            target = line[4:].strip()
            current = None if target == "/dev/null" else top / target[2:]
            continue
        if current is None:
            continue
        match = HUNK_HEADER.match(line)
        if match:
            first = int(match.group(1))
            count = int(match.group(2) or 1)
            if count:
                changed.setdefault(current, set()).update(range(first, first + count))

    for name in _run_git(
        "ls-files", "--others", "--exclude-standard", "--full-name"
    ).split():
        path = top / name
        if path.suffix == ".py" and path.exists():
            total = len(path.read_text(encoding="utf-8").splitlines())
            changed.setdefault(path, set()).update(range(1, total + 1))
    return changed


def half_taken_branches(cov: coverage.Coverage) -> dict[Path, set[int]]:
    """Map each measured file to the lines a branch never left both ways.

    Args:
        cov: A loaded coverage object.

    Returns:
        A mapping of absolute path to the line numbers holding a branch
        the run only took one side of. Empty when the data was collected
        without branch measurement.
    """
    with tempfile.TemporaryDirectory() as directory:
        report_file = Path(directory) / "coverage.json"
        cov.json_report(outfile=str(report_file))
        report = json.loads(report_file.read_text(encoding="utf-8"))

    root = Path.cwd().resolve()
    return {
        (root / name).resolve(): {line for line, _ in summary["missing_branches"]}
        for name, summary in report["files"].items()
        if summary.get("missing_branches")
    }


def uncovered_additions(data_file: str, base: str) -> dict[Path, list[int]]:
    """Find added lines that the test run never fully exercised.

    Args:
        data_file: Path to the coverage data file to read.
        base: The git ref to compare against.

    Returns:
        A mapping of path to the sorted added lines that either never ran
        or left one side of a branch untaken, limited to Python files
        under the configured coverage sources.
    """
    cov = coverage.Coverage(data_file=data_file)
    cov.load()
    root = Path.cwd().resolve()
    sources = [(root / source).resolve() for source in cov.config.source or ["src"]]
    omit = cov.config.run_omit or []
    half_taken = half_taken_branches(cov)

    gaps: dict[Path, list[int]] = {}
    for path, lines in added_lines(base).items():
        if path.suffix != ".py":
            continue
        if not any(path.is_relative_to(source) for source in sources):
            continue
        if any(fnmatch(str(path), pattern) for pattern in omit):
            continue
        # A file nothing imported is absent from the data but still has
        # statements, so analyse every changed path rather than only the
        # measured ones.
        try:
            _, statements, _, missing, _ = cov.analysis2(str(path))
        except coverage.CoverageException:
            continue
        relevant = lines & set(statements)
        uncovered = sorted(
            (relevant & set(missing)) | (lines & half_taken.get(path, set()))
        )
        if uncovered:
            gaps[path] = uncovered
    return gaps


def _format(numbers: list[int]) -> str:
    ranges: list[str] = []
    start = previous = numbers[0]
    for number in numbers[1:]:
        if number == previous + 1:
            previous = number
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = number
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ", ".join(ranges)


def main() -> int:
    """Report added lines that no test executed.

    Returns:
        `0` when every added line ran, `1` otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="main")
    parser.add_argument("--data-file", default=".coverage")
    args = parser.parse_args()

    if not Path(args.data_file).exists():
        raise SystemExit(
            f"no coverage data at {args.data_file}; run pytest --cov first"
        )

    gaps = uncovered_additions(args.data_file, args.base)
    if not gaps:
        print("every added line is covered")
        return 0

    total = sum(len(lines) for lines in gaps.values())
    print(f"{total} added line(s) are not fully covered:\n")
    root = Path.cwd()
    for path in sorted(gaps):
        try:
            shown = path.relative_to(root)
        except ValueError:
            shown = path
        print(f"  {shown}: {_format(gaps[path])}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
