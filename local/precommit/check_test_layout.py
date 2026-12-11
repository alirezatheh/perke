"""Report test files that do not sit where their subject lives.

The `tests/units/` and `tests/integration/` trees are meant to mirror
the `src/` tree the whole way down, so that the tests covering a module
are always in the directory the module itself sits in.

Directories are compared, not file names: one module may be covered by
several test files, and a test file may cover a handful of small
modules, so `src/perke/infrastructure/services/hazm_text_preprocessor.py`
is served by any `tests/units/infrastructure/services/test_*.py`.

A test file that names its subject is held to that subject's directory
as well, so `test_hazm_text_preprocessor.py` has to sit wherever
`hazm_text_preprocessor.py` does rather than anywhere `src/` happens to
have a directory. A name that several modules share is satisfied by any
one of them.

Usage:
    python local/precommit/check_test_layout.py [package ...]

With no arguments the repository package is checked. The exit code is 1
when anything is misplaced.
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_ROOTS = ("units", "integration")
IGNORED_NAMES = frozenset({"conftest.py", "__init__.py"})


def packages() -> list[Path]:
    """Return packages that have both a `src/` and a `tests/` directory.

    Returns:
        The repository root when both `src/` and `tests/` exist.
    """
    if (REPO_ROOT / "src").is_dir() and (REPO_ROOT / "tests").is_dir():
        return [REPO_ROOT]
    return []


def source_modules(package: Path) -> dict[str, set[Path]]:
    """Where each module of a package lives.

    Args:
        package: The package directory.

    Returns:
        Every module file name mapped to the directories holding a
        module of that name, each relative to the package's own source
        root. The root itself is `Path(".")`.
    """
    modules: dict[str, set[Path]] = {}
    for root in (package / "src").iterdir():
        if root.name.endswith(".egg-info") or not root.is_dir():
            continue
        for path in root.rglob("*.py"):
            relative = path.relative_to(root)
            if path.name in IGNORED_NAMES or "tests" in relative.parts:
                continue
            modules.setdefault(path.name, set()).add(relative.parent)
    return modules


def misplaced(package: Path) -> list[str]:
    """Find the test files that are not sitting with their subject.

    Args:
        package: The package directory.

    Returns:
        One message per test file that is in the wrong directory.
    """
    modules = source_modules(package)
    directories = set().union(*modules.values()) if modules else set()
    wrong_place: list[str] = []
    tests_dir = package / "tests"

    for path in sorted(tests_dir.glob("test_*.py")):
        report = path.relative_to(REPO_ROOT)
        wrong_place.append(
            f"{report} (place test files under tests/units/ or tests/integration/)"
        )

    for suite in TEST_ROOTS:
        suite_root = tests_dir / suite
        if not suite_root.is_dir():
            continue

        for path in sorted(suite_root.rglob("test_*.py")):
            home = path.parent.relative_to(suite_root)
            name = path.name[len("test_") :]
            report = path.relative_to(REPO_ROOT)

            if home not in directories:
                wrong_place.append(f"{report} (no src/{home})")
            elif name in modules and home not in modules[name]:
                wanted = ", ".join(
                    f"tests/{suite}/{directory}" for directory in sorted(modules[name])
                )
                wrong_place.append(f"{report} ({name} lives in {wanted})")

    return wrong_place


def main(argv: list[str]) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "packages",
        nargs="*",
        help="Package directories to check. Defaults to the repository root.",
    )
    arguments = parser.parse_args(argv[1:])

    selected = (
        [Path(name).resolve() for name in arguments.packages]
        if arguments.packages
        else packages()
    )

    total = 0
    for package in selected:
        wrong_place = misplaced(package)
        total += len(wrong_place)

        if wrong_place:
            label = (
                package.name
                if package == REPO_ROOT
                else str(package.relative_to(REPO_ROOT))
            )
            print(f"\n{label}: {len(wrong_place)} misplaced")
            for line in wrong_place:
                print(f"  {line}")

    print(f"\n{total} test files are not mirroring their source tree.")
    return 1 if total else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
