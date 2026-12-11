# Contributing to perke

Thank you for contributing to `perke`. This guide documents the coding, testing, git, documentation, and pre-commit standards enforced across the repository. Also read [docs/architecture.md](docs/architecture.md) and [docs/testing.md](docs/testing.md) before making changes.

---

## Line Lengths
- Python code lines: maximum 88 characters (formatted by `black`).
- Python docstrings and comments: maximum 79 characters (enforced by `flake8 --max-doc-length=79`).
- Markdown prose paragraphs: do not hard-wrap prose across multiple lines; keep each paragraph on a single line so diffs remain clean.

---

## Markdown Guidelines
All Markdown files (`README.md`, `CONTRIBUTING.md`, `docs/**/*.md`, and `local/agents/**/*.md`, excluding `CHANGELOG.md` and `CODE_OF_CONDUCT.md`) are validated and auto-formatted by `local/precommit/check_markdown_guidelines.py --fix`:

- Use Title Case for headings, keeping minor words (`a`, `an`, `and`, `for`, `in`, `of`, `on`, `or`, `the`, `to`, `with`, and similar) lowercase unless first or last. Keep the package name `perke` lowercase in headings.
- Place a horizontal rule (`---`) with surrounding blank lines before every `##` heading.
- Do not place a blank line immediately after any heading (`#`, `##`, `###`, etc.) except where required by fenced blocks.
- Use `-` for unordered lists and align Markdown tables with single-space padding.
- Use single backticks for inline code, parameter names, symbols, and file paths.
- Keep prose paragraphs on a single line without manual line wraps.

Run the formatter directly after editing docs:

```bash
.venv/bin/python local/precommit/check_markdown_guidelines.py --fix README.md CONTRIBUTING.md docs/architecture.md docs/testing.md
```

---

## Git Guidelines
- Never commit directly to `main`. Create a feature or fix branch for every change.
- Name branches in lowercase with `-` separating words (for example `add-topic-cluster-plot` or `fix-position-rank-grammar`).
- Write commit subject lines in imperative present tense (for example `Add Persian RTL keyphrase plots`, not `Added Persian RTL keyphrase plots` or `Adds Persian RTL keyphrase plots`).
- Keep commits focused and verify all pre-commit hooks pass before committing.

---

## Python Guidelines
`perke` supports Python 3.12 through 3.13, with `3.13` pinned in `.python-version` as the default local development and lint runtime (constrained by `hazm`'s runtime bounds `>=3.12,<3.14`).

### Formatting and Linting
- Format Python code with `black --preview --enable-unstable-feature=string_processing`.
- Sort imports with `isort --profile=black --project=perke`.
- Lint with `flake8` including `flake8-docstrings` (`--docstring-convention=google`, `--max-doc-length=79`) and `flake8-annotations`.
- Type-check `src/perke` with `mypy` in strict mode (targeting Python 3.12 compatibility).
- Run static security analysis with `bandit --severity-level=all --confidence-level=all` (excluding `tests/`). Avoid `assert` in non-test source code; validate invariants with explicit checks and exceptions instead.

### Imports and Language Rules
Enforced automatically by `local/precommit/check_python_file_guidelines.py` and `local/precommit/check_no_inline_comments.py`:

- Do not include shebang lines (`#!`).
- Do not leave `__init__.py` files empty. Delete unnecessary package markers or include the docstring `"""NOTE: Do not remove this file."""`.
- Do not use `from __future__ import annotations`; write PEP 484 type annotations directly and quote forward references when needed.
- Use built-in generic types (`list`, `dict`, `set`, `tuple`, `frozenset`, `type`) instead of deprecated `typing` aliases (`List`, `Dict`, `Set`, `Tuple`, `FrozenSet`, `Type`).
- Use absolute imports everywhere outside `tests/`.
- Import `numpy` as `np` and `networkx` as `nx`.
- Use `pathlib.Path` instead of `os.path`.
- Use `os.getenv` instead of reading `os.environ`.
- Use `typer` instead of `argparse` or `click` for CLI entrypoints (stdlib-only hook and devtools scripts in `local/precommit/` and `local/devtools/` are exempt).
- Use `%s` lazy formatting in `logging` calls rather than f-strings, `.format()`, or eager `%` interpolation.
- Do not place explanatory comments inline on code lines; put comments on the line above. Tooling directives (`# noqa`, `# nosec`, `# pragma`, `# type: ignore`) may remain inline.

### Docstrings and Type Annotations
- Annotate every public and private function and method with PEP 484 parameter and return types.
- Write concise Google-style docstrings (`Args:`, `Returns:`, `Raises:`, `Attributes:`) wrapped to 79 characters, using single backticks around parameter names, class names, and values.
- On concrete implementations of abstract ABC methods, use the concise docstring `"""Implementation of abstract method."""` and keep the full behavioral contract on the abstract base classes under `src/perke/application/interfaces/`, `src/perke/application/commands/base.py`, and `src/perke/application/queries/base.py`.

---

## Architecture and Testing
- Follow the four-layer Clean Architecture boundaries (`domain/`, `application/`, `infrastructure/`, `presentation/`), pure CQRS (`commands/`, `queries/`, `Mediator`, `interfaces/`), and `inject` composition root (`di.py`) documented in [docs/architecture.md](docs/architecture.md). `numpy`, `scipy`, and `networkx` are treated as scientific built-ins in `domain/`, `infrastructure/services/` wraps only genuine external libraries (`huggingface_hub`, `hazm`, `nltk`, `matplotlib` + `arabic_reshaper` + `python-bidi`), and there is no `repositories/` or `application/services/` package.
- Follow the full TDD, 100% line and branch coverage, per-test time budget, auto-marked integration test, and no-hand-written-doubles rules in [docs/testing.md](docs/testing.md).
- Mirror `src/perke/` under `tests/units/` and `tests/integration/` so `.venv/bin/python local/precommit/check_test_layout.py` reports zero misplaced files.
- Verify full coverage, strict typing, diff coverage, per-test time budgets, and complexity reports before opening changes:

```bash
.venv/bin/pytest --cov --cov-report=term-missing --cov-fail-under=100 --enforce-test-budget
.venv/bin/mypy src/perke
.venv/bin/python local/devtools/diff_coverage.py --base origin/main
.venv/bin/python local/devtools/complexity_report.py --output .complexity-report && rm -rf .complexity-report
```

---

## Pre-Commit and Agent Configuration
Install development dependencies and pre-commit hooks into `.venv` (using Python 3.13 matching `.python-version`):

```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/pre-commit install
.venv/bin/pre-commit install --hook-type commit-msg
```

Run all configured checks across the repository:

```bash
.venv/bin/pre-commit run --all-files
```

Canonical agent instructions, commands, roles, skills, and permissions live in `local/agents/`. Tool-specific copies and `.vscode/settings.json` are gitignored and generated automatically by pre-commit, or on demand via:

```bash
.venv/bin/python local/precommit/generate_agent_files.py --quiet
.venv/bin/python local/precommit/generate_vscode_settings.py --quiet
```

Never edit generated files directly — update the canonical sources under `local/agents/` or `.pre-commit-config.yaml` and regenerate instead.
