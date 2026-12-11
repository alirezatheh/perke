---
description: Review a pull request for correctness, security, code quality, testing, and documentation issues against repository guidelines
argument-hint: [PR number or URL, and/or what to focus on]
---

Review a pull request or local branch end to end against [CONTRIBUTING.md](CONTRIBUTING.md), [docs/architecture.md](docs/architecture.md), and [docs/testing.md](docs/testing.md). Focus on correctness, Clean Architecture boundaries, Persian NLP extraction and plotting accuracy, code quality, test rigor, and documentation consistency.

This is a read-only review. Do not modify files or commit changes.

$ARGUMENTS

---

## 1. Establish What Is Under Review
Determine the exact diff first:
- If given a pull request number or URL, inspect it with `gh pr view <pr> --json title,body,headRefName,baseRefName` and `gh pr diff <pr>`.
- Otherwise inspect the current branch's pull request with `gh pr view`, or compare the branch directly using `git log --oneline origin/main..HEAD` and `git diff origin/main...HEAD`.
- Use three-dot diff syntax (`origin/main...HEAD`) so only the branch's own changes are reviewed.

Open the full modified files for non-trivial changes so surrounding invariants and callers are visible.

---

## 2. Big Picture Logic and Extraction Correctness
- Does the change solve the actual problem described in the pull request?
- Does the code respect the Clean Architecture dependency rules in [docs/architecture.md](docs/architecture.md) (`domain/` imports only stdlib plus `numpy`/`scipy`/`networkx`, `application/` depends only on `domain/`, `inject`, and its own `application/` modules, `infrastructure/` never imports `presentation/`)?
- Are TextRank, SingleRank, TopicRank, PositionRank, MultipartiteRank, and Persian RTL plot shaping semantics preserved accurately?
- Trace all callers and public exports in `src/perke/__init__.py` and backwards-compatible shims (`perke.unsupervised.graph_based`, `perke.base`, `perke.cli`) for breaking changes or regressions.

---

## 3. Small Picture Logic
- Boundary conditions: empty text, single-candidate text, zero-edge graphs, overlapping/zero-gap offsets, missing POS tagger resources, and invalid parameters.
- Error handling: avoid silently swallowing exceptions or leaving partial state behind.
- Plot correctness: Persian RTL shaping (`arabic_reshaper` + `python-bidi`), readable fonts, non-overlapping labels, and figure cleanup.
- Import-time side effects and mutable default arguments.

---

## 4. Code Quality
Check both what pre-commit catches and what requires engineering judgment (naming, cohesion, dead code, stale comments):
- Maximum line length `88` for code and `79` for comments and docstrings.
- Full PEP 484 type annotations and Google-style docstrings on all public symbols, with single backticks around parameter and entity names.
- No inline comments outside allowed directives (`# noqa`, `# nosec`, `# pragma`, `# type: ignore`).
- `pathlib` over `os.path`, `os.getenv` over `os.environ`, Typer for CLI code, absolute imports in `src/`, built-in generics, and `%s` lazy logging.
- Verify any `# nosec` or `# pragma: allowlist secret` comment is tightly scoped and genuinely justified (for example intentional fault-injection code or synthetic test fixtures).
- No shebang lines and no empty `__init__.py` files.

---

## 5. Tests
- Every behavioral change has focused tests that fail without the change.
- `tests/units/` and `tests/integration/` mirror `src/perke/` (`local/precommit/check_test_layout.py` passes).
- No hand-written `@pytest.mark.integration` decorators (`tests/conftest.py` marks `tests/integration/` automatically).
- Plain module-level functions with AAA structure and descriptive names; no `class Test...` containers.
- Real domain models, real Matplotlib figures, and real Hazm pipelines instead of hand-written doubles.
- 100% line and branch coverage and per-test time budget pass (`pytest --cov --cov-report=term-missing --cov-fail-under=100 --enforce-test-budget` and `local/devtools/diff_coverage.py --base main`).

---

## 6. Documentation and Generated Files
- `README.md`, `CONTRIBUTING.md`, `docs/architecture.md`, and `docs/testing.md` reflect any changed CLI flags, fixtures, layers, or public APIs.
- Markdown follows `CONTRIBUTING.md` conventions (`markdown-guidelines` passes).
- Generated agent and editor files (`AGENTS.md`, `CLAUDE.md`, `.github/copilot-instructions.md`, `.claude/`, `.cursor/`, `.vscode/settings.json`) are never hand-edited or committed.
- Commit messages and pull request descriptions use imperative present tense with no tool attribution.

---

## 7. Verify Locally
Run the checks directly using virtualenv binaries (never `source .venv/bin/activate`):
- `.venv/bin/pre-commit run --all-files`
- `.venv/bin/pytest --cov --cov-report=term-missing --cov-fail-under=100 --enforce-test-budget`
- `.venv/bin/python local/devtools/diff_coverage.py --base main`
- `.venv/bin/perke demo`

Report concrete findings grouped by severity (**Blocking**, **Should fix**, **Nitpick (optional)**) anchored to exact file paths and line numbers, and list anything that could not be verified.
