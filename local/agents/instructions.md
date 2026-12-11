# Working Notes for Coding Agents

`perke` is a Persian unsupervised graph-based keyphrase extraction package with Clean Architecture, CQRS, Typer CLI, and Persian RTL visualization tools (`src/perke/`). Read [CONTRIBUTING.md](CONTRIBUTING.md), [docs/architecture.md](docs/architecture.md), and [docs/testing.md](docs/testing.md) before assuming a convention rather than re-deriving it from a diff, and check [README.md](README.md) for the public API and CLI surface.

---

## Commands Cheat Sheet
| Task                         | Command                                                                                       |
|------------------------------|-----------------------------------------------------------------------------------------------|
| All tests                    | `.venv/bin/pytest`                                                                            |
| Unit tests only              | `.venv/bin/pytest -m "not integration"`                                                       |
| Integration tests only       | `.venv/bin/pytest -m integration`                                                             |
| One test file                | `.venv/bin/pytest tests/units/domain/test_ranking_domain_service.py`                          |
| Full coverage + budget gate  | `.venv/bin/pytest --cov --cov-report=term-missing --cov-fail-under=100 --enforce-test-budget` |
| Static type check            | `.venv/bin/mypy src/perke`                                                                    |
| Branch diff coverage check   | `.venv/bin/python local/devtools/diff_coverage.py --base main`                                |
| Cyclomatic complexity report | `.venv/bin/python local/devtools/complexity_report.py --output .complexity-report`            |
| CLI demo                     | `.venv/bin/perke demo`                                                                        |
| Lint everything              | `.venv/bin/pre-commit run --all-files`                                                        |
| Check test layout            | `.venv/bin/python local/precommit/check_test_layout.py`                                       |
| Regenerate agent files       | `.venv/bin/python local/precommit/generate_agent_files.py --quiet`                            |
| Regenerate editor settings   | `.venv/bin/python local/precommit/generate_vscode_settings.py`                                |
| Commit                       | use the **`/commit`** command                                                                 |
| Open a PR                    | use the **`/create_pr`** command (current branch to `main`)                                   |

---

## Hard Rules
- **Plain human commits and PRs.** Write plain imperative, present-tense commit messages with optional `-` bullets for multi-part changes. Never add attribution lines or trailers to commits, PRs, code, comments, or documentation. Do not use conventional-commit prefixes (`feat:`, `fix:`, etc.); the `git-commit-message-guidelines` hook rejects past-tense and third-person openers.
- **Never use `source` or `.` in a shell command.** Call virtualenv binaries directly by path (for example `.venv/bin/pytest` and `.venv/bin/pre-commit`), never `source .venv/bin/activate`.
- **Preserve Clean Architecture boundaries.** Follow [docs/architecture.md](docs/architecture.md): `domain/` imports only stdlib plus scientific built-ins (`numpy`, `scipy`, `networkx`), `application/` imports only `domain/`, `inject`, and its own `application/` modules, and `infrastructure/` wraps genuine external libraries (`hazm`, `huggingface_hub`, `nltk`, `matplotlib`, `arabic_reshaper`, `bidi`) and never imports `presentation/`. Concrete ABC overrides use `"""Implementation of abstract method."""`.
- **No inline comments.** Put comments on their own line above the code. Only tooling directives (`# noqa`, `# nosec`, `# pragma`, `# type: ignore`) are allowed inline.
- **Follow `python-file-guidelines`.** No shebang lines, no empty `__init__.py` (use real content or `"""NOTE: Do not remove this file."""`), no `from __future__ import annotations`, Typer for CLI entrypoints instead of `argparse` or `click` (except stdlib-only scripts under `local/precommit/` and `local/devtools/`), `pathlib` instead of `os.path`, `os.getenv` instead of `os.environ`, absolute imports under `src/`, built-in generics (`list`, `dict`, `set`, `tuple`, `frozenset`, `type`) instead of deprecated `typing` aliases, and `%s` lazy formatting in `logging` calls.
- **Line lengths.** Maximum `88` characters for Python code, `79` characters for comments and Google-style docstrings, and no hard-wrapping for Markdown prose (let editors and viewers soft-wrap each paragraph or bullet).
- **Mirrored test layout and auto integration marker.** `tests/units/` and `tests/integration/` mirror `src/perke/` (`domain/`, `application/`, `infrastructure/`, `presentation/`). `local/precommit/check_test_layout.py` and the `test-layout` hook fail on misplaced files. Never write `@pytest.mark.integration` by hand; `tests/conftest.py` applies it automatically under `tests/integration/`.
- **Plain-function tests against real domain and rendering objects.** Use module-level pytest functions with AAA structure and descriptive names; never use `class Test...` containers or hand-written fake doubles. Use real domain models, real `MatplotlibKeyphrasePlotter`, and real `HazmTextPreprocessor` in integration tests.
- **100% line and branch coverage plus per-test time budget.** Run `.venv/bin/pytest --cov --cov-report=term-missing --cov-fail-under=100 --enforce-test-budget` and `.venv/bin/python local/devtools/diff_coverage.py --base main`. Keep `fail_under` out of `pyproject.toml`, keep every test under `TEST_BUDGET_SECONDS` (or mark `@pytest.mark.slow("reason")`), and delete dead code rather than masking it with coverage exclusions.
- **Pre-commit auto-fix vs real errors.** `black`, `isort`, `end-of-file-fixer`, `trailing-whitespace`, `pretty-format-json`, and `markdown-guidelines` rewrite files on the first pass — re-run until green. Fix `flake8`, `bandit`, `detect-secrets`, `no-inline-comments`, `python-file-guidelines`, `test-layout`, and `git-branch-name-guidelines` errors in source.
- **Pull requests target `main`.** Direct commits to `main` are blocked by `no-commit-to-branch`; work on a lowercase kebab-case branch.
- **Agent customization lives in `local/agents/`.** `AGENTS.md`, `CLAUDE.md`, `.github/copilot-instructions.md`, `.github/prompts/`, `.github/skills/`, `.github/agents/`, `.claude/`, `.cursor/`, and `.vscode/settings.json` are gitignored generated outputs. Edit `local/agents/` or `.pre-commit-config.yaml` and regenerate instead of editing generated files.

---

## Repo Layout
```
src/perke/
  domain/               pure entities, types, candidate selection, graph-based rankers, and plot data builders
  application/          CQRS commands, queries, Mediator, and 4 abstract external-library service interfaces
  infrastructure/       concrete Hazm, Hugging Face Hub, NLTK chunker, and Matplotlib RTL plotter services
  di.py                 Composition Root configuring inject bindings and Mediator handlers
  presentation/         backwards-compatible Extractor facades, plotting helpers, and Typer CLI (perke)
tests/units/            isolated unit tests mirroring src/perke/
tests/integration/      end-to-end Hazm, extraction, plotting, and CLI tests mirroring src/perke/
docs/                   architecture.md, testing.md, ReadTheDocs Sphinx reference, and visual assets
local/devtools/         diff_coverage.py and complexity_report.py utilities
local/precommit/        custom pre-commit hooks and agent/editor config generators
local/agents/           canonical agent instructions, permissions, commands, roles, and skills
.github/workflows/      CI and OIDC release workflows
```
