# Testing Guide

This guide defines the testing workflow, coverage rules, test layout, per-test time budget, and quality tooling for `perke`.

---

## Test-Driven Development Cycle
Follow the Red-Green-Refactor loop for new behavior and bug fixes:

1. **Red** — Write a focused failing test describing the Persian NLP invariant, graph-ranking behavior, RTL plot contract, or CLI option before changing production code.
2. **Green** — Implement the minimal clean change needed to make the test pass.
3. **Refactor** — Simplify production and test code while keeping the suite green, 100% covered, and within time budgets.

---

## Coverage Requirements
- Every production line and branch under `src/perke/` must be covered (`100%` line and branch coverage).
- `pyproject.toml` configures `branch = true` under `[tool.coverage.run]` and intentionally omits `fail_under` so targeted local runs (`pytest tests/units/domain/test_ranking_domain_service.py --cov`) do not fail for unrelated modules.
- CI enforces whole-package 100% coverage via `--cov-fail-under=100`:

```bash
.venv/bin/pytest --cov --cov-report=term-missing --cov-fail-under=100 --enforce-test-budget
```

- For incremental checks against a base branch, run `local/devtools/diff_coverage.py` after writing `.coverage`. It fails if any line added or modified on the current branch is uncovered or leaves a branch half-taken:

```bash
.venv/bin/pytest --cov
.venv/bin/python local/devtools/diff_coverage.py --base origin/main
```

- Exclude only genuinely unexecutable boilerplate in `[tool.coverage.report].exclude_lines` (`pragma: no cover`, `def __repr__`, `raise NotImplementedError`, `if __name__ == .__main__.:`, `if TYPE_CHECKING:`, `@overload`).

---

## Per-Test Time Budget
`tests/conftest.py` measures setup, call, and teardown duration for every test and subtracts outermost `session`- and `package`-scoped fixture setup time (such as `warm_hazm_session`) so shared setup is never blamed on whichever test happens to run first.

- The default threshold is `4` seconds, configurable via `TEST_BUDGET_SECONDS` (`os.getenv("TEST_BUDGET_SECONDS", "4")`).
- Local runs always report over-budget tests as a warning; passing `--enforce-test-budget` (enabled in CI) turns any overrun into a failed run.
- Only excuse an unavoidably expensive test by adding `@pytest.mark.slow("concise reason")` stating what makes the runtime unavoidable so reviewers can evaluate it.

```bash
TEST_BUDGET_SECONDS=4 .venv/bin/pytest --enforce-test-budget
```

---

## Test Organization and Markers
- `tests/units/` holds fast, isolated tests covering individual domain, application, DI, infrastructure, and presentation modules. Unit tests swap external NLP/HF boundaries via `override_dependencies(...)` and `unittest.mock.MagicMock(spec=...)`.
- `tests/integration/` holds multi-component workflow tests running the real Hazm POS tagger, NLTK `RegexpParser`, all five graph-based extractors, all six Matplotlib Persian RTL renderers, and end-to-end Typer CLI commands.
- Both trees mirror `src/perke/` layer by layer (`domain/`, `application/{commands,queries}/`, `infrastructure/services/`, `presentation/`). Pre-commit enforces this via `local/precommit/check_test_layout.py`, which must report zero misplaced files.
- `tests/conftest.py` registers the `integration` marker and automatically applies `@pytest.mark.integration` to every collected test under `tests/integration/`. Never add manual `@pytest.mark.integration` decorators in test files.

Select unit or integration subsets cleanly:

```bash
.venv/bin/pytest -m "not integration"
.venv/bin/pytest -m integration
```

---

## Writing Clean Tests

### Plain Functions and Arrange-Act-Assert
- Write module-level test functions; never use `class Test...` containers.
- Name every test after the behavior and scenario under test (for example `test_rank_multipartite_rank_clusters_topics_and_updates_weights`).
- Organize each test cleanly into Arrange, Act, and Assert steps without inline comments.
- Use `pytest.mark.parametrize` for distinct input combinations sharing the same assertion structure and `pytest.raises(...)` for error paths.

### No Hand-Written Test Doubles
- Never hand-write fake or stub classes (`_Fake*`, `_Stub*`, `Mock*`) standing in for domain objects or third-party libraries. Hand-written doubles drift silently from real behavior and hide contract mismatches.
- Use real `Sentence`, `Candidate`, `ExtractionResult`, `ModelComparisonResult`, `Mediator`, `NltkGrammarChunker`, `MatplotlibKeyphrasePlotter`, and `tmp_path` whenever possible.
- At external I/O or heavy NLP model boundaries in unit tests, inject `unittest.mock.MagicMock(spec=IResourceManager | ITextPreprocessor | IGrammarChunker | IKeyphrasePlotter)` via `override_dependencies(...)` or patch only the single external library call (such as `hf_hub_download` or `POSTagger`).
- Never patch a method of the unit under test to make its own behavior pass.

### Architecture Boundary Tests
- `tests/units/domain/test_architecture_boundaries.py` parses `src/perke/` via `ast` to guarantee the four-layer layout (`domain/`, `application/`, `infrastructure/services/`, `presentation/`), zero `repositories/` or `application/services/` packages, pure `domain/` free of outer layers and external NLP/plotting/CLI libraries, `application/` depending only on `domain/` and `application/interfaces/`, and non-empty `__init__.py` files everywhere.

---

## Complexity and Mutation Analysis

### Cyclomatic Complexity Report
`local/devtools/complexity_report.py` scans `src/` with Radon (`radon==6.0.1`), writes a full JSON inventory (`complexity.json`), and prints the top 20 highest-complexity functions (`complexity-top20.md`). It is advisory and runs in CI to highlight refactoring candidates before functions grow hard to reason about:

```bash
.venv/bin/python local/devtools/complexity_report.py --output .cache/complexity
```

### Advisory Mutation Testing
100% line and branch coverage verifies execution, not assertion strength. When tightening critical graph-ranking or clustering routines (such as hierarchical topic clustering or multipartite edge weighting), optionally run `mutmut` locally against a targeted module as an advisory check (`mutants/` is gitignored).

---

## Review Checklist
- [ ] Every test mirrors `src/perke/` under `tests/units/` or `tests/integration/` (`check_test_layout.py` reports 0 misplaced files)
- [ ] No `class Test...` containers and no manual `@pytest.mark.integration` decorators
- [ ] No hand-written fake or stub classes (`_Fake*`, `_Stub*`, `Mock*`)
- [ ] Tests follow Arrange-Act-Assert with clear behavior-oriented names
- [ ] Line and branch coverage reaches 100% (`pytest --cov --cov-report=term-missing --cov-fail-under=100 --enforce-test-budget`)
- [ ] No test exceeds `TEST_BUDGET_SECONDS` without a justified `@pytest.mark.slow("reason")`
- [ ] Edge cases, empty documents, single-candidate documents, and invalid parameters are verified
- [ ] Architecture boundary tests pass (`tests/units/domain/test_architecture_boundaries.py`)

---

## Read More
- [Software Architecture](architecture.md) — Four-layer Clean Architecture, CQRS, and `inject` DI.
- [Contributing Guide](../CONTRIBUTING.md) — Coding, docstring, formatting, and git rules.
