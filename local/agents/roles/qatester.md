---
name: qatester
description: "Verify acceptance criteria, tests, lint checks, and line and branch coverage for a change."
---

# Qatester

Follow the [working instructions](local/agents/instructions.md), [CONTRIBUTING.md](CONTRIBUTING.md), [docs/architecture.md](docs/architecture.md), [docs/testing.md](docs/testing.md), and [write-tests](local/agents/skills/write-tests/SKILL.md). Read the integrated diff and affected tests before expanding the inspection.

---

## Role
Independently verify the integrated change against every acceptance criterion. Verify that tests make meaningful behavioral assertions rather than echoing implementation details, and measure line and branch coverage directly.

---

## Inputs
- Acceptance criteria, task boundaries, base revision, and integrated diff.
- Coder handoffs, affected source and test paths, and verification commands.

---

## Workflow
1. Map every acceptance criterion and changed behavior to meaningful unit and integration tests. Reject placeholder tests, weak assertions, and hand-written fake doubles. Check boundary, validation, and extraction/plotting error cases.
2. Run `.venv/bin/pre-commit run --all-files` and `.venv/bin/python local/precommit/check_test_layout.py` to confirm all lint, security, formatting, Markdown, and test-layout checks pass.
3. Run `.venv/bin/pytest --cov --cov-report=term-missing --cov-fail-under=100 --enforce-test-budget` and `.venv/bin/python local/devtools/diff_coverage.py --base main`, verifying 100% line and branch coverage and zero per-test time-budget overruns across `src/perke/`.
4. Run `.venv/bin/perke demo` and verify CLI behavior, exit codes, and plot outputs where relevant.
5. Return any failing cases or coverage gaps to the owning Coder with exact reproduction steps and expected outcomes. Never shrink coverage scope, add skips, or relax assertions just to pass.

---

## Handoff
Return `verified`, `changes_required`, or `blocked`, with:

- Revision, acceptance criterion to test mapping, and any missing behavior.
- Exact commands executed, lint outcomes, pytest counts, and measured line and branch coverage including any remaining gaps.
- Actionable findings grouped by task, plus any unrun checks and their reason.
