---
description: Lint the repository to a clean pass, then commit changed files with a plain imperative commit message
argument-hint: [optional context about the change]
---

Run the full commit workflow for this repository. Do not skip steps, do not use `git commit --no-verify` or `--no-gpg-sign`, and do not amend an existing commit.

---

## 1. Lint the Whole Codebase to a Clean Pass
Call `pre-commit` directly by path from the virtual environment — never run `source .venv/bin/activate`:

```sh
.venv/bin/pre-commit run --all-files
```

Several hooks auto-fix files in place and exit non-zero on the pass that rewrote them:
- `end-of-file-fixer`, `trailing-whitespace` — whitespace and trailing newline cleanup
- `pretty-format-json` — JSON formatting (`--autofix`, `--no-sort-keys`)
- `black` — Python formatting (`--preview --enable-unstable-feature=string_processing`)
- `isort` — import sorting (`--profile=black`, `--project=perke`)
- `markdown-guidelines` (`local/precommit/check_markdown_guidelines.py --fix`) — Markdown conventions from `CONTRIBUTING.md`

Re-run `.venv/bin/pre-commit run --all-files` after any auto-fix pass until it exits 0.

Other hooks report real source issues that must be fixed rather than rerun past:
- `check-yaml`, `check-toml`, `check-json` — malformed configuration files
- `flake8` (`flake8-docstrings`, `flake8-annotations`) — PEP 484 annotations, Google-style docstrings (`<= 79` chars), and style rules
- `bandit` — security checks across non-test code (`--severity-level=all --confidence-level=all`)
- `detect-secrets` — potential committed secrets; inspect carefully before adding any allowlist pragma on clearly synthetic test literals
- `no-inline-comments` — move inline comments onto their own line above the code
- `python-file-guidelines` — repository Python rules (no shebangs, no empty `__init__.py`, no `from __future__ import annotations`, Typer for CLIs, `pathlib`, `os.getenv`, absolute imports, built-in generics, lazy logging)
- `test-layout` — `tests/units/` and `tests/integration/` must mirror `src/perke/`
- `git-branch-name-guidelines` — active branch name must be lowercase kebab-case

Run tests with coverage as well before staging:

```sh
.venv/bin/pytest --cov --cov-report=term-missing
```

The `git-commit-message-guidelines` hook runs at the `commit-msg` stage and rejects past-tense or third-person subject openers.

---

## 2. Review What Changed
Run `git status` and `git diff` to inspect every modified and untracked file, including auto-fixed files. Verify that no secrets, credentials, or untracked temporary files are staged.

---

## 3. Stage and Commit
Stage the intended files explicitly (or use `git add -A` only after verifying `git status`).

Write the commit message from the staged diff following `CONTRIBUTING.md`:
- First line: concise, imperative, **present-tense** summary without conventional-commit prefixes (`feat:`, `fix:`, etc.).
- Add a blank line and `-` bullets only when the commit covers multiple distinct changes.
- Keep single-purpose commits to the summary line alone.

$ARGUMENTS

Never include tool attribution, generated-by notices, or extra trailers in the commit message.

Do not push. Stop after committing and display `git log -1` and `git status`.
