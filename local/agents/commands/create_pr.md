---
description: Push the current branch and open a pull request into main
argument-hint: [optional context about the change]
---

Open a pull request from the current branch into `main`. Do not force-push, do not push directly to `main`, and do not merge the pull request yourself.

---

## 1. Preconditions
- Check the active branch with `git branch --show-current`. If it is `main`, stop and report that work belongs on a feature branch.
- Run `git status`. If there are uncommitted changes, stop and commit first (`/commit`).
- Run `gh pr list --head <current-branch> --base main` to confirm no pull request already exists. If one exists, report its URL instead of opening a duplicate.

---

## 2. Push
```sh
git push -u origin <current-branch>
```

If the push is rejected as non-fast-forward, stop and ask the user to pull or rebase rather than force-pushing.

---

## 3. Open the PR
Inspect the outgoing changes with `git log --oneline origin/main..HEAD` and `git diff origin/main...HEAD`. Write the title and body from the actual diff:
- Title: short, imperative, present-tense summary without conventional-commit prefixes.
- Body: a concise `-` bullet list describing meaningful changes and *why* when not obvious from the diff (omit the bullet list for a single small change).
- Include `Fix #<issue-number>` if the pull request closes an issue.

$ARGUMENTS

Keep the title and body free of automated-tool attribution or generated-by lines.

```sh
gh pr create --base main --head <current-branch> --title "..." --body "..."
```

---

## 4. Report
Show the created pull request URL and note that CI checks will run against the pull request. Stop without merging or requesting reviewers unless asked.
