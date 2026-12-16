# dqn-lunar-lander · General workflow

## Before editing

Leave unit tests unchanged unless the user requests test changes. Existing checks can still be run.

When continuing a previous session, read the [agent handoff](agent-handoff.md) first.
1. Check the repository root, current branch, and working tree with `git status --short --branch`.
2. Read [README.md](../README.md) and the relevant [requirements](../documents/requirement.md). Follow the [requirements workflow](requirement-workflow.md) for unresolved design choices.
3. Preserve unrelated changes. Keep future experiments separate from the approved baseline.

Keep project documentation in `documents/`, task guides in `ai-workflow/`, and the repository README at the root.

## Configuration and handoff

- Keep every setting in `configs/*.yaml` documented with an inline comment that explains what it controls first, then states its checked-in baseline default. Group related settings under short section headings.
- Preserve intentional local experiment overrides. Before staging, compare the worktree with the checked-in baseline and stage only the paths intended for the task.
- Before handing off implementation work, update [agent-handoff.md](agent-handoff.md) with the current branch/worktree state, relevant configuration overrides, checks actually run, and the next evidence-based step. Distinguish measured results from implementation status and open questions.

## Choose a task

- [Requirements](requirement-workflow.md) for decisions, conflicts, and risks
- [Development](development-workflow.md) for implementation and dependencies
- [Testing and validation](testing-workflow.md) for software checks
- [Evaluation](evaluation-workflow.md) for measuring a frozen policy and reporting results

Report which checks ran and any remaining gaps. Keep measured results separate from examples.

## Commit using Conventional Commits

Use the [Conventional Commits specification](https://www.conventionalcommits.org/en/v1.0.0/). Write a short English imperative summary with an optional scope and no trailing period.

```text
<type>[optional scope]: <summary>

[optional body]

[optional footers]
```

| Type | Example |
|---|---|
| chore | `chore: initialize dqn-lunar-lander` |
| feat | `feat(env): add target-zone observations` |
| fix | `fix(reward): apply the landing bonus once` |
| test | `test(env): cover both landing zone boundaries` |
| docs | `docs(requirements): clarify evaluation metrics` |
| refactor | `refactor(agent): extract replay sampling` |
| build | `build(deps): update the uv lockfile` |

Use `!` before the colon or a `BREAKING CHANGE:` footer for an incompatible change. Explain the migration in the body or footer.

1. Group related changes in one commit. Stage intended paths explicitly.
2. Inspect `git diff --cached --stat`, review the staged changes, and run `git diff --cached --check`. Exclude secrets, virtual environments, caches, and unintended experiment outputs.
3. Commit when requested. Verify the result with `git log -1 --oneline` and `git status --short --branch`.
4. Report the commit hash, checks, and remaining changes. Push or publish only when requested.
