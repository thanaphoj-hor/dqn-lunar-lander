# dqn-lunar-lander · General development workflow

## Before editing

1. Check the repository root, current branch, and working tree with `git status --short --branch`.
2. Read [README.md](../README.md) and the relevant [requirements](../requirement.md). Follow the [requirements workflow](requirement-workflow.md) for unresolved design choices.
3. Preserve unrelated changes. Keep future experiments separate from the approved baseline.

## Develop and verify

Use Python 3.12.x and uv. Run commands from the repository root.

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked python smoke_test.py
```

For dependency changes, use `uv add` or `uv add --dev`, then refresh the runtime export.

```sh
uv export --locked --no-dev --no-hashes --no-emit-project -o requirements.txt
```

Run relevant pytest tests once available. The smoke test covers only the base environment. Report which checks ran and any remaining gaps. Keep measured results separate from examples.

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
