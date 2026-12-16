# dqn-lunar-lander · Development workflow

## Scope the change

1. Identify the [requirement IDs](../requirement.md), [approved decisions](../conflict.md), and relevant [risks](../risk_assetment.md).
2. Define observable behavior and acceptance cases. Use the [requirements workflow](requirement-workflow.md) if a new choice affects scope.
3. Keep optional ground takeoff and future experiments separate from the airborne baseline.

## Prepare the environment

Run `uv sync --locked` from the repository root with Python 3.12.x. Use `uv add` for runtime dependencies and `uv add --dev` for developer tools. After dependency changes refresh the runtime export and review the manifest, lockfile, and export together.

```sh
uv export --locked --no-dev --no-hashes --no-emit-project -o requirements.txt
```

## Implement and hand off

- Implement one testable behavior at a time. Keep zone selection, observations, landing checks, and reward adjustments separate. Share outcome classification across training, reporting, and video overlays.
- For model changes, compare the observation contract with the [DQN design](../algorithm.md). Save feature order and layer sizes with each checkpoint.
- For training runs, validate configuration before launch and snapshot the six effective YAML files under `experiments/<run_id>/configs/`. Record the seed, code revision, and checkpoint path.
- Add regression cases and follow [testing and validation](testing-workflow.md). Update the README with commands verified against working entry points.
- Hand a frozen checkpoint and its configuration to [evaluation](evaluation-workflow.md). Follow [general rules](general-workflow.md) for commits.
