# dqn-lunar-lander · Testing and validation workflow

Use these checks to verify software behavior against [DEV-06](../requirement.md). Measure trained policy performance separately using the [evaluation workflow](evaluation-workflow.md).

## Checks available now

Run from the repository root after [environment setup](development-workflow.md).

```sh
uv run --locked ruff check .
uv run --locked python smoke_test.py
```

The smoke test checks the original eight inputs, four actions, a PyTorch layer, and temporary PNG and MP4 output. It does not exercise the two-zone task.

## Tests to add with the implementation

| Area | Acceptance cases |
|---|---|
| Configuration | Load all six snapshots. Reject invalid types and ranges before execution. |
| Wrappers | Check flat terrain, stable assigned target, float32 shape (9,), feature order, and four actions. |
| Landing and reward | Exercise the [scoring table](../conflict.md), exact float32 limits, adjacent out-of-range values, bounce, crash, exit, and timeout. Verify a single adjustment per landing. |
| DQN | Check replay samples, terminal versus truncated targets, frozen target weights, checkpoint round trips, and incompatible feature lists. |
| Integration | Run a short seeded training cycle. Restore the model and exercise the reporting pipeline with known outcomes. Keep test data separate from reported trials. |
| Artifacts | Inspect PNG resolution, PDF output, 720p MP4 playback, aspect ratio, native frame rate, markers, and final status. |

Once the pytest suite exists, run targeted cases first, then run the suite with coverage.

```sh
uv run --locked python -m pytest --cov --cov-report=term-missing
```

Record the command, pass and failure counts, skipped cases, and coverage gaps. Treat zero collected tests as missing coverage. Reproduce failures with the same seed and rerun the affected cases after fixing them.
