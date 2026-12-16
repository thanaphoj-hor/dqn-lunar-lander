# dqn-lunar-lander · Agent handoff

**Project handoff · Airborne baseline implementation and historical evaluation**

## Current state

- The airborne environment, reward package, DQN/replay, configuration snapshots, training and recovery, validation, frozen evaluation, video recording, metrics verification, reporting, and CLI are implemented.
- The documented historical baseline completed 3,000 episodes and 922,005 training steps. Its official 20-case evaluation recorded 1 target success (1/10 left, 0/10 right); it is evidence from one small evaluation, not a general performance claim.
- Historical run artifacts, including the checkpoint, CSVs, and real policy videos, are not included in this checkout. Do not claim those outputs can be reproduced locally without restoring or rerunning the experiment.
- `target_relative` shaping and optional `relative_x` observation input are implemented but need controlled performance comparisons. Ground takeoff is unsupported and optional.
- Check current Git status before editing or staging. Keep generated run artifacts out of routine source commits and preserve unrelated local changes.

## Commands

```sh
uv sync --locked
uv run poe check
uv run poe train --max-episodes 100
uv run poe train --resume experiments/your-run-id
uv run poe evaluate --run-dir experiments/your-run-id --record-videos
uv run poe record --run-dir experiments/your-run-id
uv run poe report --run-dir experiments/your-run-id
```

Use the seven YAML files and the saved run snapshot as the source of truth. A short run still needs test settings that reduce warm-up/update intervals if it must exercise actual learning. Never run the official schedule before a checkpoint is frozen.

## Implementation notes

- The environment exposes nine baseline float32 observations, or ten with `relative_x`, and four discrete actions. Training targets are sampled once from independent RNG streams; validation/evaluation/demo resets require immutable scheduled cases. GROUND remains disabled.
- Landing rules are centralized; timeout-only termination is not success, crash takes priority, and reward adjustment is applied once.
- DQN architecture is 9 → 128 → 128 → 4. Replay stores terminal and truncated flags separately; Bellman targets bootstrap on truncation.
- Validation uses a fixed balanced schedule with seeds disjoint from the persisted official schedule. Validation is greedy and does not advance exploration RNG, replay, optimizer, or training environment.
- Training writes episode/rolling CSV, TensorBoard, warnings/errors JSONL, and atomic latest/best/numbered checkpoints. Resume verifies the run configuration and restores model, optimizer, replay, environment RNGs, schedules, monitor history, patience, and elapsed time.
- Official results are written once to `evaluation/results.csv`. Demos are stored separately and never enter evaluation metrics. Reporting independently verifies result rows and rolling training rates before exporting plots and reports.
- Keep checkpoints, logs, experiment artifacts, and recordings out of routine source commits.

## Next steps

1. Restore the historical run artifacts if available, or rerun the documented baseline with a preserved configuration snapshot.
2. Compare the baseline against `target_relative`, `relative_x`, and their combination with matched budgets, validation schedules, and held-out cases.
3. Review real policy clips, verify reports from saved run artifacts, and rehearse before presenting.
4. Consider ground takeoff only after the airborne comparisons meet the project's planning criteria.
