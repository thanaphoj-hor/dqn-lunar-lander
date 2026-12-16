# dqn-lunar-lander · Agent handoff

**Snapshot 16 December 2026 · Branch `feat/baseline-implementation` · Presentation 18 December 2026**

Reply to the user in Thai. The user authorized continuing the Codex implementation on `feat/baseline-implementation` and pushing when it is finished. Work is currently uncommitted; do not commit or push until implementation and verification are complete.

## Current state

- Repository: `thanaphoj-hor/dqn-lunar-lander`; last verified remote base was `36cbed7` on `main`. The local feature branch was created from that base.
- T01–T17 code is implemented in the current worktree: environment/wrappers, DQN and replay, run manifests and recovery, training/validation, frozen evaluation, H.264 recording and demo selection, independent metrics checks, and report exports.
- `uv run poe check` passes: lint, six-config validation, wrapped-environment preflight, 100 tests, and smoke test. Box2D emits three upstream deprecation warnings.
- A real two-episode LunarLander pilot completed 241 environment steps and DQN updates in run `pilot-20261216-01`. The pilot used reduced warm-up/update intervals and is not a baseline performance result.
- Manually inspected both target-zone reset frames; saved them under `experiments/pilot-20261216-01/visual_review/`. Video encoding is covered by fixture tests, but no real policy clip has been reviewed.
- No official evaluation, presentation video, or measured baseline performance exists. Do not treat the pilot or fixture videos as policy evidence.
- P5 (T18–T20) requires a real pilot, frozen best checkpoint, official 20-case evaluation, verified clips/reports, and rehearsal. P6 (ground takeoff) is optional and remains out of scope until P5 is complete.
- Changes are uncommitted. No run artifacts have been created under `experiments/`.

## Commands

```sh
uv sync --locked
uv run poe check
uv run python -m dqn_lunar_lander.training --max-episodes 100
uv run python -m dqn_lunar_lander.training --resume experiments/<run-id>
uv run python -m dqn_lunar_lander.evaluation --run-dir experiments/<run-id> --record-videos
uv run python -m dqn_lunar_lander.evaluation.record --run-dir experiments/<run-id>
uv run python -m dqn_lunar_lander.reporting --run-dir experiments/<run-id>
```

Use the approved six YAML files as the source of truth. A short run still needs test settings that reduce warm-up/update intervals if it must exercise actual learning. Never run the official schedule before a checkpoint is frozen.

## Implementation notes

- The environment exposes nine float32 observations and four discrete actions. Training targets are sampled once from independent named RNG streams; validation/evaluation/demo resets require immutable scheduled cases. GROUND remains disabled.
- Landing rules are centralized; timeout-only termination is not success, crash takes priority, and reward adjustment is applied once.
- DQN architecture is 9 → 128 → 128 → 4. Replay stores terminal and truncated flags separately; Bellman targets bootstrap on truncation.
- Validation uses a fixed balanced schedule with seeds disjoint from the persisted official schedule. Validation is greedy and does not advance exploration RNG, replay, optimizer, or training environment.
- Training writes episode/rolling CSV, TensorBoard, warnings/errors JSONL, and atomic latest/best/numbered checkpoints. Resume verifies the run configuration and restores model, optimizer, replay, environment RNGs, schedules, monitor history, patience, and elapsed time.
- Official results are written once to `evaluation/results.csv`. Demos are stored separately and never enter evaluation metrics. Reporting independently verifies result rows and rolling training rates before exporting plots and reports.
- Keep checkpoints, logs, experiment artifacts, and recordings out of routine source commits.

## Next steps

1. Review the current diff and inspect at least one real environment render and one generated MP4 for correct markers, legibility, target highlight, and outcome overlay.
2. Prepare a separate short pilot config that reaches a DQN update quickly. Run it through a fresh-process resume and report generation; retain it separately from the approved official run.
3. If all checks pass and time permits, run the approved airborne training budget, review the validation-selected checkpoint, and freeze it before official evaluation.
4. Run the fixed official schedule once, fill the clip quota with the same frozen policy if needed, verify the reports, then update README/presentation with measured results only.
5. Commit and push `feat/baseline-implementation` after the requested implementation is complete, using Conventional Commits and the required Copilot co-author trailer. Preserve strict SSH host-key checking; the original machine had alias `ntnu-git` over port 443.
