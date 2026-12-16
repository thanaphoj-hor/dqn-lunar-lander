# dqn-lunar-lander · Testing and validation workflow

Use these checks to verify software behavior against [DEV-06](../documents/requirement.md). Measure trained policy performance separately using the [evaluation workflow](evaluation-workflow.md).

## Checks available

Run from the repository root after [environment setup](development-workflow.md).

```sh
uv run poe check
```

`uv run poe check` runs lint, config validation, the wrapped-environment preflight, pytest, and the original smoke test. The latest verified run passed 100 tests. Three Box2D deprecation warnings originate in the dependency.

The automated training, evaluation, and reporting tests use controlled fake environments and synthetic CSV rows. They verify software contracts, not task performance. A two-episode real-environment pilot completed 241 steps and updates; its terrain frames are saved in the run's `visual_review/` directory. Generated policy video overlays still need manual inspection; official evaluation is not run by `poe check`.

## Coverage to preserve

| Area | Acceptance cases |
|---|---|
| Configuration and run data | Load and snapshot all seven configs. Reject invalid settings, reused run IDs, corrupted checksums, and incompatible restores; verify legacy six-file snapshot loading. |
| Wrappers | Check 100 reset seeds, flat geometry, target/observation agreement, float32 observation shape (9 baseline inputs or 10 with `relative_x`), and four actions. |
| Landing and reward | Exercise the [scoring table](../documents/conflict.md), exact float32 limits, bounce, crash priority, exit, timeout, and once-only adjustment. |
| DQN and training | Check ring-buffer restore, terminal versus truncated targets, finite updates, greedy validation isolation, checkpoint recovery, time limits, and diagnostic warnings. |
| Evaluation and reports | Check fixed schedule balance/disjointness, frozen policy outputs, independent counts and rates, return reconciliation, and report blocking. |
| Artifacts | Decode H.264 1280 × 720 fixture clips through the last frame; verify native FPS. Generate 300 DPI PNG, PDF, Markdown, and JSON exports. Manually inspect representative real renders before presentation. |

Use `uv run poe lint`, `uv run poe test`, or `uv run poe smoke` for individual tasks. Check the timestamped task files in `logs/` for output and exit codes. The current pytest suite checks task logging, YAML schemas, cross-file constraints, CLI errors, and snapshot restoration. Run `uv run poe config` for configuration validation alone. For coverage run the following command.

```sh
uv run poe test --cov --cov-report=term-missing
```

Record the command, pass and failure counts, skipped cases, and coverage gaps. Treat zero collected tests as missing coverage. Reproduce failures with the same seed and rerun the affected cases after fixing them.

## R01 terrain validation

The flat terrain and marker checks are implemented. The integration test checks 100 distinct reset seeds and rendered pixels for both target assignments. Before training, preserve the seed list, detailed results, and representative frames, then visually inspect both assignments.

1. Inspect the collision edges across the entire interval [−0.45, 0.45], including the center. Check for gaps, slopes, and enough flat surface beyond each outer boundary for both landing legs.
2. Check the two zone intervals against LDG-03. Compare rendered markers and the assigned highlight with the projected physics coordinates. Verify that the center has no misleading target flags.
3. Visually inspect representative frames for both target assignments. Save the seed list, results, and example frames.
4. Block training on any failure. Report the seed, expected and observed values, and failing frame where relevant. Fix the cause and rerun the full check before training. Reassess R01 only after all 100 seeds and the visual review pass.

## R02 checkpoint recovery

Use a short deterministic run with a reduced checkpoint interval for testing. Compare a resumed run with an uninterrupted control at the same step. Check both networks, optimizer, replay sampling, exploration, random states, counters, and remaining budget. Confirm that a worse model cannot overwrite the best checkpoint. Trigger early stopping and budget exhaustion separately and verify the saved state and stop reason. Check the production settings for a 100-episode benchmark and 50-episode checkpoint interval.

## R03 diagnostic checks

Use synthetic logs to verify that 90 safe landings and 30 target successes in 100 episodes yield a 60 percentage point gap. Check that missing-side windows produce N/A, final distance uses the pre-reset observation, and no rolling alert fires before episode 100. Test improving and stalled runs against configured thresholds. Verify warnings and reports leave rewards and training control unchanged.

## R04 landing regression tests

Automate the [scoring cases](../documents/conflict.md) for both target sides. Cover float32 boundaries, bounce then crash, simultaneous crash and sleep, exit, timeout alone, and unsafe wrong-zone stops. In integration tests, compare reward, metrics, CSV, and video status against expected decisions. Process a terminal event twice to verify only one adjustment and one result row. Reset and verify the next episode can score. Inject an inconsistent decision and check its diagnostic log. Run these cases before training and after changes to landing or reward logic.

## R05 target synchronization

Verify repeatable training assignments with the same seed sequence. In a separate test, replay all 20 scheduled target and reset-seed pairs twice using identical actions. Compare both runs against the schedule at reset and every step, including the last observation. Confirm all consumers agree. Keep these test runs out of evaluation results.

Inject an incorrect target in one wrapper and verify the run stops with diagnostic details before the transition reaches replay or the results CSV.

## R06 DQN checks

- Use hand-calculated minibatches to check selected action values and Bellman targets. Terminal transitions use reward alone. Time-limit truncations alone bootstrap from the final observation.
- Check replay insertion, capacity, sampling, and alignment of actions, rewards, next observations, and termination flags.
- Verify finite gradients and the clipping limit. Inject NaN and infinity to confirm invalid updates cannot change weights and generate diagnostic reports.
- Run a short seeded training test beyond replay warm-up. Verify online weights change and target weights stay fixed between scheduled copies. Inspect TensorBoard metrics. A short run does not establish convergence.
- Compare Q-values on fixed inputs before and after checkpoint restoration. Check that damaged checkpoints and incompatible feature metadata are rejected.

## R07 recording checks

Test both valid splits (3 left and 2 right, or the reverse), a missing side, a duplicate ID, a corrupt MP4, and exhaustion of the demo attempt limit. Verify that invalid clips never count, backups remain readable, the summary matches the metadata, and extra recordings leave the original evaluation CSV and metrics unchanged.

## R08 clean environment test

Recreate the recorded revision in an isolated environment with Python 3.12 and `uv sync --locked`. Flag uncommitted source changes that the revision cannot reproduce. Compare installed versions with the saved environment information. Verify all seven checksums for new runs, load the YAML safely, and validate the schemas. Also verify compatibility with legacy six-file snapshots.

Test an unchanged snapshot, a missing file, a modified file, and a valid evaluation override. Verify that changes to zone width, landing thresholds, reward, or observation features are rejected even when schema-valid. Confirm the saved seed schedule restores the assigned targets. Report hardware differences separately from configuration mismatches. Matching metadata does not guarantee identical numerical results.

## R10 metric tests

Use synthetic records with known answers to test each formula. Verify no rolling values at episode 99, the first 100-episode window at 100, and removal of episode 1 at 101. Confirm a missing side yields N/A. Include a safe wrong-zone landing and an unsafe wrong-zone stop to test overlapping flags and exclusive outcomes.

Verify each evaluation heatmap row totals ten and the correct-side cells match the success count. Inject a wrong denominator, a duplicated episode, and a CSV versus TensorBoard discrepancy separately. Each must produce diagnostics and block final report generation.

## R11 export checks

Export a sample before recording the full set. Confirm the MP4 uses H.264 at 1280 × 720 and matches the environment’s native frame rate. Preserve the scene aspect ratio without cropping either zone. Inspect the target highlight, episode ID, assigned side, running reward, and final status for readability and overlap with the lander.

Open the 300 DPI PNG and PDF versions of a sample plot. Verify legible labels, complete axes, and matching data. Apply the existing R07 full-decode check to candidate clips.

## R12 documentation checks

Automatically compare run IDs, checkpoint metadata, effective hyperparameters, and evaluation results across generated Markdown, presentation JSON, and their sources. Check figure paths and verify displayed rounding against raw values. Test mismatched run IDs, altered metrics, and missing sources. Flag discrepancies before publishing. Manually check README commands, slide labels, and the DQN explanation against the implemented model.

## R13 takeoff tests

For Phase 2, automate stationary sleep, sliding into a zone, one-leg contact, and four qualifying steps interrupted by contact or insufficient height. None may qualify as takeoff. Confirm the fifth consecutive qualifying step at a gain of 0.10 enables landing checks. Test descent, bounce, successful landing, pre-launch crash, and episode reset. Verify airborne baseline behavior remains unchanged.
