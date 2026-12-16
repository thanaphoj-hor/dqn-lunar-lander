# dqn-lunar-lander · Development workflow

## Scope the change

1. Identify the [requirement IDs](../documents/requirement.md), [approved decisions](../documents/conflict.md), and relevant [risks](../documents/risk-assessment.md).
2. Define observable behavior and acceptance cases. Use the [requirements workflow](requirement-workflow.md) if a new choice affects scope.
3. Keep optional ground takeoff and future experiments separate from the airborne baseline.

## Prepare the environment

Run `uv sync --locked` from the repository root with Python 3.12.x. Use `uv add` for runtime dependencies and `uv add --dev` for developer tools. After dependency changes refresh the runtime export and review the manifest, lockfile, and export together.

```sh
uv export --locked --no-dev --no-hashes --no-emit-project -o requirements.txt
```

## Implement and hand off

- Implement one testable behavior at a time. Keep zone selection, observations, landing checks, and reward adjustments separate. Share outcome classification across training, reporting, and video overlays.
- For model changes, compare the observation contract with the [DQN design](../documents/algorithm.md). Save feature order and layer sizes with each checkpoint.
- For training runs, validate configuration before launch and snapshot all seven effective YAML files under `experiments/<run_id>/configs/`. Record the seed, code revision, and checkpoint path.
- Add regression cases and follow [testing and validation](testing-workflow.md). Update the README with commands verified against working entry points.
- Hand a frozen checkpoint and its configuration to [evaluation](evaluation-workflow.md). Follow [general rules](general-workflow.md) for commits.

## R02 training time and recovery

The airborne trainer, checkpoint selection, and recovery flow are implemented. Keep validation and official evaluation separate, and reserve delivery time for verified reports, video export, and rehearsal before considering EXT-B under C12.

- Measure elapsed time and throughput over the first 100 episodes. Automatically report progress, estimated time remaining, and remaining budget. Update estimates as episode lengths change.
- Save numbered checkpoints every 50 episodes. Maintain `latest.pt` for recovery and `best.pt` for the best model under a predefined validation metric using seeds disjoint from the official evaluation. Keep the final 20 evaluation episodes separate from checkpoint selection.
- At episode boundaries, save online and target weights, optimizer, replay buffer, exploration schedule, episode and step counters, random generator states, configuration, feature metadata, elapsed training time, and best-score and early-stopping state.
- On early stopping or time-budget exhaustion, save the latest state and record the reason. Resume with the remaining budget. Apply [HYP-12 through HYP-16](../documents/hyperparameters.md) and the ARC-12 selection rule.

## R03 reward diagnostics

Starting at episode 100, use the trailing 100 episodes for REP-02 rates and diagnostics. Log original return, landing adjustment, and total return separately in TensorBoard. Track the following measures alongside them.

- Safe landing rate minus target success rate, in percentage points.
- Mean absolute horizontal distance from the assigned center at the final observation, before reset. Include all episodes and label this as final distance.
- Absolute difference between left and right target success rates, in percentage points. Show both assignment counts. If either side is missing, report N/A and skip the bias warning.

Check for stalled target success, persistent gaps, and side bias. Apply the moderate HYP-18 thresholds. Emit a warning and save a report with run ID, episode range, trigger, measured values, and suggested checks of target observations, trajectories, and bonus delivery. A warning alone must not change rewards or stop training. Keep REW-01-C separate.

## R04 landing evaluator

Compute one decision per step using C02–C04 and C06. Check crash first, distinguish exits and time-limit-only endings, and require physics sleep for a landing. A bounce alone remains in progress. Share the same decision with reward, metrics, CSV, and video consumers.

Apply the landing adjustment once on the transition to a final result. Reset the guard only at episode reset. Check at runtime for repeated adjustments, success with a crash or wrong zone, and disagreement between consumers. Log run ID, episode, seed, step, target, observed state, termination flags, decision, and failed check for each inconsistency. A safe wrong-zone landing is a valid combination.

## R05 episode target

At reset, select the target once from the training RNG or the scheduled evaluation row. Store the side and center in one immutable episode record. Observation, reward, landing, video, and logging components must read that record without resampling.

At reset and every step, verify the configured observation shape (9 baseline inputs, or 10 when `relative_x` is enabled), float32 dtype, target at index 8, feature agreement, and the scheduled target when applicable. On mismatch, log run ID, episode, seed, step, component, expected and observed values. Stop the run before storing the invalid transition or reporting a result.

## R06 DQN diagnostics

Check Q-values, Bellman targets, loss, and gradients for NaN or infinity before applying an update. Measure the gradient norm before clipping. Clip finite gradients before the optimizer step. Skip invalid updates and produce a diagnostic report.

Aggregate update metrics once per episode in TensorBoard under `Training/`: Loss, Learning_Rate, Epsilon, Gradient_Norm, Mean_Q_Value, Max_Q_Value, and mean absolute TD_Error. Track Q-value distribution with percentile summaries. Mark unavailable metrics during replay warm-up.

For non-finite values or warning triggers, automatically record the run ID, seed, episode, update index, affected metric, recent values, and checkpoint reference. Use HYP-08 for global norm clipping and HYP-18 for diagnostic warnings.

## R08 run manifest

Before training, validate all seven effective YAML configurations with Pydantic and snapshot them in the run directory. Automatically produce the following files there.

- `manifest.json` records the run ID, Git commit, working tree status, random seeds, configuration paths, and references to the evaluation schedule and checkpoints as they become available.
- `environment_info.json` records Python and uv versions, installed dependency versions, OS, CPU architecture, accelerator type, and selected PyTorch device.
- `config_checksum.sha256` records a SHA-256 digest for each saved YAML file using run-relative paths.

Verify the saved files before resuming or evaluating. Compare validated effective values automatically. Permit documented mode differences such as evaluation ε = 0 and the fixed target and reset-seed schedule. Report unexpected differences by field and stop before running with mismatched settings.

## R13 ground takeoff

Apply only to optional Phase 2 under C12. Start in GROUND_START and record the initial observation height. Enter TAKING_OFF on the first qualifying step. Require both legs clear and a height gain of at least 0.10 for five consecutive steps. On interruption, clear the count and return to GROUND_START. Suppress pre-launch sleep termination and landing adjustments while keeping crashes, exits, and the normal episode limit active.

Latch AIRBORNE on the fifth qualifying step. Keep landing detection enabled during descent. Enter LANDING on contact, return to AIRBORNE on a bounce, and use the shared landing evaluator for SUCCESS or FAILURE. Preserve the airborne baseline for DEV-11.
