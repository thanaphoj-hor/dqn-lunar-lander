# Future work

This list separates features that are already implemented from work that still
needs implementation or performance evidence. A configurable mode is not
evidence that it improves the policy.

## Next experiments

1. **Compare the target-aware options.** Train baseline, `target_relative`
   shaping, `relative_x`, and the combined configuration with matched budgets,
   validation schedules, and held-out evaluation cases. These options are
   implemented, but this repository does not include comparable experiment
   artifacts for them.
2. **Measure seed sensitivity.** Repeat the selected configuration across at
   least three independent training seeds and use a larger separate evaluation
   set. Report per-side results and uncertainty; keep the course-required
   20-case evaluation distinct.
3. **Reproduce and preserve evidence.** The documented historical baseline
   completed 3,000 episodes and its 20-case evaluation scored 1/20 target
   successes. Recover its run artifacts if available or rerun it, then retain
   the run snapshot, checkpoint, CSVs, reports, and inspected real policy
   videos together.

## Implemented options to evaluate

- **Ground takeoff (EXT-B):** implemented as an isolated, opt-in mode through
  `--extra_b`, with configurable spawn, takeoff threshold, consecutive-step
  requirement, progress observation, pre-takeoff sleep reward, one-time
  takeoff bonus, new-high altitude reward, center-height bonus, and per-step
  stationary-ground penalty. Validate across matched runs before claiming a
  benefit.
- **Double DQN:** implemented as a `dqn.algorithm` option. Compare it against
  standard DQN with matched seeds, budgets, and evaluation cases.

## Optional implementation work

- **Observation study:** test adding `target_y`; the existing `relative_x`
  feature is already implemented, so evaluate it rather than reimplementing it.
- **Landing and reward ablations:** compare alternate tilt/velocity thresholds,
  impact-speed crash detection, the separate unsafe-plus-wrong-zone penalty,
  and other explicitly configured shaping potentials.
- **Algorithm ablations:** implement and evaluate a dueling network and a
  256-by-256 hidden-layer model one change at a time.
- **Optional course tasks:** implement and evaluate the full 360-degree flip
  (EXT-A) and the elevated central launch platform.
- **Presentation tooling:** consider an optional telemetry overlay with
  position, velocity, angle, action, and step count; verify it against real
  policy recordings.

## Delivery checks

- Confirm the selected results and videos are present and reproducible from
  their saved run configuration before presenting.
- Rehearse the presentation and keep measured results, hypotheses, and future
  work clearly separated.
