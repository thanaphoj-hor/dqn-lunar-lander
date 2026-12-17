# Code review and performance analysis

## Review of c2ab3f1 · 17 December 2026

Scope covers the eight commits after `786e997` on `feat/baseline-implementation`. The branch matched its upstream after a fast-forward-only pull. The review used saved experiment snapshots and action histories on the development machine. These files are ignored by Git. No weights, configuration, tests or official results were changed.

**Decision:** Fix Extra B altitude rewards and leg contacts before spending another training budget on ground starts. The completed run `a-ddqn-precision-extra-b-04` had **zero safe landings in 1,500 training episodes** and a best validation score of **0/20**. Its final 100 training episodes averaged **+13,930.49** return and 1,452.96 steps. Return alone rewards a behavior that fails the task.

### P0 · The ground-start reward keeps paying for ascent above the goal

[Height progress](../src/dqn_lunar_lander/env/extra_b/takeoff.py#L44) pays for new maximum observation height within the center corridor, including after takeoff. [Reward composition](../src/dqn_lunar_lander/env/extra_b/reward.py#L24) multiplies that progress by 200. The [altitude charge](../configs/extra_b.yaml#L22) is only one point per high-altitude step. There is no cap at the center-height milestone. The progress value uses normalized observation y, while the milestone uses a separate map-height ratio. They have different origins and scales.

Replayed the final three recorded action sequences from run 04 in the wrapped test environment. All ended at the 1,500-step time limit. Values are rounded. The ascent column is only one component of shaping.

| Training EP | Peak observation y | Base return | Ascent reward | High-altitude charges | Total return |
|---:|---:|---:|---:|---:|---:|
| 1498 | 230.40 | −23,887.20 | +40,999.51 | 1,422 | +15,747.31 |
| 1499 | 173.39 | −18,365.94 | +20,075.61 | 0 | +1,706.67 |
| 1500 | 184.25 | −19,495.86 | +36,853.19 | 1,428 | +15,986.33 |

Bound cumulative ascent credit using one coordinate system. Stop granting it once the milestone is reached, including on an overshooting step. Keep descent, fuel and landing incentives intact. Verify that a scripted indefinite climb earns less than a valid takeoff and landing, and that repeated ascents never replenish credit. Record progress, altitude penalties and actual takeoff counts separately.

### P1 · A synthetic ground contact can persist in flight

[Ground placement](../src/dqn_lunar_lander/env/extra_b/takeoff.py#L219) sets both leg flags to true. A leg that never establishes a real contact may never receive a corresponding end-contact event. [Takeoff confirmation](../src/dqn_lunar_lander/env/extra_b/takeoff.py#L55) requires both flags to clear, and the high-altitude penalty depends on that confirmation.

In run 04 EP 1499, the final right leg was at world y = 1160.07 with **zero touching contacts**. Its flag was still true, observation contacts were [0, 1] and the airborne flag was false. The stale signal is reproduced. The exact contact event sequence responsible is still unverified.

Synchronize each flag with physical terrain contacts after ground placement and during the initial transition. Check the observation and takeoff tracker against Box2D on both immediate thrust and idle starts. Verify that high-altitude protection cannot be bypassed by a stale flag.

### P1 · Precision scores the launch instead of the return touchdown

[LandingWrapper](../src/dqn_lunar_lander/env/wrappers.py#L32) locks the first contact of the episode. [Precision scoring](../src/dqn_lunar_lander/env/reward/precision.py#L19) uses that x and simultaneity even for ground starts. In run `a-ddqn-precision-extra-b-01`, all four target successes (EP 363, 364, 365, 451) latched the start at step 1 near x = 0. First post-takeoff contacts occurred at steps 161, 284, 69 and 930 respectively. All received −50. Their actual touchdown positions also missed the precision band, so this does **not** prove four lost bonuses. The incorrect stored event prevents a qualifying return from earning its bonus under the same launch conditions.

Arm the first-contact tracker after confirmed takeoff for Extra B. Preserve the airborne baseline and retain the first post-takeoff contact across bounces. Check a simultaneous centered return, an asymmetric return and a bounce.

### P1 · Resume can double-count episodes after an interruption

[Training logs](../src/dqn_lunar_lander/training/logs.py#L47) read cumulative return from every CSV row. [Resume](../src/dqn_lunar_lander/training/trainer.py#L170) restores the older checkpoint counters without reconciling later log entries. CSV appends and the SQLite history's unique training episode key can then disagree.

| Extra B run suffix | CSV last episode | latest.pt | Uncheckpointed rows |
|---|---:|---:|---:|
| DDQN 01 | 1,079 | 1,050 | 29 |
| DDQN 02 | 1,189 | 1,150 | 39 |
| DDQN 03 | 1,376 | 1,350 | 26 |
| DQN 01 | 108 | 100 | 8 |
| DQN 02 | 2,282 | 2,250 | 32 |

No duplicate episode numbers were present at review time. Before resuming, detect mismatches and preserve the original data. Reconcile a working copy of CSV, SQLite and TensorBoard to one checkpoint boundary before appending. Check for one row per episode and agreement between cumulative reward and the retained CSV sum.

### P2 · Paired diagnostics conflate optional features

[Behavior probe](../src/dqn_lunar_lander/behavior.py#L87) assumes the tenth input is relative displacement. For a 10-input ground start, the probe changed takeoff progress from 0 to −0.3 and +0.3. With 11 inputs, the right-target copy retained the left displacement of −0.3 at x = 0. Only the counterfactual Q and action comparisons are affected. The rollout selects actions from the original observation.

Use [feature_names](../src/dqn_lunar_lander/config/validator.py#L57) to find relative_x when present. Preserve takeoff progress and all physical features. Verify all combinations of relative displacement and progress before interpreting action-flip rates.

### P2 · Default training budget and test disagree

[training.yaml](../configs/training.yaml#L5) sets 1,500 episodes, while its comment and [the approved-settings assertion](../tests/unit/test_config.py#L52) say 3,000. [The CLI cap](../src/dqn_lunar_lander/training/trainer.py#L58) takes the smaller value, so passing 3,000 on the command line cannot raise the YAML ceiling. The current [DQN settings](../configs/dqn.yaml#L4) also select Double DQN. Use an explicit snapshot when reproducing historical standard-DQN runs.

### Verification and scope

- The locked offline Poe check passed lint, configuration and environment preflight. Pytest returned **133 passed, 1 failed**, with three upstream warnings. The only observed failure was the episode-budget assertion. The same test stops at its first failure. Smoke passed separately.
- Double DQN [selects with the online network and evaluates with the target network](../src/dqn_lunar_lander/agent/double_dqn.py). The observed ascent failure does not establish that Double DQN is worse than DQN.
- [The standalone script](../lunar_source_code.py#L696) is a separate airborne training path. It evaluates the final network with its own schedule. The package selects a validation checkpoint. Keep results from these paths separate.
- Reproduction used read-only queries of each run's logs/flights.sqlite3, ordered actions, the stored reset seed and target, and ConfigManager.restore with EnvironmentFactory in test mode. Inspect info.extra_b, the terminal decision and physical leg contacts. No official evaluation was consumed.

---

## Historical baseline code and performance analysis

## Behavior audit

Option A now passes the same RewardConfig to landing classification and validation. The pre-fix observations below describe the original baseline. Its default reward values are unchanged. The regression test exercises the full wrapper stack with +321 and −45. See the [configuration guide](project/config-guide.md).

Run `uv run poe analyze --run-dir experiments/your-run-id` with a saved config snapshot. The command replaces only the diagnostic report at `diagnostics/behavior.json` inside the run. Training and evaluation CSVs are summarized separately when present. Use `--pairs 0` for CSV analysis alone. With best.pt, the default probe runs 20 pairs on CPU using the run manifest and both schedules. Seeds start at 80100 and skip official and validation seeds. A missing checkpoint skips the probe.

| Output | Interpretation |
|---|---|
| training / evaluation → left / right | Group by assigned target. Safe and target rates use all episodes on that side. Unsafe includes crashes, timeouts and other failures. |
| correct / opposite / gap / outer | Safe landings only. Gap lies between the pads. Outer lies beyond both. The audit checks the logged outcome and success against float32 zone boundaries. |
| safe_mean_x / safe_mean_abs_error | Mean landing position and mean absolute distance from the assigned center among safe landings. Empty groups yield null. |
| action_flip_rate | Fraction of visited states where changing the assigned target changes the greedy action (recompute relative_x when C is enabled). Each step has equal weight. |
| mean_abs_q_delta | Absolute Q difference averaged over actions and steps. A common shift across all actions can leave the chosen action unchanged. |
| mean_delta_x / both_safe_mean_delta_x | Mean final x for right minus left using matched reset seeds. The first includes failures. The second keeps pairs with two safe landings. Perfect center placement gives +0.60 with baseline geometry. |
| pairs | Per-seed positions, safety, success, step counts, action flips and Q differences for both rollouts. |

Frequent gap landings with little paired displacement would support a midpoint bias. Inspect both the action changes and the displacement before attributing a cause. Training includes exploration and changing weights. Diagnostic trials never count toward official success. The historical CSV and checkpoint were unavailable during this implementation, so no paired DQN results are claimed here.

## Summary

The airborne DQN baseline completed the configured 3,000 training episodes, but learned target placement poorly. In the 20-case official evaluation, only 1 episode (5%) landed safely in its assigned zone. Seventeen episodes were classified as safe landings, so the main observed gap is target alignment rather than simply the ability to bring the lander to rest. The run does not establish why that gap occurred.

## Measured run

Historical source artifacts: `experiments/20261216T123423Z-1ca14825` (not included in this checkout).

| Measure | Training | Official evaluation |
|---|---:|---:|
| Episodes | 3,000 | 20 |
| Target successes | 46 (1.53%) | 1 (5%) |
| Safe landings | 1,946 (64.9%) | 17 (85%) |
| Landings outside assigned zone | 1,900 (63.3%) | 16 (80%) |
| Crashes | 815 (27.2%) | 3 (15%) |
| Environment steps | 922,005 | — |

These landing/failure counts are independent flags, not mutually exclusive categories. The official evaluation had 1/10 left-target successes and 0/10 right-target successes. Its small 20-case sample makes each episode worth 5 percentage points overall (10 points within a side).

Validation reached 4/20 successes at episodes 700 and 2,100, then finished at 2/20 at episode 3,000. The final 100 training episodes had no target successes; the last 500 had 8 and the last 1,000 had 13. Training success therefore did not translate into reliable final evaluation performance.

## What the evidence says

- **Target alignment is the clearest observed failure.** Seventeen of 20 official cases were safe landings, but only one was inside its assigned zone; 16 were outside it.
- **The target was available to the policy.** The observation wrapper appends `target_x` as the ninth input. The configured network accepts nine inputs.
- **The reward adjustment is terminal.** The environment retains Gymnasium shaping and adds +200 for target success or −100 for a non-crash landing outside the assigned zone, once at the terminal landing decision. Delayed target feedback could make credit assignment difficult, but the wrong-zone penalty is also present. The available metrics do not prove that the reward design caused the result.
- **The run did complete its budget.** Training reached 3,000 episodes with early stopping disabled, so premature stopping does not explain the low score. A single seed cannot establish whether the outcome is typical.

The best-supported conclusion is that this policy failed to reliably select the assigned zone despite receiving the target observation. Sparse or delayed target-specific feedback is one plausible contributor, not a verified root cause. The records do not isolate reward design from exploration, optimization stability, policy generalization, or other factors. A controlled comparison with separate validation schedules and a held-out official evaluation is needed before changing the reward or algorithm.

## Code review · Why can safe landing reach 85% while target success is 5%?

**Scope.** Reviewed source revision `17d89cd` on `feat/baseline-implementation`. The historical numbers above come from the existing run summary. This checkout lacks the original experiment directory, including `best.pt` and the per-episode CSV. The probes below use the real wrapped simulator with a heuristic controller. They are separate from the official evaluation.

**Observed gap.** Of 17 safe landings, only 1 reached the assigned zone (5.88% conditional success). The other 16 were safe misses. The summary does not distinguish a miss in the central gap from a landing in the opposite zone or beyond both pads. Do not claim the trained model always chose the center without the recorded final positions.

### Findings in execution order

| Priority | Evidence in the repository | Consequence |
|---|---|---|
| High · reward design | [Observation](../src/dqn_lunar_lander/env/observation.py) appends the correct target. [LandingRewardWrapper](../src/dqn_lunar_lander/env/reward/wrapper.py) passes through the original step reward until a final decision. Gymnasium 1.4.0 uses changes in −100 × sqrt(x² + y²) as its position term. | The center is outside both target intervals. For identical motion, the position signal is identical for either assignment. This is a plausible cause of poor targeting. |
| High · delayed feedback | [LandingEvaluator](../src/dqn_lunar_lander/env/reward/reward.py) waits for sleep or failure. The [trainer](../src/dqn_lunar_lander/training/trainer.py#L185) passes the adjusted reward to [uniform replay](../src/dqn_lunar_lander/agent/replay.py#L95). | Only 46 of 922,005 historical transitions could carry the success bonus, about 0.005%. With γ = 0.99, a 300-point terminal difference contributes about 14.71 discounted points 300 steps earlier, all else equal. The actual replay sampling rate was not measured. |
| High · original configuration defect, fixed | The [factory](../src/dqn_lunar_lander/env/factory.py) passes RewardConfig to [landing logic](../src/dqn_lunar_lander/env/reward/reward.py) and [validation](../src/dqn_lunar_lander/env/validation.py). | The original constants matched the baseline settings, so the defect alone cannot explain the historical 5%. New runs honor reward.yaml edits. |
| Medium · scoring incentive | Gymnasium awards +100 on sleep. Under [C03](conflict.md), an unsafe in-zone non-crash stop has zero adjustment. | A failed in-zone stop can receive +100 on the final step while a safe miss receives 0. This follows the chosen rule. Treat any penalty change as a separate experiment. |
| Medium · verification gap | [Evaluation verification](../src/dqn_lunar_lander/evaluation/metrics.py#L143) checks success against the outcome label and reconciles returns. Both labels originate in the same evaluator. | The verifier does not independently recompute zone membership from final_x. Audit geometry from the raw records before attributing every miss to policy behavior. |

### Controlled simulator probes

Run from the repository root using the locked environment. Use test mode and seeds 80100 through 80119 inclusive. For each seed, force left and right via EpisodeCase. Use Gymnasium's discrete LunarLander heuristic with a copy of the first eight observation values. Run until termination or truncation. In the second condition subtract observation[8] from the copied x input before every action. Do not modify the actual simulator state or reward.

| Controller input | Safe | Assigned success | Safe in center gap |
|---|---:|---:|---:|
| Original x | 38/40 | 5/40 | 26/40 |
| x − target_x | 36/40 | 24/40 | 10/40 |

For the original controller, all 20 left/right pairs matched exactly in the first eight observation values and step rewards before the terminal step (4,353 matched steps per side). This demonstrates that the existing environment permits target-blind behavior with high safe landing rates. Changing the heuristic input tests controller behavior. It does not establish an improvement from retraining DQN or changing reward shaping.

**Configuration probe.** Repeat the second condition with an in-memory configuration of +321 and −45. Pydantic accepted both values. The following terminal results show the actual behavior. No baseline file was modified by the probe.

| Seed | Target | Event | Final x | Base | Adjustment | Last step |
|---|---|---|---:|---:|---:|---:|
| 80100 | Left | Safe success | −0.35236 | +100 | +200 | +300 |
| 80101 | Left | Safe miss | −0.00170 | +100 | −100 | 0 |
| 80114 | Right | Unsafe in-zone stop | +0.44830 | +100 | 0 | +100 |

### Next decisions

1. **A · Reproduce and audit the historical model.** Recover the historical evaluation CSV and best checkpoint if available. Cross-tabulate final x by assigned side, separating the center gap, opposite pad, and outer misses. Compare greedy actions and Q-values with only `target_x` flipped on paired diagnostic seeds. The current analyzer supports these probes, but historical replay cannot be performed without the checkpoint and raw episode data.
2. **B · Compare target-relative shaping.** The `target_relative` shaping mode is implemented. Compare it with the original potential using matched training budgets, validation schedules, and held-out evaluation cases; do not infer improvement from return alone.
3. **C · Compare the relative observation.** The optional `relative_x` feature is implemented. Compare it with the nine-input baseline while keeping reward settings fixed, then test the combined B+C configuration separately.

Use matched training budgets, independent training seeds, and balanced validation cases across variants. Compare target success, safe landing, per-side success, and absolute final target distance. Preserve the historical run and keep held-out evaluation separate from tuning.

## Complexity refactor

Ruff's McCabe C901 check originally reported complexity 21 for `verify_evaluation_metrics` and 12 for `verify_training_rolling_metrics`, above its default threshold of 10. The verifier now delegates row parsing and aggregation, count reconciliation, and calculated-metric comparison to focused helpers. Rolling-window calculation and row comparison are similarly separated. Metric fields, discrepancy checks, and report behavior are preserved.

The refactored module passes `uv run ruff check --select C901 src/dqn_lunar_lander`. The full project check passes 101 tests, and `uv run poe report --run-dir experiments/20261216T123423Z-1ca14825` verifies the actual CSV metrics and exports the reports.

## Limitations

- Only one 3,000-episode training run and one 20-case official evaluation are available.
- The evaluation sample is too small to make strong claims about general performance or the left/right difference.
- No controlled reward, architecture, exploration, or optimizer ablation was run.
- The aggregate results identify where the policy failed, but do not explain its action choices or establish a causal mechanism.

## Current implementation analysis · Extra B, Double DQN, and reward tracking

**Scope.** Reviewed source revision `10e5970664735741447a0cef7676273ed0a1ed5f`. This section describes implementation, not policy performance. No `experiments/` directory is present in this checkout, so no fresh behavior probe or matched training comparison was possible. The historical baseline results above remain the only measured policy evidence.

| Area | Current behavior | Analysis |
|---|---|---|
| Ground takeoff | Extra B is opt-in. The ground wrapper places the lander at the configured start position and confirms takeoff only after both legs clear the ground and the height threshold is maintained for the configured consecutive steps. An optional observation feature exposes takeoff progress. | Configuration validation derives the DQN input dimension from enabled features. Native game-over and horizontal exit remain fatal; Extra B does not remove Gymnasium's boundary. |
| Extra B rewards | The reward wrapper adds takeoff and center-height bonuses, center-corridor new-height progress, a stationary-ground penalty, and a per-step high-altitude penalty. The center-height bonus is one-time; the high-altitude penalty applies while airborne above its configured ratio. | Progress reward and high-altitude penalty can apply on the same step, so the net reward depends on both altitude gain and the penalty. The state records new altitude highs even outside the center corridor, preventing later rewards for returning to a previously reached height. These are configured behaviors whose policy effects still need controlled comparison. |
| Configuration | `environment.max_episode_steps` is passed to Gymnasium's environment factory; its schema default is 1,000. The separate `training.max_minutes` limits whole-run wall-clock time. | Per-episode truncation and whole-run stopping are distinct controls and should be reported separately in experiments. |
| Double DQN | When selected, the online network chooses the next action and the target network evaluates that action. Standard DQN continues to use the target network's maximum next-state value. | The target calculation matches Double DQN, but implementation correctness does not demonstrate a performance improvement; compare against DQN with matched seeds and budgets. |
| Reward tracking | TensorBoard exposes `Training/Reward_Per_Episode` and `Training/Cumulative_Reward`. The cumulative series is initialized from `episodes.csv` and continues across resumed runs; `Training/Total_Return` remains the per-episode compatibility tag. | Cumulative values depend on the episode CSV being present and containing valid `total_return` values. Invalid or incompatible CSV data raises an error rather than silently resetting the total. |

**Configuration consistency finding.** `ExtraBConfig.stationary_penalty_per_step` has a schema fallback of −0.1, while the checked-in `configs/extra_b.yaml` sets it to −1.0. Normal runs loading that YAML use −1.0; a missing field or config that relies on the schema fallback uses −0.1. Keep the saved run snapshot with experiment results and align these values if the fallback is intended to match the standard configuration.

**Verification.** `uv run pytest tests/unit/test_extra_b.py tests/unit/test_agent.py tests/unit/test_training.py` passed (27 tests). This verifies focused behavior and logging contracts, not learning quality. The next evidence-producing step is a matched DQN/Double DQN and Extra B ablation across independent seeds, with held-out evaluation and the run artifacts retained.
