# Baseline code and performance analysis

## Summary

The airborne DQN baseline completed the configured 3,000 training episodes, but learned target placement poorly. In the 20-case official evaluation, only 1 episode (5%) landed safely in its assigned zone. Seventeen episodes were classified as safe landings, so the main observed gap is target alignment rather than simply the ability to bring the lander to rest. The run does not establish why that gap occurred.

## Measured run

Source artifacts: `experiments/20261216T123423Z-1ca14825`.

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

## Complexity refactor

Ruff's McCabe C901 check originally reported complexity 21 for `verify_evaluation_metrics` and 12 for `verify_training_rolling_metrics`, above its default threshold of 10. The verifier now delegates row parsing and aggregation, count reconciliation, and calculated-metric comparison to focused helpers. Rolling-window calculation and row comparison are similarly separated. Metric fields, discrepancy checks, and report behavior are preserved.

The refactored module passes `uv run ruff check --select C901 src/dqn_lunar_lander`. The full project check passes 101 tests, and `uv run poe report --run-dir experiments/20261216T123423Z-1ca14825` verifies the actual CSV metrics and exports the reports.

## Limitations

- Only one 3,000-episode training run and one 20-case official evaluation are available.
- The evaluation sample is too small to make strong claims about general performance or the left/right difference.
- No controlled reward, architecture, exploration, or optimizer ablation was run.
- The aggregate results identify where the policy failed, but do not explain its action choices or establish a causal mechanism.
