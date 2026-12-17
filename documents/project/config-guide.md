# Configuration guide

These tables describe the seven files in [configs](../../configs). Values are the checked-in baseline. Run `uv run poe config` to validate edits before starting a new run. Resume and official evaluation compare the requested settings against the saved snapshot. The behavior audit reads the snapshot directly. Keep each experiment in its own run directory.

## Independent experiment switches

Edit only the two keys below in the source YAML files. Leave the baseline feature list and input size in place. Start a new run for each combination. The snapshot records the resolved dimensions and feature order.

| Mode | reward.yaml → shaping | environment.yaml → relative_x | Inputs |
|---|---|---|---|
| Baseline | `original` | `false` | 9 |
| B | `target_relative` | `false` | 9 |
| C | `original` | `true` | 10 |
| B + C | `target_relative` | `true` | 10 |

**B** replaces the midpoint distance term by adding the change in `100 × (hypot(x, y) − hypot(x − target_x, y))` to each nonterminal reward. The wrapper initializes this offset on reset and applies zero correction on termination or truncation. Fuel, tilt, speed, contacts and the landing adjustment stay unchanged. For B runs, reconcile `total_return = base_return + shaping_return + reward_adjustment`. The original training CSV omits the zero shaping column. Compare target and safe rates across reward modes because return scales differ.

**C** appends signed horizontal displacement after the baseline features. Index 8 remains the assigned center. A positive displacement means the target is to the right. Paired probes recompute displacement when swapping targets. Extra B independently adds `takeoff_progress` only when enabled; with the default progress observation enabled, ground-start input dimensions increase by one.

For an existing experiment, use its saved settings even if the source YAML files have returned to baseline. For example, resume with `uv run poe train --resume experiments/<id> --config-dir experiments/<id>/configs`. The same `--config-dir` option applies to evaluation.

## environment.yaml

| Key | Baseline | Allowed values / range | Purpose |
|---|---|---|---|
| `env_id` | LunarLander-v3 | `LunarLander-v3` only. | Fixed Gymnasium environment in discrete mode. |
| `start_mode` | air | `air` or `ground`. | Ground starts require Extra B to be enabled. `uv run poe train --extra_b` selects ground mode and enables it for the saved run. |
| `terrain` | flat | `flat` only. | Fixed flat surface for both pads and the space between them. |
| `action_count` | 4 | `4` only. | Fixed number of actions, matching the four Q outputs. |
| `relative_x` | false | `true` or `false`. | Enable C to append target_x − x and expand the network input automatically. |
| `features` | x, y, vx, vy, angle, angular_velocity, left_contact, right_contact, target_x | Derived in stable order from enabled features. | Baseline observation order. Index 8 holds the assigned center in the same coordinates as x; optional features are appended. |
| `left_center` | -0.30 | `-1 < value < 0`; must satisfy the zone geometry constraints below. | Center of the left pad in normalized x coordinates. |
| `right_center` | 0.30 | `0 < value < 1`; must satisfy the zone geometry constraints below. | Center of the right pad in normalized x coordinates. |
| `zone_width` | 0.30 | Positive number satisfying `-1 < left_center - width/2 < left_center + width/2 < 0 < right_center - width/2 < right_center + width/2 < 1`. | Full width of each pad. Inclusive intervals are [-0.45, -0.15] and [0.15, 0.45]. |
| `left_probability` | 0.5 | `0.5` only (fixed by the schema). | Probability of a left assignment during random sampling. Official trials use quotas. |
| `max_tilt_degrees` | 10 | `0 < value < 90`. | Maximum absolute tilt for a safe landing, converted to radians. |
| `max_abs_velocity` | 0.10 | Any positive number. | Separate absolute limit for vx, vy and angular velocity in observation units. Both legs must also touch and the body must sleep. Extra B reuses it as the maximum speed for stationary-ground detection. |
| `max_episode_steps` | 1000 | Positive integer (`>= 1`). | Per-episode Gymnasium `TimeLimit`. Reaching it truncates the episode and is reported as a time-limit failure. |
| `terrain_check_seeds` | 100 | Positive integer (`>= 1`). | Planned seed count for terrain checks. The current environment does not read this value at runtime. |
| `horizontal_exit_limit` | 1.0 | Positive number. | Horizontal position beyond which the episode is treated as an exit. |

`max_episode_steps` is separate from `training.max_minutes`, which limits the wall-clock time for the whole training run. The default 1000 preserves Gymnasium's registered LunarLander-v3 limit.

## reward.yaml

| Key | Baseline | Allowed values / range | Purpose |
|---|---|---|---|
| `shaping` | original | `original` or `target_relative`. | Use original for midpoint distance or target_relative for B. |
| `success_bonus` | 200.0 | Any positive number. | Amount added once for a safe landing inside the assigned pad. |
| `wrong_zone_adjustment` | -100.0 | Any negative number. | Amount added once for a non-crash landing outside the assigned pad, including unsafe landings. |
| `precision_enabled` | false | `true` or `false`. | Enable the additional landing adjustment. The train flag `--precision` enables this for the new snapshot. |
| `center_tolerance` | 0.05 | Any positive number; when precision is enabled, must be `<= zone_width / 2`. | Allowed horizontal distance from the assigned center at first contact and at rest, inclusive. |
| `precision_bonus` | 50.0 | Any positive number. | Extra reward for a centered landing meeting all precision conditions. |
| `precision_penalty` | -50.0 | Any negative number. | Adjustment for an in-zone landing that misses any precision condition. |

The first step with either leg in contact determines simultaneity. Bouncing cannot retry the check. Precision applies once at rest. The landing adjustment already includes it. Do not add the TensorBoard component again. Official target success still measures a safe landing anywhere inside the assigned zone.


With precision disabled, crashes, exits, airborne timeouts and unsafe landings inside the pad receive zero custom adjustment. The base reward still applies. A base terminal reward of +100 therefore becomes +300 on success or 0 for a wrong-zone landing with the default adjustments.

## extra_b.yaml

| Key | Baseline | Allowed values / range | Purpose |
|---|---|---|---|
| `enabled` | false | `true` or `false`. | Enable the isolated ground-takeoff wrappers and behavior. |
| `start_x` | 0.0 | `-1 < value < 1`, also bounded by available flat terrain. | Horizontal spawn position on the flat surface. |
| `takeoff_height_gain` | 0.10 | Positive number. | Minimum rise above spawn height required to count as airborne. |
| `takeoff_consecutive_steps` | 5 | Positive integer (`>= 1`). | Consecutive steps meeting the takeoff condition before launch is confirmed. |
| `include_takeoff_progress` | true | `true` or `false`. | Append normalized takeoff progress to observations while Extra B is enabled. |
| `pre_takeoff_sleep_reward` | 0.0 | Finite number. | Replace Gymnasium's positive sleep reward while the vehicle is still on the ground, preventing a prelaunch sleep from appearing successful. |
| `takeoff_bonus` | 10.0 | Non-negative finite number. | Reward added once when the configured takeoff criteria are first confirmed. |
| `stationary_penalty_per_step` | -1.0 | Non-positive finite number. | Reward adjustment applied each step while both legs touch the ground, absolute vx, vy, and angular velocity are each at or below `environment.max_abs_velocity`, and takeoff is not confirmed. |
| `reward_version` | phase_c_v1 | `legacy` or `phase_c_v1` | Select the ground-start policy. Historical snapshots without this key use legacy behavior. |
| `center_height_ratio` | 0.60 | Above spawn and below the soft limit in phase mode. | Measure elevation as a fraction of the distance from flat ground to map top. This optional milestone ends ascent credit. |
| `center_height_bonus` | 25.0 | Non-negative finite number. | Pay once if the first crossing occurs after confirmed launch, before touchdown and within `abs(x) <= zone_width / 2`. |
| `ascent_budget` | 50.0 | Non-negative finite number. | Phase mode pays for new peaks inside the center corridor. Peaks reached outside still advance progress. Repeated climbs cannot recover missed credit. |
| `height_progress_reward_scale` | 200.0 (legacy fallback) | Non-negative finite number. | Legacy mode only. Multiply new observation y increments by this scale. |
| `max_altitude_ratio` | 0.80 | Above the milestone and below the hard limit in phase mode. | Soft limit. Equality incurs no penalty. |
| `high_altitude_penalty_per_step` | -1.0 | Non-positive finite number. | Charge per step strictly above the soft limit, independent of leg flags in phase mode. |
| `hard_altitude_ratio` | 1.00 | Above the soft limit and at most 1. | Phase mode ends the episode with `altitude_limit` at or above this ratio. Crash and horizontal exit take priority. |
| `ceiling_reward` | -100.0 | Negative finite number. | Net reward for the ceiling step. No additional bonuses or penalties apply on that step. |

Run `uv run poe train --extra_b --precision` for a fresh ground-start experiment with precision scoring. Evaluation and playback use the saved snapshot. Keep each reward version in a separate run.

Takeoff requires both legs clear and the configured rise for consecutive steps. Approach begins on confirmation. Landing starts at first leg contact after launch and persists through bounces. Precision uses that first contact and the final resting position. The center milestone is optional for a successful landing.

Phase runs write per-episode components to `logs/extra_b.csv` and TensorBoard group `ExtraB`. The ceiling correction reconciles the base reward with the fixed terminal reward. Components are already included in `shaping_return`. Evaluation lists the termination reason in `results.csv`.

## dqn.yaml

| Key | Baseline | Allowed values / range | Purpose |
|---|---|---|---|
| `algorithm` | dqn | `dqn` or `double_dqn`. | Select standard DQN or Double DQN target calculation. |
| `input_dim` | 9 | Positive integer; must equal the resolved observation feature count. Automatically resolved by validation. | Baseline is 9; C adds one feature; Extra B adds `takeoff_progress` when configured. |
| `hidden_layers` | [128, 128] | Exactly two positive integers. | Number of neurons in each successive hidden layer. |
| `output_dim` | 4 | Positive integer; must equal `environment.action_count` (currently fixed at 4). | One Q estimate for each discrete action. |
| `activation` | relu | `relu` only. | Fixed hidden-layer activation. |
| `optimizer` | adam | `adam` only. | Fixed optimizer for the online network. |
| `loss` | smooth_l1 | `smooth_l1` only. | Fixed loss comparing predicted Q with the training target. |
| `loss_beta` | 1.0 | Any positive number. | Absolute error where Smooth L1 changes from quadratic to linear. |
| `learning_rate` | 0.0005 | Any positive number. | Adam step size. |
| `gamma` | 0.99 | `0 <= value <= 1`. | Discount applied to the next-state value per step. |
| `replay_capacity` | 100000 | Positive integer; must be `>= warmup_steps`. | Maximum transitions retained for replay. |
| `batch_size` | 64 | Positive integer; must be `<= warmup_steps`. | Transitions sampled per optimizer update. |
| `warmup_steps` | 5000 | Positive integer; must be between `batch_size` and `replay_capacity`, inclusive. | Initial environment steps for filling replay before learning and exploration decay. |
| `update_every_steps` | 4 | Positive integer (`>= 1`). | Environment steps between learning attempts. |
| `target_copy_every_updates` | 500 | Positive integer (`>= 1`). | Optimizer updates between copies of online weights to the target network. |
| `max_grad_norm` | 10.0 | Any positive number. | Gradient norm limit before the optimizer step. |

## training.yaml

| Key | Baseline | Allowed values / range | Purpose |
|---|---|---|---|
| `master_seed` | 42 | Non-negative integer (`>= 0`). | Derives separate random streams for model initialization, exploration, replay and episode schedules. |
| `max_episodes` | 3000 | Positive integer (`>= 1`). | Episode budget. Training may finish earlier under the time limit. |
| `max_minutes` | 90 | Positive integer (`>= 1`). | Time budget including validation and elapsed time before resume. |
| `epsilon_schedule` | linear | `linear` only. | Fixed linear interpolation of random-action probability after warm-up. |
| `epsilon_start` | 1.0 | `0 <= value <= 1`; must be `>= epsilon_end`. | Initial probability of a random training action. |
| `epsilon_end` | 0.05 | `0 <= value <= 1`; must be `<= epsilon_start`. | Random-action probability after decay. |
| `epsilon_decay_steps` | 100000 | Positive integer (`>= 1`). | Number of training steps from initial to final epsilon after warm-up. |
| `validation_episodes` | 20 | Positive even integer; must be at least `min_improvement_successes`. | Trials per checkpoint comparison on a separate validation schedule. |
| `validate_every_episodes` | 50 | Positive integer; must be `<= max_episodes`. | Training episodes between validation checks. |
| `patience_checks` | 10 | Positive integer (`>= 1`). | Consecutive checks without sufficient improvement allowed after decay when early stopping is enabled. |
| `early_stopping_enabled` | false | `true` or `false`. | Enables stopping on exhausted patience. Validation and best-checkpoint selection still run when disabled. |
| `min_improvement_successes` | 1 | Positive integer; must be `<= validation_episodes`. | Minimum increase in validation success count to qualify as improvement. |
| `checkpoint_every_episodes` | 50 | Positive integer (`>= 1`). | Interval for saving the latest resumable checkpoint. |
| `benchmark_episodes` | 100 | Positive integer (`>= 1`). | Episode count that triggers the runtime benchmark report. |
| `rolling_window` | 100 | Positive integer (`>= 1`). | Recent episodes used for rolling performance metrics. |
| `warnings.window_episodes` | 100 | Positive integer; at least twice `min_assignments_per_side`. | Episodes per diagnostic warning window. |
| `warnings.safe_target_gap_pp` | 30 | Integer from 1 to 100. | Warning threshold for safe rate minus target rate in percentage points. |
| `warnings.side_gap_pp` | 25 | Integer from 1 to 100. | Warning threshold for the absolute difference between left and right success rates in percentage points. |
| `warnings.consecutive_windows` | 3 | Positive integer (`>= 1`). | Consecutive qualifying windows required to issue a warning. |
| `warnings.min_assignments_per_side` | 20 | Positive integer; twice this value must be `<= window_episodes`. | Minimum sample size on each side before comparing sides. |

## evaluation.yaml

| Key | Baseline | Allowed values / range | Purpose |
|---|---|---|---|
| `episodes` | 20 | `20` only. | Fixed official evaluation size. Diagnostic trials are excluded. |
| `left_episodes` | 10 | `10` only. | Required left assignments. |
| `right_episodes` | 10 | `10` only. | Required right assignments. |
| `epsilon` | 0.0 | `0` only. | Greedy actions only during official evaluation. |
| `schedule_file` | evaluation_schedule.csv | `evaluation_schedule.csv` only. | Fixed filename under the run's logs directory for assignments and reset seeds. |

## video.yaml

| Key | Baseline | Allowed values / range | Purpose |
|---|---|---|---|
| `codec` | h264 | `h264` only. | Fixed video encoding format. |
| `container` | mp4 | `mp4` only. | Fixed output file container. |
| `width` | 1280 | `1280` only. | Presentation width in pixels. |
| `height` | 720 | `720` only. | Presentation height in pixels. |
| `fps` | native | `native` only. | Uses the environment render frame rate. |
| `preserve_aspect_ratio` | true | `true` only. | Requires undistorted frames. |
| `overlay` | presentation | `presentation` only. | Fixed presentation annotations including target and outcome. |
| `required_clips` | 5 | `5` only. | Total successful clips to select. The fifth can come from either side. |
| `min_left` | 2 | `2` only. | Minimum successful left clips. |
| `min_right` | 2 | `2` only. | Minimum successful right clips. |
| `max_extra_attempts` | 25 | Positive integer (`>= 1`). | Additional demonstration attempts allowed to fill missing clips. These do not change official metrics. |
