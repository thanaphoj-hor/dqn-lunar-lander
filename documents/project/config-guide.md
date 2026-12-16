# Configuration guide

These tables describe the six files in [configs](../../configs). Values are the checked-in baseline. Run `uv run poe config` to validate edits before starting a new run. Resume and official evaluation compare the requested settings against the saved snapshot. The behavior audit reads the snapshot directly. Keep each experiment in its own run directory.

## Independent experiment switches

Edit only the two keys below in the source YAML files. Leave the baseline feature list and input size in place. Start a new run for each combination. The snapshot records the resolved dimensions and feature order.

| Mode | reward.yaml → shaping | environment.yaml → relative_x | Inputs |
|---|---|---|---|
| Baseline | `original` | `false` | 9 |
| B | `target_relative` | `false` | 9 |
| C | `original` | `true` | 10 |
| B + C | `target_relative` | `true` | 10 |

**B** replaces the midpoint distance term by adding the change in `100 × (hypot(x, y) − hypot(x − target_x, y))` to each nonterminal reward. The wrapper initializes this offset on reset and applies zero correction on termination or truncation. Fuel, tilt, speed, contacts and the landing adjustment stay unchanged. For B runs, reconcile `total_return = base_return + shaping_return + reward_adjustment`. The original training CSV omits the zero shaping column. Compare target and safe rates across reward modes because return scales differ.

**C** appends signed horizontal displacement at index 9. Index 8 remains the assigned center. A positive displacement means the target is to the right. Paired probes recompute displacement when swapping targets.

For an existing experiment, use its saved settings even if the source YAML files have returned to baseline. For example, resume with `uv run poe train --resume experiments/<id> --config-dir experiments/<id>/configs`. The same `--config-dir` option applies to evaluation.

## environment.yaml

| Key | Baseline | Purpose |
|---|---|---|
| `env_id` | LunarLander-v3 | Fixed Gymnasium environment in discrete mode. |
| `start_mode` | air | The factory currently supports airborne starts only. Setting ground cannot enable takeoff yet. |
| `terrain` | flat | Fixed flat surface for both pads and the space between them. |
| `action_count` | 4 | Fixed number of actions, matching the four Q outputs. |
| `relative_x` | false | Enable C to append target_x − x and expand the network input automatically. |
| `features` | x, y, vx, vy, angle, angular_velocity, left_contact, right_contact, target_x | Baseline observation order. Index 8 holds the assigned center in the same coordinates as x. |
| `left_center` | -0.30 | Center of the left pad in normalized x coordinates. |
| `right_center` | 0.30 | Center of the right pad in normalized x coordinates. |
| `zone_width` | 0.30 | Full width of each pad. Inclusive intervals are [-0.45, -0.15] and [0.15, 0.45]. |
| `left_probability` | 0.5 | Fixed probability of a left assignment during random sampling. Official trials use quotas. |
| `max_tilt_degrees` | 10 | Maximum absolute tilt for a safe landing, converted to radians. |
| `max_abs_velocity` | 0.10 | Separate absolute limit for vx, vy and angular velocity in observation units. Both legs must also touch and the body must sleep. |
| `terrain_check_seeds` | 100 | Planned seed count for terrain checks. The current environment does not read this value at runtime. |
| `takeoff_height_gain` | 0.10 | Reserved for ground starts. Intended minimum rise above starting height. |
| `takeoff_consecutive_steps` | 5 | Reserved for ground starts. Intended duration above the takeoff threshold. |

## reward.yaml

| Key | Baseline | Purpose |
|---|---|---|
| `shaping` | original | Use original for midpoint distance or target_relative for B. |
| `success_bonus` | 200.0 | Positive amount added once for a safe landing inside the assigned pad. |
| `wrong_zone_adjustment` | -100.0 | Negative amount added once for a non-crash landing outside the assigned pad, including unsafe landings. |
| `precision_enabled` | false | Enable the additional landing adjustment. The train flag `--precision` enables this for the new snapshot. |
| `center_tolerance` | 0.05 | Allowed horizontal distance from the assigned center at first contact and at rest, inclusive. Cannot exceed half the zone width when enabled. |
| `precision_bonus` | 50.0 | Extra reward for a safe centered landing with both legs touching on the first contact step. |
| `precision_penalty` | -50.0 | Adjustment for an in-zone landing that misses any precision condition. |

The first step with either leg in contact determines simultaneity. Bouncing cannot retry the check. Precision applies once at rest. The landing adjustment already includes it. Do not add the TensorBoard component again. Official target success still measures a safe landing anywhere inside the assigned zone.


With precision disabled, crashes, exits, airborne timeouts and unsafe landings inside the pad receive zero custom adjustment. The base reward still applies. A base terminal reward of +100 therefore becomes +300 on success or 0 for a wrong-zone landing with the default adjustments.

## dqn.yaml

| Key | Baseline | Purpose |
|---|---|---|
| `algorithm` | dqn | Fixed standard DQN update using the target network for next-state values. |
| `input_dim` | 9 | Base input size. C resolves this to 10. |
| `hidden_layers` | [128, 128] | Number of neurons in each successive hidden layer. |
| `output_dim` | 4 | One Q estimate for each discrete action. |
| `activation` | relu | Fixed hidden-layer activation. |
| `optimizer` | adam | Fixed optimizer for the online network. |
| `loss` | smooth_l1 | Fixed loss comparing predicted Q with the training target. |
| `loss_beta` | 1.0 | Absolute error where Smooth L1 changes from quadratic to linear. |
| `learning_rate` | 0.0005 | Adam step size. |
| `gamma` | 0.99 | Discount applied to the next-state value per step. |
| `replay_capacity` | 100000 | Maximum transitions retained for replay. |
| `batch_size` | 64 | Transitions sampled per optimizer update. |
| `warmup_steps` | 5000 | Initial environment steps for filling replay before learning and exploration decay. |
| `update_every_steps` | 4 | Environment steps between learning attempts. |
| `target_copy_every_updates` | 500 | Optimizer updates between copies of online weights to the target network. |
| `max_grad_norm` | 10.0 | Gradient norm limit before the optimizer step. |

## training.yaml

| Key | Baseline | Purpose |
|---|---|---|
| `master_seed` | 42 | Derives separate random streams for model initialization, exploration, replay and episode schedules. |
| `max_episodes` | 3000 | Episode budget. Training may finish earlier under the time limit. |
| `max_minutes` | 90 | Time budget including validation and elapsed time before resume. |
| `epsilon_schedule` | linear | Fixed linear interpolation of random-action probability after warm-up. |
| `epsilon_start` | 1.0 | Initial probability of a random training action. |
| `epsilon_end` | 0.05 | Random-action probability after decay. |
| `epsilon_decay_steps` | 100000 | Number of training steps from initial to final epsilon after warm-up. |
| `validation_episodes` | 20 | Trials per checkpoint comparison on a separate validation schedule. |
| `validate_every_episodes` | 50 | Training episodes between validation checks. |
| `patience_checks` | 10 | Consecutive checks without sufficient improvement allowed after decay when early stopping is enabled. |
| `early_stopping_enabled` | false | Enables stopping on exhausted patience. Validation and best-checkpoint selection still run when disabled. |
| `min_improvement_successes` | 1 | Minimum increase in validation success count to qualify as improvement. |
| `checkpoint_every_episodes` | 50 | Interval for saving the latest resumable checkpoint. |
| `benchmark_episodes` | 100 | Episode count that triggers the runtime benchmark report. |
| `rolling_window` | 100 | Recent episodes used for rolling performance metrics. |
| `warnings.window_episodes` | 100 | Episodes per diagnostic warning window. |
| `warnings.safe_target_gap_pp` | 30 | Warning threshold for safe rate minus target rate in percentage points. |
| `warnings.side_gap_pp` | 25 | Warning threshold for the absolute difference between left and right success rates in percentage points. |
| `warnings.consecutive_windows` | 3 | Consecutive qualifying windows required to issue a warning. |
| `warnings.min_assignments_per_side` | 20 | Minimum sample size on each side before comparing sides. |

## evaluation.yaml

| Key | Baseline | Purpose |
|---|---|---|
| `episodes` | 20 | Fixed official evaluation size. Diagnostic trials are excluded. |
| `left_episodes` | 10 | Required left assignments. |
| `right_episodes` | 10 | Required right assignments. |
| `epsilon` | 0.0 | Greedy actions only during official evaluation. |
| `schedule_file` | evaluation_schedule.csv | Fixed filename under the run's logs directory for assignments and reset seeds. |

## video.yaml

| Key | Baseline | Purpose |
|---|---|---|
| `codec` | h264 | Fixed video encoding format. |
| `container` | mp4 | Fixed output file container. |
| `width` | 1280 | Presentation width in pixels. |
| `height` | 720 | Presentation height in pixels. |
| `fps` | native | Uses the environment render frame rate. |
| `preserve_aspect_ratio` | true | Requires undistorted frames. |
| `overlay` | presentation | Fixed presentation annotations including target and outcome. |
| `required_clips` | 5 | Total successful clips to select. The fifth can come from either side. |
| `min_left` | 2 | Minimum successful left clips. |
| `min_right` | 2 | Minimum successful right clips. |
| `max_extra_attempts` | 25 | Additional demonstration attempts allowed to fill missing clips. These do not change official metrics. |
