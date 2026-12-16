# dqn-lunar-lander · DRL course requirements (Option A)

## Course requirements

This file preserves the course requirements and approved baseline behavior. The core airborne pipeline is implemented. `target_relative` shaping, `relative_x`, opt-in ground takeoff, and Double DQN are implemented, but their performance has not been compared in controlled training runs. See the [future-work register](future-work.md) for current implementation and experiment status.

| No | Req No. | Description |
|---:|---|---|
| 1 | TEM-01 | Complete this project individually (solo project). |
| 2 | TEM-02 | Extra-credit tasks (EXT-A and EXT-B) are optional for this solo project. |
| 3 | ENV-01 | Use Gymnasium’s `LunarLander-v3` in discrete-action mode (`continuous=False`). Use four actions (0 = do nothing, 1 = fire the left orientation engine, 2 = fire the main engine, 3 = fire the right orientation engine). |
| 4 | ENV-02 | Use separate wrappers for target-zone setup and selection, observation augmentation, landing checks, and reward calculation. Follow the [Gymnasium guide](https://gymnasium.farama.org/introduction/create_custom_env/). |
| 5 | ENV-03 | Use one continuous flat surface spanning both zones and the center, with clearance for the landing legs beyond the outer boundaries. Mark two distinct landing zones centered at x = −0.3 (left) and x = +0.3 (right) in observation coordinates. Keep x = 0 outside both zones for an optional ground start (EXT-B). |
| 6 | ENV-04 | During training, at each `reset()`, independently select the left or right target zone with equal probability (50% each). Keep the target fixed throughout the episode. |
| 7 | ENV-05 | For the initial implementation (Option A), append only `target_x`, the horizontal center of the assigned zone, to the eight original observation values (9 total). |
| 8 | LDG-01 | Count a landing as successful only when the lander comes to rest upright with both legs on the ground and its center inside the assigned zone. Use Box2D sleep (`lander.awake == False`) to confirm rest before checking landing criteria. For Option B (moderate), require an absolute tilt of at most 10° and absolute values of at most 0.10 each for horizontal, vertical, and angular velocity in observation units. |
| 9 | LDG-02 | Use Gymnasium’s built-in crash detection (Option A). Check crashes first and count each as a failure. Classify horizontal exits and time-limit-only endings as other failures, with no landing adjustment. |
| 10 | LDG-03 | Use a zone width of 0.30 in observation coordinates (Option B). The lander’s center must lie within the assigned interval, including both endpoints: left [−0.45, −0.15] or right [0.15, 0.45]. Count any landing outside the assigned zone as a failure, even if the lander lands safely. |
| 11 | REW-01 | Option B — Keep Gymnasium’s original reward, including its distance shaping. Apply one additional reward at landing: +200 for success under LDG-01 or −100 for a non-crash landing outside the assigned zone under LDG-03, even if the physical safety checks fail. An unsafe stop inside the target earns no adjustment. Log the original episode return and landing adjustment separately and verify their sum equals the reported total return. |
| 12 | DRL-01 | Train the initial agent using standard DQN (Option A). |
| 13 | DRL-02 | Prepare [algorithm.md](algorithm.md) and explain the MDP, Q-learning, Bellman equation, DQN architecture, experience replay, target network, epsilon-greedy exploration, loss function, training loop, and hyperparameters. |
| 14 | REP-01 | Plot total reward for every training episode. Starting at episode 100, overlay the trailing 100-episode mean and shade the range from one standard deviation below to one above that mean, using the same window. |
| 15 | REP-02 | Alongside training reward, report six rates over the last 100 episodes starting at episode 100: overall target success, left-target success, right-target success, safe landing, wrong-zone landing, and crash. For each side, divide successes by episodes assigned to that side (N/A if none). For all other rates, divide counts by 100. Flag every non-crash landing outside the target as wrong-zone, including unsafe stops. Unsafe stops remain other failures in the heatmap. Safe landings meet LDG-01’s physical criteria regardless of zone, so they can overlap with wrong-zone landings. |
| 16 | EVL-01 | Select the best checkpoint using a separate validation seed set. Evaluate the frozen model for 20 episodes with ε = 0. Use a fixed, recorded seed to shuffle 10 left and 10 right targets and generate a reproducible sequence of environment reset seeds. Automatically generate `evaluation_schedule.csv` once per evaluation set with columns `episode_id`, `target_side`, and `reset_seed`. Reuse the saved schedule across models. Verify observation index 8 matches each scheduled target. |
| 17 | EVL-02 | Report the evaluation success rate as (successful landings in the assigned zone / 20) × 100%. Report left and right success rates separately (10 episodes per side), mean and standard deviation of episode returns, safe landing, wrong-zone landing and crash rates across all 20 episodes using REP-02 definitions, and mean episode length in steps. Export one CSV row per episode with episode ID, reset seed, target side, exactly one actual outcome (safe left, safe right, safe outside both zones, or other failure), four Boolean flags (target success, safe landing, wrong-zone landing, crash), total reward, and step count. Compute each rate separately because flags can overlap. |
| 18 | VID-01 | Show five MP4 videos of successful landings. Mark both zones and highlight the assigned target. Display the episode ID, target side, and cumulative reward. Show the final outcome (success or failure) when the episode ends. |
| 19 | VID-02 | Show five successful landings: two in the left target zone, two in the right target zone, and one in either zone. Select successful clips from the 20 evaluation episodes first. For any shortfall, record additional demonstrations using the same frozen checkpoint with ε = 0. Label them with separate demo IDs and exclude them from the evaluation CSV, metrics, and heatmap. |
| 20 | PRS-01 | Present the final project on December 18, 2026. Use the [Option B technical presentation](presentation.md) as the baseline. Keep Option C equations, pseudocode, and live demo notes as optional backup. |

## Extra credit

| No | Req No. | Description |
|---:|---|---|
| 22 | EXT-B | Optional Phase 2 (10% extra credit). Start Phase 2 only if time remains after baseline training, the 20 scheduled evaluations, all required plots, and five qualifying videos are complete. Require at least 14/20 successes overall (70%) and at least 6/10 on each side (60%). These are internal planning thresholds. Only the scheduled trials count. Start on the ground at x = 0, take off, and land in the assigned target zone. Confirm takeoff only after five consecutive steps with neither leg touching the ground and observation y at least 0.10 above its initial value on each step. Until then, suppress landing classification and landing adjustments, including on physics sleep. Keep crash detection active throughout. |

## Proposed implementation and setup

| No | Req No. | Description |
|---:|---|---|
| 23 | DEV-01 | Use Python 3.12.x and uv. Run `uv sync --locked` from the directory containing `pyproject.toml` to install the versions in `uv.lock`. |
| 24 | DEV-02 | Maintain runtime dependencies in `pyproject.toml` and lock them with uv. Keep pytest, pytest-cov, and Ruff in the separate `dev` group for tests, coverage, linting, and formatting. Export runtime dependencies with `uv export --locked --no-dev --no-hashes --no-emit-project -o requirements.txt`. |
| 25 | DEV-03 | Use `gymnasium[box2d]>=1.1,<2` for simulation and `numpy>=1.26,<3` for observations and statistics. Use pandas for training logs, rolling statistics, and evaluation CSVs. Log scalar metrics once per episode with PyTorch SummaryWriter for live monitoring in TensorBoard. |
| 26 | DEV-04 | Implement standard DQN using `torch>=2.4,<3`. Use nine inputs, two fully connected hidden layers of 128 units each with ReLU, and four linear Q-value outputs (Option B). Derive input and output sizes from the wrapped environment and validate them against the selected configuration. Save the algorithm, layer sizes, and ordered observation feature names with each checkpoint. Reject mismatches before loading weights. |
| 27 | DEV-05 | Use `matplotlib>=3.9,<4` for plots, `moviepy>=2,<3` for recording, and `imageio-ffmpeg>=0.5,<1` for MP4 encoding. Export each plot as a 300 DPI PNG and a PDF. Export MP4 videos at 1280 × 720 pixels (720p) using the environment’s native frame rate. Preserve the scene’s aspect ratio. |
| 28 | DEV-06 | Run `uv run --locked python smoke_test.py` to check the base environment, PyTorch computation, and temporary MP4 and PNG output. Extend coverage with pytest tests for the custom wrappers, observation space, reward calculation, landing criteria, DQN architecture, replay buffer, model saving and loading, a short training run, and the evaluation pipeline. Verify the plot and video exports against DEV-05. Test exact thresholds and the next representable float32 value outside each bound. Test rejection of mismatched dimensions and equal-length feature lists with different names or ordering. Measure coverage with pytest-cov. |
| 29 | DEV-07 | Return a NumPy array of shape `(9,)` and dtype `np.float32` from both `reset()` and `step()` as the observation. Preserve the original eight values and set index 8 to `target_x` (−0.3 left, +0.3 right) in the same coordinates as the lander’s x position. Use `Discrete(4)` with integer actions 0–3. Compare zone endpoints, absolute tilt, and absolute velocities inclusively using `np.float32` thresholds. Convert the tilt limit from degrees to radians before casting. Do not round or add a tolerance. |
| 30 | DEV-08 | Store settings in seven files under `configs/`: `environment.yaml`, `reward.yaml`, `dqn.yaml`, `extra_b.yaml`, `training.yaml`, `evaluation.yaml`, and `video.yaml`. Load YAML with PyYAML safe_load and validate types and parameter ranges with Pydantic before training or evaluation. Reject invalid settings. Before training, save the effective settings in `experiments/<run_id>/configs/` alongside sibling directories `checkpoints/`, `logs/`, `plots/`, and `videos/`. Load the saved configuration for evaluation so zone boundaries, tilt and velocity thresholds, and landing rewards match training. Legacy snapshots without `extra_b.yaml` remain loadable. |
| 31 | DEV-09 | Use the EVL-02 CSV to produce a count table and heatmap with assigned targets as rows and four mutually exclusive outcomes as columns (safe left, safe right, safe outside both zones, other failure). Count each episode once using its actual outcome. Each row must total 10 episodes, and the two correct-side cells must sum to the number of target successes. Report success rates for both targets and their absolute difference in percentage points. |
| 32 | DEV-10 | Maintain an English [README.md](../README.md) covering project overview, structure, installation, environment modifications, DQN architecture, configuration, training, evaluation, video recording, experiment results, and future work. |
| 33 | DEV-11 | If ground takeoff (EXT-B) is completed successfully, demonstrate it during the presentation and compare its results with the airborne baseline. |

## Future work for EXT-A

| No | Req No. | Description |
|---:|---|---|
| 21 | EXT-A | Perform one full 360° flip using discrete actions before landing (10% extra credit). |

## Future work for ENV-03

| No | Req No. | Description |
|---:|---|---|
| 1 | ENV-03-C | Test an elevated central launch platform between the two lower landing zones as an alternative to the continuous flat baseline (C01, Option C). |

## Future work for ENV-05

Test each alternative separately against Option A after the initial implementation.

| No | Req No. | Description |
|---:|---|---|
| 1 | ENV-05-B | Append `target_x` and `target_y` to the original observation to represent both coordinates of the target center (10 values total). |
| 2 | ENV-05-C | Implemented as the optional `relative_x` feature at index 9. A controlled policy-performance comparison remains future work. |

## Future work for LDG-01

Keep the same rest, contact, and target-zone requirements. Test these alternatives separately against Option B. Velocity limits apply to the absolute value of each velocity component in observation units.

| No | Req No. | Description |
|---:|---|---|
| 1 | LDG-01-A | Relaxed criteria — maximum absolute tilt of 15° and maximum horizontal, vertical, and angular velocities of 0.15 each. |
| 2 | LDG-01-C | Strict criteria — maximum absolute tilt of 5° and maximum horizontal, vertical, and angular velocities of 0.05 each. |

## Future work for LDG-02

| No | Req No. | Description |
|---:|---|---|
| 1 | LDG-02-B | Supplement Gymnasium’s built-in crash detection with a speed check at ground impact. |

## Future work for REW-01

| No | Req No. | Description |
|---:|---|---|
| 1 | REW-01-C | Implemented as the configurable `target_relative` shaping mode. A controlled training and evaluation comparison remains future work; see the [configuration guide](project/config-guide.md#independent-experiment-switches). |

## Future work for C03

| No | Req No. | Description |
|---:|---|---|
| 1 | C03-C | Test a combined penalty for non-crash landings. Subtract 100 for failing physical safety checks and 100 for missing the target (−200 if both apply). Retain +200 for success. This differs from the distance-shaping experiment REW-01-C. |

## Future work for DRL-01

| No | Req No. | Description |
|---:|---|---|
| 1 | DRL-01-B | Evaluate Double DQN against the standard DQN baseline. |
| 2 | DRL-01-D | Evaluate Double DQN with a dueling network architecture against the standard DQN baseline. |

## Future work for VID-01

| No | Req No. | Description |
|---:|---|---|
| 1 | VID-01-C | Add an optional real-time overlay showing x and y positions, horizontal and vertical velocities, tilt angle, current action, and step count alongside the presentation information. |

## Future work for DEV-04

| No | Req No. | Description |
|---:|---|---|
| 1 | DEV-04-C | Compare the baseline with two 256-unit hidden layers, keeping the inputs, ReLU activations, linear outputs, training budget, and evaluation cases unchanged. |

## Future work for R09

| No | Req No. | Description |
|---:|---|---|
| 1 | R09-C | Train with three independent seeds, add a separate 100-episode evaluation, and report 95% confidence intervals for success rates. Keep extended results separate from the official 20 trials. |

## Future work for R13

| No | Req No. | Description |
|---:|---|---|
| 1 | R13-C | Add a takeoff-specific timeout, maximum height tracking, takeoff success rate, state transition logs, and an automated ground-versus-air performance report. The basic comparison in DEV-11 remains required if EXT-B succeeds. |

For the consolidated prioritized list, including work that remains unimplemented versus implemented options that still need experiments, see [future-work.md](future-work.md).
