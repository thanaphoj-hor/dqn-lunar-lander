# dqn-lunar-lander

[Quick-start guide in Thai](documents/quick-start-th.md) covers setup, training, live viewing, evaluation and reports.

## Project overview

Can a lander follow a randomly assigned target while landing safely? This solo DRL course project implements and evaluates a standard DQN agent for landing in either the left or right zone.

**Current status** — The historical 3,000-episode airborne baseline and its 20-case official evaluation are complete. The recorded run had 46 target successes during training and 1/20 in evaluation. Its results are summarized in [code analysis](documents/code_analysis.md); the run artifacts are not included in this checkout, so treat those numbers as historical evidence rather than a reproducible local run.

See the [configuration guide](documents/project/config-guide.md) for all seven YAML files. Run `uv run poe analyze --run-dir experiments/your-run-id` for the [behavior audit](documents/code_analysis.md#behavior-audit).

## Project structure

| File | Purpose |
|---|---|
| [src/dqn_lunar_lander/env/](src/dqn_lunar_lander/env/) | Episode contracts, LunarLander factory, and flat two-zone terrain |
| [src/dqn_lunar_lander/env/reward/](src/dqn_lunar_lander/env/reward/) | Landing adjustments, precision scoring, and Gymnasium reward composition |
| [src/dqn_lunar_lander/agent/](src/dqn_lunar_lander/agent/) | DQN policy, separate Double DQN target calculation, networks, and replay buffer |
| [src/dqn_lunar_lander/training/](src/dqn_lunar_lander/training/) | [Training loop](src/dqn_lunar_lander/training/trainer.py), [schedules](src/dqn_lunar_lander/training/schedules.py), [logs](src/dqn_lunar_lander/training/logs.py) and checkpoint recovery |
| [src/dqn_lunar_lander/evaluation/](src/dqn_lunar_lander/evaluation/) | Frozen evaluation, video capture, and demo clip selection |
| [src/dqn_lunar_lander/reporting/](src/dqn_lunar_lander/reporting/) | Independent metrics verification and report exports |
| [implementation-plan.md](documents/implementation-plan.md) | Phases, tasks, acceptance criteria, tests, and proposed commits |
| [System architecture](documents/system_architecture.drawio) | Editable diagram of the modules and data paths |
| [Overall flowchart](documents/overall_flowchart.drawio) | Editable training, validation, evaluation and reporting workflow |
| [architecture.md](documents/architecture.md) | System diagrams, wrapper order, data contracts, and experiment outputs |
| [code_analysis.md](documents/code_analysis.md) | Measured baseline results, performance diagnosis, and complexity refactor |
| [project/](documents/project/) | Bilingual descriptions of the observation, action, and reward |
| [requirement.md](documents/requirement.md) | Requirements, decisions, and future experiments |
| [conflict.md](documents/conflict.md) | Design decisions and scoring rules |
| [risk-assessment.md](documents/risk-assessment.md) | Project risks and mitigation plans |
| [future-work.md](documents/future-work.md) | Implemented-but-untested options and remaining experiments |
| [hyperparameters.md](documents/hyperparameters.md) | 19 approved baseline settings and stopping rules |
| [algorithm.md](documents/algorithm.md) | DQN study guide and training logic |
| [presentation.md](documents/presentation.md) | Presentation outline and optional technical notes |
| [smoke_test.py](smoke_test.py) | Base environment and dependency checks |
| [pyproject.toml](pyproject.toml), [uv.lock](uv.lock) | Project dependencies and locked versions |
| [requirements.txt](requirements.txt) | Runtime dependency export |

## Contributor workflows

- [Start here when taking over the project](ai-workflow/agent-handoff.md)
- [Requirements, conflicts, and risks](ai-workflow/requirement-workflow.md)
- [Development and dependencies](ai-workflow/development-workflow.md)
- [Testing and validation](ai-workflow/testing-workflow.md)
- [Model evaluation and reporting](ai-workflow/evaluation-workflow.md)
- [General rules and Conventional Commits](ai-workflow/general-workflow.md)

## Installation

With uv and Python 3.12.x, run these commands from the repository root.

```bash
uv sync --locked
uv run poe check
```

## Start training with both dashboards

Run `uv run poe start` or `uv run main.py start` to train and open the web viewer and TensorBoard in two tabs. The viewer follows this run. TensorBoard scans the parent directory for all runs. The terminal prints both URLs, including fallback ports. Use any training options and add `--no-browser` for a headless session. Both services stop when training ends or you press Ctrl+C.

## Application entry point

[main.py](main.py) forwards arguments to [src/app.py](src/app.py), which selects a command and runs it from the project root. [logging.py](src/dqn_lunar_lander/config/logging/logging.py) coordinates task execution with separate modules for terminal output (`console.py`), timestamped logs (`file.py`) and episode summaries (`progress.py`). [scripts/run_logged.py](scripts/run_logged.py) delegates developer tasks to the same logger. Training CSV and TensorBoard metrics remain in [training/logs.py](src/dqn_lunar_lander/training/logs.py).

Run `uv run main.py` to list commands. In PyCharm, run `main.py` with the project interpreter and enter a command such as `train --max-episodes 10` in **Script parameters**. Running without arguments displays help and leaves experiments untouched.

```sh
uv run main.py config
uv run main.py train --help
uv run main.py train --max-episodes 10
uv run main.py analyze --run-dir experiments/your-run-id --pairs 0
```

The application commands below also work through `main.py` by replacing `uv run poe` with `uv run main.py`. Both routes use project-relative paths and the same task logs. Developer tasks (`lint`, `test`, `smoke`, `check`) remain available through Poe.

Training and evaluation always display live episode progress and save it to the task log.

## Live checkpoint viewer

Start training with `uv run poe train`. In another terminal run `uv run poe watch` for the newest experiment, or select a saved run explicitly.

```sh
uv run main.py watch --run-dir experiments/your-run-id --checkpoint best
uv run poe watch --web --port 8765
```

Open [the local viewer](http://127.0.0.1:8765) in browser mode. Desktop mode uses Pygame. The viewer stays on the selected run and checks for a newer checkpoint between flights. It waits for the first save when necessary. Select `--checkpoint latest` (default) to follow periodic saves or `--checkpoint best` to follow validation improvements. Use `--speed 4` to advance four simulation steps per frame.

| Controls | Action |
|---|---|
| Space | Pause or resume |
| N | Skip to the next flight |
| 1 / 2 / 4 | Select playback speed |
| B / L | Start a new flight with best or latest weights |
| Esc | Close the viewer or stop the local viewer server |

The viewer runs a separate greedy policy with paired left/right targets and diagnostic seeds outside the official and validation schedules. The counters include only completed preview flights and reset when the loaded checkpoint changes. Skipping a flight does not count as failure. Training continues independently.

### Flight history and action replay

Open `uv run poe watch --web` and select a completed flight from **Flight history**. The list ranks by total reward, with reverse and newest-first options. Filter by training or live preview, outcome, target side and episode number. Click **Return to live** to follow the checkpoint again. The action label shows the most recent applied command, including during replay.

Each run stores completed training and viewer flights in `logs/flights.sqlite3`, even when the viewer is closed during training. Each record contains the seed, target, outcome, reward and one byte per action. Replays use the saved configuration and action sequence, including exploratory decisions. They never update training or preview scores. Keep the database with its run directory and use the same physics dependencies. Older runs without the database have no replay list until new flights are saved.

### Best-checkpoint clips

Each time CLI training saves a new best model, a separate CPU worker records two MP4s in `experiments/<run-id>/videos/progress/`. Both sides use the same fixed preview seed across checkpoints. The clips include failures and are excluded from official results and submission quotas. Encoding uses additional CPU and disk space. The training command waits for queued videos before exiting. Use `uv run poe train --no-record-best` to disable recording.

## TensorBoard

Run `uv run poe tensorboard` or `uv run main.py tensorboard` from the project root. Open [localhost:6006](http://localhost:6006) and select runs in the sidebar. Both commands scan `experiments/` recursively for event files, including `<run-id>/logs/tensorboard/`. CSV-only runs have no TensorBoard curves. Use `--port 6007` if needed. Stop the server with Ctrl+C.

## Tasks and log files

| Command | Purpose |
|---|---|
| `uv run poe --help` | List available tasks |
| `uv run poe start` | Train with both dashboards |
| `uv run poe watch` | Watch independent flights using the latest checkpoint |
| `uv run poe tensorboard` | Compare all experiment runs with TensorBoard events |
| `uv run poe lint` | Run Ruff, including a maximum McCabe complexity of 8 per function |
| `uv run poe config` | Validate all seven configuration files |
| `uv run poe environment` | Preflight the wrapped two-zone environment |
| `uv run poe test` | Run pytest under tests/ |
| `uv run poe smoke` | Check the original Gymnasium environment |
| `uv run poe check` | Run lint, config, environment preflight, tests, and smoke in order, stopping at first failure |
| `uv run poe train --max-episodes 100` | Train a bounded run; the configuration and run snapshot hold the effective budget |
| `uv run poe train --resume experiments/your-run-id` | Resume the latest checkpoint in an existing run |
| `uv run poe evaluate --run-dir experiments/your-run-id --record-videos` | Run the fixed 20-case evaluation and record clips |
| `uv run poe record --run-dir experiments/your-run-id` | Fill missing clip quotas using separate demos (up to 25 attempts) |
| `uv run poe analyze --run-dir experiments/your-run-id` | Inspect landing positions and target sensitivity in a separate diagnostic report |
| `uv run poe report --run-dir experiments/your-run-id` | Verify raw results and export reports |

Each executed subtask prints its log path and mirrors stdout and stderr to `logs/<task>-<UTC timestamp>.log`. Files include the exit code on completion and are ignored by Git. A successful check creates five separate log files. Install the dev group with the default `uv sync --locked` to use Poe.

The smoke test checks the original eight observations, four actions, a PyTorch layer, and temporary MP4 and PNG exports. It deletes the sample files on exit. A passing run prints `OK: LunarLander-v3, 4 actions, PyTorch, MP4 and PNG`.

## Environment modification

The baseline uses one continuous flat surface with two marked zones and a non-target center. The environment factory assigns a target; wrappers augment observations, classify landings, adjust rewards once, and validate transitions. During training, each reset selects either side independently with probability 0.5. The target stays fixed until the episode ends.

| Target | Center | Inclusive x interval |
|---|---:|---|
| Left | −0.30 | [−0.45, −0.15] |
| Right | +0.30 | [0.15, 0.45] |

Use Box2D sleep to confirm rest after ruling out crashes and horizontal exits. A timeout alone is a failure. Success requires the lander to rest on both legs with its center inside the assigned zone. Absolute tilt must be at most 10°, and absolute horizontal, vertical, and angular velocities must each be at most 0.10 in observation units. Crashes fail. Keep Gymnasium’s original reward and add 200 once for success or subtract 100 once for a non-crash landing outside the assigned zone even when unsafe.

## DQN architecture

The baseline appends `target_x` at index 8 to form a nine-element float32 observation. `relative_x` appends `target_x - x`; Extra B separately appends `takeoff_progress` only for ground-start runs. The input dimension resolves from the enabled feature list. Select standard or Double DQN with `dqn.algorithm`. Both use two fully connected layers of 128 units each with ReLU and four linear Q-values. See [algorithm.md](documents/algorithm.md) for replay and target updates.

## Configuration guide

Run `uv run poe config` from the repository root. The seven files implement the [approved baseline](documents/hyperparameters.md) and optional Extra B settings. `environment.max_episode_steps` limits steps in each episode (default 1,000); `training.max_minutes` limits wall-clock time for the overall run. The historical evaluation run used a 3,000-episode / 90-minute budget; new runs use the effective settings shown in their saved configuration snapshot. Early stopping is disabled in the baseline configuration.

| File | Settings |
|---|---|
| [environment.yaml](configs/environment.yaml) | Zones, starting mode, and landing thresholds |
| [reward.yaml](configs/reward.yaml) | Landing shaping, terminal adjustments, and optional precision settings |
| [dqn.yaml](configs/dqn.yaml) | Network and learning settings |
| [training.yaml](configs/training.yaml) | Training budget, exploration, and seeds |
| [evaluation.yaml](configs/evaluation.yaml) | Official 10 + 10 split, greedy policy, and schedule filename |
| [video.yaml](configs/video.yaml) | Output resolution and overlays |
| [extra_b.yaml](configs/extra_b.yaml) | Ground spawn, takeoff criteria, progress observation, and pre-takeoff reward |

The loader uses PyYAML SafeLoader with duplicate-key detection. Pydantic rejects unknown settings, invalid ranges, and incompatible dimensions. Training and evaluation settings share one snapshot. Use the training exploration schedule during training and the saved zero epsilon for evaluation. The master seed generates separate named streams for validation and official evaluation.

```python
from dqn_lunar_lander.config import ConfigManager

config = ConfigManager.load("configs")
seeds = config.training.seed_map()
ConfigManager.save_snapshot(config, "experiments/run_001")
restored = ConfigManager.restore("experiments/run_001", requested=config)
```

Use a fresh run directory for each snapshot. To compare a candidate configuration with a saved run, use `uv run poe config --config-dir configs --snapshot experiments/run_001`. This verifies the SHA-256 list before loading saved values. To restore the snapshot independently of current defaults, omit the Python API's `requested` argument.

## Training instructions

The code supports independent `target_relative` reward shaping (B), signed `relative_x` input (C), and Double DQN. Ground takeoff is isolated as Extra B; start it with `uv run poe train --extra_b` (or `uv run poe start --extra_b`). Extra B rewards new episode-high altitude only while in the center area, confirmed takeoff, and reaching the center-height goal, while applying configurable penalties for standing still on the ground and flying above the configured altitude. These options need controlled runs before claiming a performance improvement. Use [independent experiment switches](documents/project/config-guide.md#independent-experiment-switches), run `uv run poe config`, and start each configuration in a separate run directory.

Training runs first validate the wrapped environment and save an immutable configuration snapshot, seed map, dependency/hardware manifest, and separate validation/evaluation schedules. Episode CSV, rolling diagnostics, TensorBoard, warnings, and atomic latest/best/numbered checkpoints are stored under the run directory. Resume with `--resume <run-directory>`; configuration mismatches are rejected.

## Evaluation instructions

The evaluator loads a frozen checkpoint, uses ε = 0, and runs the saved 10-left/10-right schedule with reset seeds disjoint from validation. It writes one official CSV row per episode and refuses to overwrite an existing results file.

## Video recording instructions

The optional video route captures H.264 MP4 at 1280 × 720 and the environment's native frame rate, preserves aspect ratio, and overlays episode ID, assigned side, cumulative reward, and outcome. The recorder selects valid evaluation successes first, then uses separate greedy demo attempts to fill the five-clip quota (at least two per side, maximum 25 demos). Demo rows never enter official metrics.

## Experiment results

The documented baseline run is `20261216T123423Z-1ca14825`: 3,000 episodes and 922,005 training steps. Its frozen 20-case evaluation had 1 target success (1/10 left, 0/10 right); see the [code analysis](documents/code_analysis.md) for measured outcomes and limitations. The run directory is not present in this checkout. Treat the single run and 20 evaluation cases as limited evidence, not a definitive diagnosis.

## Future work

Ground takeoff and Double DQN are implemented as selectable options but need controlled performance evaluation. `target_relative` shaping and `relative_x` are also implemented but not performance-validated. Remaining candidates include multi-seed evaluation, `target_y`, alternative reward/landing criteria, dueling or wider networks, and richer video overlays. See the [future-work register](documents/future-work.md) for scope and status.
