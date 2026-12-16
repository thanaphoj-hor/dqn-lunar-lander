# dqn-lunar-lander

## Project overview

Can a lander follow a randomly assigned target while landing safely? This solo DRL course project will train a standard DQN agent to land in either the left or right zone.

**Current status** — Configuration validation, snapshot restoration, and the base smoke test are available. The two-zone wrappers, training, evaluation, and presentation video pipeline are planned. No trained model or results are available yet.

## Project structure

| File | Purpose |
|---|---|
| [implementation-plan.md](documents/implementation-plan.md) | Phases, tasks, acceptance criteria, tests, and proposed commits |
| [architecture.md](documents/architecture.md) | System diagrams, wrapper order, data contracts, and experiment outputs |
| [requirement.md](documents/requirement.md) | Requirements, decisions, and future experiments |
| [conflict.md](documents/conflict.md) | Design decisions and scoring rules |
| [risk_assetment.md](documents/risk_assetment.md) | Project risks and mitigation plans |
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

## Tasks and log files

| Command | Purpose |
|---|---|
| `uv run poe --help` | List available tasks |
| `uv run poe lint` | Check Python code with Ruff |
| `uv run poe config` | Validate all six configuration files |
| `uv run poe test` | Run pytest under tests/ |
| `uv run poe smoke` | Check the original Gymnasium environment |
| `uv run poe check` | Run lint, config, test, and smoke in order, stopping at the first failure |

Each executed subtask prints its log path and mirrors stdout and stderr to `logs/<task>-<UTC timestamp>.log`. Files include the exit code on completion and are ignored by Git. A successful check creates four separate log files. Install the dev group with the default `uv sync --locked` to use Poe.

The smoke test checks the original eight observations, four actions, a PyTorch layer, and temporary MP4 and PNG exports. It deletes the sample files on exit. A passing run prints `OK: LunarLander-v3, 4 actions, PyTorch, MP4 and PNG`.

## Environment modification

The baseline uses one continuous flat surface with two marked zones and a non-target center. The planned wrappers assign a target, extend observations, check landings, and adjust rewards. During training, each reset selects either side independently with probability 0.5. The target stays fixed until the episode ends.

| Target | Center | Inclusive x interval |
|---|---:|---|
| Left | −0.30 | [−0.45, −0.15] |
| Right | +0.30 | [0.15, 0.45] |

Use Box2D sleep to confirm rest after ruling out crashes and horizontal exits. A timeout alone is a failure. Success requires the lander to rest on both legs with its center inside the assigned zone. Absolute tilt must be at most 10°, and absolute horizontal, vertical, and angular velocities must each be at most 0.10 in observation units. Crashes fail. Keep Gymnasium’s original reward and add 200 once for success or subtract 100 once for a non-crash landing outside the assigned zone even when unsafe.

## DQN architecture

Append `target_x` at index 8 to form a nine-element float32 observation. Use two fully connected layers of 128 units each with ReLU, then four linear Q-values for no thrust, left orientation thrust, main thrust, and right orientation thrust. Each network has 18,308 trainable parameters. See [algorithm.md](documents/algorithm.md) for replay and target updates.

## Configuration guide

Run `uv run poe config` from the repository root. The six files implement the [approved baseline](documents/hyperparameters.md) with a limit of 1,000 episodes or 90 minutes including validation, whichever comes first.

| File | Settings |
|---|---|
| [environment.yaml](configs/environment.yaml) | Zones, starting mode, and landing thresholds |
| [reward.yaml](configs/reward.yaml) | Landing bonus and penalty |
| [dqn.yaml](configs/dqn.yaml) | Network and learning settings |
| [training.yaml](configs/training.yaml) | Training budget, exploration, and seeds |
| [evaluation.yaml](configs/evaluation.yaml) | Official 10 + 10 split, greedy policy, and schedule filename |
| [video.yaml](configs/video.yaml) | Output resolution and overlays |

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

The training entry point is pending. Once implemented, validate the wrappers and DQN with pytest, run a short integration test, then train the airborne baseline. Log episode returns and landing outcomes to CSV and TensorBoard. Save the checkpoint and configuration together.

## Evaluation instructions

The evaluation entry point is pending. Load the frozen checkpoint and use ε = 0. Use one recorded seed to shuffle ten left and ten right assignments and generate reset seeds. Generate `evaluation_schedule.csv` once and reuse the saved episode IDs, targets, and reset seeds across models. Save one CSV row per episode as specified in EVL-02.

## Video recording instructions

The two-zone recorder is pending. Capture five successful landings, two per side and one on either side. Use evaluation clips first. Fill only missing slots with separately labeled demo episodes using the same frozen model at ε = 0. Keep demos out of all evaluation results. Export 720p MP4 at the native frame rate, preserving aspect ratio. Mark both zones, highlight the target, and show episode ID, target side, cumulative reward, and final outcome.

## Experiment results

No training or evaluation runs have been completed. Report raw returns, a trailing 100-episode mean with ±1 SD, and the six rates in REP-02. Export plots as 300 DPI PNG and PDF. For evaluation, report successes out of 20, per-side rates, their absolute gap in percentage points, and a landing outcome heatmap. Include the reward and episode-length statistics in EVL-02.

## Future work

Start Phase 2 only if time remains after baseline training, the 20 scheduled evaluations, all required plots, and five qualifying videos are complete. Require at least 14/20 successes overall (70%) and at least 6/10 on each side (60%). These are internal planning thresholds. Only the scheduled trials count. Phase 2 tests ground takeoff from the center. In this mode, require five consecutive steps with both legs clear and an observation height gain of at least 0.10 before checking landings. Later comparisons include alternative observations, landing thresholds, impact detection, target-based reward shaping, Double DQN, a dueling architecture, and wider hidden layers. See [requirement.md](documents/requirement.md) for the full list.
