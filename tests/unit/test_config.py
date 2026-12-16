from pathlib import Path

import pytest
from pydantic import ValidationError

from dqn_lunar_lander.config import ConfigManager, ProjectConfig

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def baseline():
    return ConfigManager.load(ROOT / "configs")


def test_approved_hyperparameters(baseline):
    env, net, train = baseline.environment, baseline.dqn, baseline.training
    assert (env.left_center, env.right_center, env.zone_width) == (-0.3, 0.3, 0.3)
    assert (env.max_tilt_degrees, env.max_abs_velocity) == (10, 0.1)
    assert env.horizontal_exit_limit == 1.0
    assert env.max_episode_steps >= 1
    assert (
        baseline.extra_b.enabled,
        baseline.extra_b.start_x,
        baseline.extra_b.takeoff_height_gain,
        baseline.extra_b.takeoff_consecutive_steps,
    ) == (False, 0.0, 0.1, 5)
    assert env.start_mode == "air" and env.terrain_check_seeds == 100
    assert (baseline.reward.success_bonus, baseline.reward.wrong_zone_adjustment) == (
        200,
        -100,
    )
    assert (net.input_dim, net.hidden_layers, net.output_dim) == (9, (128, 128), 4)
    assert (net.learning_rate, net.gamma) == (0.0005, 0.99)
    assert (net.replay_capacity, net.batch_size, net.warmup_steps) == (100000, 64, 5000)
    assert (
        net.update_every_steps,
        net.target_copy_every_updates,
        net.max_grad_norm,
    ) == (4, 500, 10)
    assert (
        train.epsilon_schedule,
        train.epsilon_start,
        train.epsilon_end,
        train.epsilon_decay_steps,
    ) == ("linear", 1, 0.05, 100000)
    assert (
        train.validation_episodes,
        train.validate_every_episodes,
        train.patience_checks,
    ) == (20, 50, 10)
    assert (train.max_episodes, train.max_minutes, train.master_seed) == (3000, 90, 42)
    assert train.early_stopping_enabled is False
    assert (
        train.warnings.safe_target_gap_pp,
        train.warnings.side_gap_pp,
        train.warnings.consecutive_windows,
    ) == (30, 25, 3)
    assert (
        train.warnings.window_episodes,
        train.warnings.min_assignments_per_side,
    ) == (100, 20)
    assert (
        train.benchmark_episodes,
        train.rolling_window,
        train.checkpoint_every_episodes,
    ) == (100, 100, 50)
    assert baseline.video.max_extra_attempts == 25
    assert baseline.evaluation.epsilon == 0
    assert baseline.evaluation.episodes == 20


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("environment.zone_width", 0.6),
        ("environment.left_center", -0.96),
        ("environment.left_probability", 0.6),
        ("environment.max_tilt_degrees", 90),
        ("environment.max_abs_velocity", 0),
        ("environment.max_episode_steps", 0),
        ("environment.horizontal_exit_limit", 0),
        ("environment.terrain", "elevated"),
        ("extra_b.takeoff_consecutive_steps", 0),
        ("reward.success_bonus", -1),
        ("reward.wrong_zone_adjustment", 0),
        ("dqn.gamma", 1.1),
        ("dqn.gamma", float("nan")),
        ("dqn.learning_rate", float("inf")),
        ("dqn.learning_rate", -0.1),
        ("dqn.batch_size", 0),
        ("dqn.batch_size", 5001),
        ("dqn.warmup_steps", 100001),
        ("dqn.input_dim", 10),
        ("dqn.output_dim", 3),
        ("dqn.hidden_layers", [128, 0]),
        ("dqn.optimizer", "sgd"),
        ("training.epsilon_start", 0.01),
        ("training.epsilon_end", 1.1),
        ("training.validation_episodes", 19),
        ("training.min_improvement_successes", 21),
        ("training.max_episodes", 25),
        ("training.max_minutes", "90"),
        ("training.max_minutes", True),
        ("training.warnings.min_assignments_per_side", 51),
        ("training.warnings.side_gap_pp", 101),
        ("training.unexpected", 1),
        ("evaluation.episodes", 21),
        ("evaluation.left_episodes", 11),
        ("evaluation.epsilon", 0.01),
        ("video.min_left", 1),
        ("video.required_clips", 4),
        ("video.max_extra_attempts", -1),
        ("video.preserve_aspect_ratio", False),
        ("video.preserve_aspect_ratio", 1),
        ("video.width", 720),
    ],
)
def test_invalid_values(baseline, path, value):
    data = baseline.model_dump(mode="json")
    *keys, field = path.split(".")
    node = data
    for key in keys:
        node = node[key]
    node[field] = value
    with pytest.raises(ValidationError):
        ProjectConfig.model_validate(data)


def test_feature_order(baseline):
    data = baseline.model_dump(mode="json")
    data["environment"]["features"].reverse()
    with pytest.raises(ValidationError, match="ordered baseline"):
        ProjectConfig.model_validate(data)


def test_extra_b_and_relative_x_extend_only_the_experiment_observation(baseline):
    data = baseline.model_dump(mode="json")
    data["extra_b"]["enabled"] = True
    data["environment"]["start_mode"] = "ground"
    data["environment"]["relative_x"] = True

    config = ProjectConfig.model_validate(data)

    assert config.dqn.input_dim == 11
    assert config.feature_names[-2:] == ("relative_x", "takeoff_progress")
    assert config.environment.features[-1] == "relative_x"


def test_config_is_frozen(baseline):
    with pytest.raises(ValidationError, match="frozen"):
        baseline.training.master_seed = 123
