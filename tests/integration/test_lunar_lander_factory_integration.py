from pathlib import Path

import numpy as np

from dqn_lunar_lander.config import ConfigManager
from dqn_lunar_lander.env import EnvironmentFactory, RunMode
from dqn_lunar_lander.env.contracts import StartMode
from dqn_lunar_lander.training.__main__ import _load_config

ROOT = Path(__file__).resolve().parents[2]


def test_factory_runs_real_lunar_lander_with_four_actions_and_target_observation():
    config = ConfigManager.load(ROOT / "configs")
    environment = EnvironmentFactory(config, seed=42).create(RunMode.TEST)
    try:
        assert (
            environment.get_wrapper_attr("_max_episode_steps")
            == config.environment.max_episode_steps
        )
        observation, info = environment.reset(seed=123)
        assert environment.action_space.n == 4
        assert observation.shape == (9,)
        assert observation.dtype == np.float32
        assert info["episode_context"].reset_seed == 123
        assert observation[8] == np.float32(info["episode_context"].target_x)
    finally:
        environment.close()


def test_factory_applies_configured_episode_step_limit():
    config = ConfigManager.load(ROOT / "configs")
    environment_config = config.environment.model_copy(
        update={"max_episode_steps": 321}
    )
    config = config.model_copy(update={"environment": environment_config})
    environment = EnvironmentFactory(config, seed=42).create(RunMode.TEST)
    try:
        assert environment.get_wrapper_attr("_max_episode_steps") == 321
        assert environment.spec.max_episode_steps == 321
    finally:
        environment.close()


def test_extra_b_starts_on_flat_ground_and_latches_after_takeoff():
    config = _load_config(ROOT / "configs", precision=False, extra_b=True)
    environment = EnvironmentFactory(config, seed=42).create(RunMode.TEST)
    try:
        observation, info = environment.reset(seed=123)
        assert info["episode_context"].start_mode is StartMode.GROUND
        assert observation.shape == (config.dqn.input_dim,)
        assert observation[6:8].tolist() == [1.0, 1.0]
        assert observation[-1] == 0.0

        _, reward, terminated, truncated, info = environment.step(0)
        assert info["extra_b"]["stationary_on_ground"]
        assert info["extra_b_adjustment"] == (
            config.extra_b.stationary_penalty_per_step
            + info["extra_b"]["height_progress_reward"]
        )
        assert reward == info["total_reward"]
        assert not terminated
        assert not truncated

        for _ in range(config.extra_b.takeoff_consecutive_steps + 40):
            observation, reward, terminated, truncated, info = environment.step(2)
            if info["extra_b"]["airborne"]:
                break
            assert not terminated
            assert not truncated
        else:
            raise AssertionError("configured takeoff criteria were not reached")

        assert info["extra_b"]["takeoff_confirmed"]
        assert info["extra_b_adjustment"] == (
            config.extra_b.takeoff_bonus
            + info["extra_b"]["height_progress_reward"]
        )
        assert reward == info["total_reward"]
        assert observation[-1] == 1.0
        assert info["landing_decision"].status.value == "in_progress"
    finally:
        environment.close()
