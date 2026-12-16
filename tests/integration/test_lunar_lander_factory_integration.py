from pathlib import Path

import numpy as np

from dqn_lunar_lander.config import ConfigManager
from dqn_lunar_lander.env import EnvironmentFactory, RunMode

ROOT = Path(__file__).resolve().parents[2]


def test_factory_runs_real_lunar_lander_with_four_actions_and_target_observation():
    config = ConfigManager.load(ROOT / "configs")
    environment = EnvironmentFactory(config, seed=42).create(RunMode.TEST)
    try:
        observation, info = environment.reset(seed=123)
        assert environment.action_space.n == 4
        assert observation.shape == (9,)
        assert observation.dtype == np.float32
        assert info["episode_context"].reset_seed == 123
        assert observation[8] == np.float32(info["episode_context"].target_x)
    finally:
        environment.close()
