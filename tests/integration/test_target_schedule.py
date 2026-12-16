from pathlib import Path

import numpy as np

from dqn_lunar_lander.config import ConfigManager
from dqn_lunar_lander.env import EnvironmentFactory, EpisodeCase, RunMode, TargetSide

ROOT = Path(__file__).resolve().parents[2]


def test_target_observations_replay_a_balanced_schedule_without_resampling():
    config = ConfigManager.load(ROOT / "configs")
    factory = EnvironmentFactory(config, seed=42)
    first = factory.create(RunMode.EVALUATION)
    second = factory.create(RunMode.EVALUATION)
    cases = [
        EpisodeCase(
            episode_id=f"evaluation-{index:02d}",
            target_side=TargetSide.LEFT if index < 10 else TargetSide.RIGHT,
            reset_seed=1000 + index,
        )
        for index in range(20)
    ]
    try:
        for case in cases:
            first_observation, first_info = first.reset(
                options={"episode_case": case}
            )
            second_observation, second_info = second.reset(
                options={"episode_case": case}
            )
            assert np.array_equal(first_observation, second_observation)
            assert first_observation.shape == (9,)
            assert first_observation.dtype == np.float32
            assert first_observation[8] == np.float32(
                first_info["episode_context"].target_x
            )
            assert first_info["episode_context"] == second_info["episode_context"]

            for action in (0, 0, 1):
                first_observation, *_ = first.step(action)
                second_observation, *_ = second.step(action)
                assert np.array_equal(first_observation, second_observation)
                assert first_observation[8] == np.float32(
                    first_info["episode_context"].target_x
                )
    finally:
        first.close()
        second.close()
