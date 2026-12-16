import gymnasium as gym
import numpy as np
import pytest
from gymnasium.envs.box2d.lunar_lander import SCALE, VIEWPORT_H

from dqn_lunar_lander.config import ConfigManager
from dqn_lunar_lander.env.extra_b import ExtraBRewardWrapper
from dqn_lunar_lander.env.extra_b.takeoff import TakeoffState, map_height_ratio


class SleepRewardEnv(gym.Env):
    def __init__(self, *, sleep_terminated, extra_b=None):
        self.action_space = gym.spaces.Discrete(1)
        self.observation_space = gym.spaces.Box(
            low=-1,
            high=1,
            shape=(1,),
            dtype=np.float32,
        )
        self.sleep_terminated = sleep_terminated
        self.extra_b_info = {"sleep_terminated": sleep_terminated, **(extra_b or {})}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(1, dtype=np.float32), {}

    def step(self, action):
        return np.zeros(1, dtype=np.float32), 12.0, False, False, {
            "base_reward": 12.0,
            "shaping_correction": 0.0,
            "landing_adjustment": 0.0,
            "total_reward": 12.0,
            "extra_b": self.extra_b_info,
        }


def test_takeoff_progress_requires_configured_consecutive_airborne_steps():
    extra_b = ConfigManager.load().extra_b.model_copy(
        update={"takeoff_height_gain": 0.1, "takeoff_consecutive_steps": 2}
    )
    state = TakeoffState(extra_b)
    state.reset(initial_height=0.0)
    observation = np.zeros(8, dtype=np.float32)
    observation[1] = 0.1

    assert not state.observe(observation)
    assert state.progress == 0.5
    assert not state.airborne

    observation[6] = 1.0
    state.observe(observation)
    assert state.progress == 0.0

    observation[6] = 0.0
    assert not state.observe(observation)
    assert state.observe(observation)
    assert state.airborne
    assert state.progress == 1.0
    assert not state.observe(observation)


def test_center_height_bonus_requires_airborne_center_reach_and_only_pays_once():
    extra_b = ConfigManager.load().extra_b
    state = TakeoffState(extra_b)
    state.reset(initial_height=0.0)
    observation = np.zeros(8, dtype=np.float32)
    observation[1] = extra_b.takeoff_height_gain

    ground_y = 5.0
    world_top = VIEWPORT_H / SCALE
    target_y = ground_y + extra_b.center_height_ratio * (world_top - ground_y)
    height_ratio = map_height_ratio(target_y, ground_y)
    assert not state.observe_center_height(
        x=0.0,
        height_ratio=height_ratio,
        center_x_tolerance=0.15,
    )

    for _ in range(extra_b.takeoff_consecutive_steps):
        state.observe(observation)

    assert not state.observe_center_height(
        x=0.16,
        height_ratio=height_ratio,
        center_x_tolerance=0.15,
    )
    assert state.observe_center_height(
        x=0.0,
        height_ratio=height_ratio,
        center_x_tolerance=0.15,
    )
    assert not state.observe_center_height(
        x=0.0,
        height_ratio=height_ratio,
        center_x_tolerance=0.15,
    )


def test_height_progress_reward_only_pays_for_new_episode_highs():
    state = TakeoffState(ConfigManager.load().extra_b)
    state.reset(initial_height=0.0)
    observation = np.zeros(8, dtype=np.float32)

    observation[1] = 0.1
    assert state.observe_height_progress(
        observation,
        center_x_tolerance=0.15,
    ) == pytest.approx(0.1)
    observation[1] = 0.05
    assert state.observe_height_progress(
        observation,
        center_x_tolerance=0.15,
    ) == 0.0
    observation[1] = 0.1
    assert state.observe_height_progress(
        observation,
        center_x_tolerance=0.15,
    ) == 0.0
    observation[1] = 0.2
    assert state.observe_height_progress(
        observation,
        center_x_tolerance=0.15,
    ) == pytest.approx(0.1)

    observation[0] = 0.3
    observation[1] = 0.3
    assert state.observe_height_progress(
        observation,
        center_x_tolerance=0.15,
    ) == 0.0


def test_high_altitude_only_triggers_above_configured_ratio_after_takeoff():
    extra_b = ConfigManager.load().extra_b
    state = TakeoffState(extra_b)
    state.reset(initial_height=0.0)

    assert not state.is_high_altitude(0.9)
    observation = np.zeros(8, dtype=np.float32)
    observation[1] = extra_b.takeoff_height_gain
    for _ in range(extra_b.takeoff_consecutive_steps):
        state.observe(observation)

    assert not state.is_high_altitude(extra_b.max_altitude_ratio)
    assert state.is_high_altitude(extra_b.max_altitude_ratio + 0.001)


def test_extra_b_reward_replaces_only_the_configured_prelaunch_sleep_reward():
    config = ConfigManager.load()
    wrapper = ExtraBRewardWrapper(
        SleepRewardEnv(sleep_terminated=True),
        config.extra_b,
    )

    _, reward, _, _, info = wrapper.step(0)

    assert reward == config.extra_b.pre_takeoff_sleep_reward
    assert info["base_reward"] == config.extra_b.pre_takeoff_sleep_reward
    assert info["total_reward"] == reward
    assert info["extra_b"]["sleep_reward_adjustment"] == -12.0


def test_extra_b_reward_does_not_change_non_sleep_steps():
    config = ConfigManager.load()
    wrapper = ExtraBRewardWrapper(
        SleepRewardEnv(sleep_terminated=False),
        config.extra_b,
    )

    _, reward, _, _, info = wrapper.step(0)

    assert reward == 12.0
    assert info["base_reward"] == 12.0
    assert "sleep_reward_adjustment" not in info["extra_b"]


def test_extra_b_stationary_penalty_is_applied_each_timestep():
    config = ConfigManager.load()
    wrapper = ExtraBRewardWrapper(
        SleepRewardEnv(
            sleep_terminated=False,
            extra_b={"stationary_on_ground": True},
        ),
        config.extra_b,
    )

    for _ in range(2):
        _, reward, _, _, info = wrapper.step(0)
        expected = 12.0 + config.extra_b.stationary_penalty_per_step
        assert reward == expected
        assert info["shaping_correction"] == config.extra_b.stationary_penalty_per_step
        assert info["extra_b_adjustment"] == config.extra_b.stationary_penalty_per_step
        assert info["total_reward"] == reward


def test_extra_b_takeoff_bonus_is_recorded_as_a_one_time_adjustment():
    config = ConfigManager.load()
    wrapper = ExtraBRewardWrapper(
        SleepRewardEnv(
            sleep_terminated=False,
            extra_b={"takeoff_confirmed": True},
        ),
        config.extra_b,
    )

    _, reward, _, _, info = wrapper.step(0)

    assert reward == 22.0
    assert info["shaping_correction"] == 10.0
    assert info["extra_b_adjustment"] == 10.0
    assert info["total_reward"] == reward


def test_extra_b_center_height_bonus_is_recorded_as_an_adjustment():
    config = ConfigManager.load()
    wrapper = ExtraBRewardWrapper(
        SleepRewardEnv(
            sleep_terminated=False,
            extra_b={"center_height_confirmed": True},
        ),
        config.extra_b,
    )

    _, reward, _, _, info = wrapper.step(0)

    assert reward == 12.0 + config.extra_b.center_height_bonus
    assert info["shaping_correction"] == config.extra_b.center_height_bonus
    assert info["extra_b_adjustment"] == config.extra_b.center_height_bonus
    assert info["total_reward"] == reward


def test_extra_b_reward_wrapper_rewards_height_progress():
    config = ConfigManager.load()
    wrapper = ExtraBRewardWrapper(
        SleepRewardEnv(
            sleep_terminated=False,
            extra_b={"height_progress": 0.1},
        ),
        config.extra_b,
    )

    _, reward, _, _, info = wrapper.step(0)

    expected = 12.0 + config.extra_b.height_progress_reward_scale * 0.1
    assert reward == expected
    assert info["extra_b"]["height_progress_reward"] == pytest.approx(
        config.extra_b.height_progress_reward_scale * 0.1
    )
    assert info["extra_b_adjustment"] == pytest.approx(expected - 12.0)
    assert info["shaping_correction"] == pytest.approx(expected - 12.0)


def test_extra_b_high_altitude_penalty_is_applied_each_timestep():
    config = ConfigManager.load()
    wrapper = ExtraBRewardWrapper(
        SleepRewardEnv(
            sleep_terminated=False,
            extra_b={"high_altitude": True},
        ),
        config.extra_b,
    )

    for _ in range(2):
        _, reward, _, _, info = wrapper.step(0)
        assert reward == 12.0 + config.extra_b.high_altitude_penalty_per_step
        assert info["extra_b_adjustment"] == config.extra_b.high_altitude_penalty_per_step
