from math import hypot

import pytest

from dqn_lunar_lander.agent import DQNAgent
from dqn_lunar_lander.config import ConfigManager, ProjectConfig
from dqn_lunar_lander.env import EnvironmentFactory, EpisodeCase, TargetSide
from dqn_lunar_lander.training.checkpoint import verify_features


def offset(obs):
    x, y, target = map(float, (obs[0], obs[1], obs[8]))
    return 100 * (hypot(x, y) - hypot(target - x, y))


@pytest.mark.parametrize("relative", [False, True])
@pytest.mark.parametrize("shaping", ["original", "target_relative"])
def test_modes(tmp_path, relative, shaping):
    data = ConfigManager.load().model_dump()
    data["environment"]["relative_x"] = relative
    data["reward"]["shaping"] = shaping
    config = ProjectConfig.model_validate(data)
    ConfigManager.save_snapshot(config, tmp_path)
    assert ConfigManager.restore(tmp_path) == config
    env = EnvironmentFactory(config).create("test")
    try:
        agent = DQNAgent.from_environment(
            env, config.dqn, config.training, device="cpu", seed=1, exploration_seed=2
        )
        for side in TargetSide:
            obs, _ = env.reset(options={"episode_case": EpisodeCase("probe", side, 42)})
            assert obs.shape == (9 + int(relative),)
            assert env.observation_space.contains(obs)
            assert 0 <= agent.select_action(obs, epsilon=0) < 4
            initial = offset(obs)
            cumulative = 0
            while True:
                if relative:
                    assert obs[9] == obs[8] - obs[0]
                previous = obs
                obs, reward, done, timeout, info = env.step(0)
                correction = info["shaping_correction"]
                assert reward == pytest.approx(
                    info["base_reward"] + correction + info["landing_adjustment"]
                )
                if done or timeout:
                    assert correction == 0
                    break
                cumulative += correction
                if shaping == "original":
                    assert correction == 0
                else:
                    assert correction == pytest.approx(offset(obs) - offset(previous))
            if shaping == "target_relative":
                assert cumulative == pytest.approx(offset(previous) - initial)
                assert abs(cumulative) > 0.01
    finally:
        env.close()


def test_checkpoint_feature_compatibility():
    baseline = ConfigManager.load().environment.features
    expanded = (*baseline, "relative_x")
    verify_features({}, baseline)
    verify_features({"features": expanded}, expanded)
    with pytest.raises(ValueError, match="feature order"):
        verify_features({}, expanded)
    with pytest.raises(ValueError, match="feature order"):
        verify_features({"features": expanded[::-1]}, expanded)
