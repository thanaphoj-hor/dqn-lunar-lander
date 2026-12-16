import gymnasium as gym

from dqn_lunar_lander.config.schemas.extra_b import ExtraBConfig


class ExtraBRewardWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, config: ExtraBConfig):
        super().__init__(env)
        self._config = config

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        extra_b = dict(info.get("extra_b", {}))
        adjustment = 0.0
        if extra_b.get("sleep_terminated", False):
            base_reward = float(info["base_reward"])
            replacement = self._config.pre_takeoff_sleep_reward
            sleep_adjustment = replacement - base_reward
            reward += sleep_adjustment
            info["base_reward"] = replacement
            extra_b["sleep_reward_adjustment"] = sleep_adjustment
        if extra_b.get("takeoff_confirmed", False):
            adjustment += self._config.takeoff_bonus
        if extra_b.get("center_height_confirmed", False):
            adjustment += self._config.center_height_bonus
        if extra_b.get("stationary_on_ground", False):
            adjustment += self._config.stationary_penalty_per_step
        reward += adjustment
        info["shaping_correction"] = (
            float(info["shaping_correction"]) + adjustment
        )
        info["extra_b_adjustment"] = adjustment
        info["total_reward"] = reward
        info["extra_b"] = extra_b
        return observation, reward, terminated, truncated, info
