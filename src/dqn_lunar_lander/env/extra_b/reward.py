import gymnasium as gym

from dqn_lunar_lander.config.schemas.extra_b import ExtraBConfig


class ExtraBRewardWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, config: ExtraBConfig):
        super().__init__(env)
        self._config = config

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        flight = dict(info.get("extra_b", {}))
        cfg = self._config
        if flight.get("sleep_terminated"):
            replacement = cfg.pre_takeoff_sleep_reward
            flight["sleep_reward_adjustment"] = replacement - info["base_reward"]
            reward += flight["sleep_reward_adjustment"]
            info["base_reward"] = replacement

        components = self._components(flight)
        if flight.get("altitude_limit"):
            components = dict.fromkeys(components, 0.0)
            components["ceiling_correction"] = cfg.ceiling_reward - info["base_reward"]
            reward = cfg.ceiling_reward
            info["shaping_correction"] = components["ceiling_correction"]
        else:
            adjustment = sum(components.values())
            reward += adjustment
            info["shaping_correction"] += adjustment
        info["extra_b_adjustment"] = sum(components.values())
        info["total_reward"] = reward
        flight["height_progress_reward"] = components["height_progress_reward"]
        if "phase" in flight:
            flight["components"] = components
        info["extra_b"] = flight
        return observation, reward, terminated, truncated, info

    def _components(self, flight: dict) -> dict[str, float]:
        cfg = self._config
        # Legacy observations report raw y increments. Phase events report
        # fractions of the ground-to-milestone climb.
        scale = (
            cfg.ascent_budget if "phase" in flight else cfg.height_progress_reward_scale
        )
        return {
            "takeoff_reward": cfg.takeoff_bonus
            if flight.get("takeoff_confirmed")
            else 0.0,
            "center_reward": cfg.center_height_bonus
            if flight.get("center_height_confirmed")
            else 0.0,
            "height_progress_reward": scale * float(flight.get("height_progress", 0.0)),
            "stationary_penalty": cfg.stationary_penalty_per_step
            if flight.get("stationary_on_ground")
            else 0.0,
            "altitude_penalty": cfg.high_altitude_penalty_per_step
            if flight.get("high_altitude")
            else 0.0,
            "ceiling_correction": 0.0,
        }
