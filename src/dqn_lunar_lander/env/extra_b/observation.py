import gymnasium as gym
import numpy as np
from gymnasium.envs.box2d.lunar_lander import (
    FPS,
    LEG_DOWN,
    SCALE,
    VIEWPORT_H,
    VIEWPORT_W,
)


def ground_observation(base_env) -> np.ndarray:
    world_width = VIEWPORT_W / SCALE
    world_height = VIEWPORT_H / SCALE
    position = base_env.lander.position
    velocity = base_env.lander.linearVelocity
    return np.asarray(
        [
            (position.x - world_width / 2) / (world_width / 2),
            (position.y - (base_env.helipad_y + LEG_DOWN / SCALE))
            / (world_height / 2),
            velocity.x * (world_width / 2) / FPS,
            velocity.y * (world_height / 2) / FPS,
            base_env.lander.angle,
            20.0 * base_env.lander.angularVelocity / FPS,
            float(base_env.legs[0].ground_contact),
            float(base_env.legs[1].ground_contact),
        ],
        dtype=np.float32,
    )


class TakeoffProgressObservationWrapper(gym.ObservationWrapper):
    def __init__(self, env: gym.Env, takeoff):
        super().__init__(env)
        self._takeoff = takeoff
        if not isinstance(self.observation_space, gym.spaces.Box):
            raise TypeError("takeoff progress requires a Box observation space")
        self.observation_space = gym.spaces.Box(
            low=np.concatenate(
                (self.observation_space.low, np.asarray([0.0], dtype=np.float32))
            ),
            high=np.concatenate(
                (self.observation_space.high, np.asarray([1.0], dtype=np.float32))
            ),
            dtype=np.float32,
        )

    def observation(self, observation: np.ndarray) -> np.ndarray:
        return np.concatenate(
            (
                observation,
                np.asarray([self._takeoff.progress], dtype=np.float32),
            )
        )
