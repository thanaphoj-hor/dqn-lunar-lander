import gymnasium as gym
import numpy as np

from .contracts import EpisodeContext


class TargetObservationWrapper(gym.ObservationWrapper):
    def __init__(self, env: gym.Env, *, relative_x: bool = False):
        self.relative_x = relative_x
        super().__init__(env)
        base_space = env.observation_space
        if (
            not isinstance(base_space, gym.spaces.Box)
            or base_space.shape != (8,)
            or base_space.dtype != np.dtype(np.float32)
        ):
            raise ValueError("target observations require eight float32 base values")
        low, high = [-1.0], [1.0]
        if relative_x:
            low.append(-1.0 - float(base_space.high[0]))
            high.append(1.0 - float(base_space.low[0]))
        self.observation_space = gym.spaces.Box(
            low=np.concatenate((base_space.low, np.array(low, dtype=np.float32))),
            high=np.concatenate((base_space.high, np.array(high, dtype=np.float32))),
            dtype=np.float32,
        )

    def observation(self, observation: np.ndarray) -> np.ndarray:
        if observation.shape != (8,) or observation.dtype != np.dtype(np.float32):
            raise ValueError("base observation must have shape (8,) and dtype float32")
        context = self.env.current_context
        if not isinstance(context, EpisodeContext):
            raise TypeError("an episode must have a target context before observation")
        result = np.empty(self.observation_space.shape, dtype=np.float32)
        result[:8] = observation
        result[8] = np.float32(context.target_x)
        if self.relative_x:
            result[9] = result[8] - result[0]
        return result
