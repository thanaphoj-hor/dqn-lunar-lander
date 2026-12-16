from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class TransitionBatch:
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_observations: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray

    def __len__(self) -> int:
        return len(self.actions)


class ReplayBuffer:
    def __init__(
        self,
        capacity: int,
        observation_shape: tuple[int, ...],
        *,
        seed: int | None = None,
        action_count: int | None = None,
    ):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if not observation_shape or any(size <= 0 for size in observation_shape):
            raise ValueError("observation_shape must contain positive dimensions")
        if action_count is not None and action_count <= 0:
            raise ValueError("action_count must be positive")
        self.capacity = capacity
        self.observation_shape = observation_shape
        self.action_count = action_count
        self.observations = np.empty(
            (capacity, *observation_shape),
            dtype=np.float32,
        )
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.next_observations = np.empty(
            (capacity, *observation_shape),
            dtype=np.float32,
        )
        self.terminated = np.empty(capacity, dtype=np.bool_)
        self.truncated = np.empty(capacity, dtype=np.bool_)
        self.size = 0
        self.position = 0
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.size

    def add(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
        truncated: bool,
    ) -> None:
        observation = self._validate_observation(observation, "observation")
        next_observation = self._validate_observation(
            next_observation,
            "next_observation",
        )
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise TypeError("action must be an integer")
        if action < 0 or (
            self.action_count is not None and action >= self.action_count
        ):
            raise ValueError("action is outside the configured action space")
        if not np.isfinite(reward):
            raise ValueError("reward must be finite")
        if not isinstance(terminated, (bool, np.bool_)) or not isinstance(
            truncated, (bool, np.bool_)
        ):
            raise TypeError("terminated and truncated must be boolean")

        index = self.position
        self.observations[index] = observation
        self.actions[index] = action
        self.rewards[index] = reward
        self.next_observations[index] = next_observation
        self.terminated[index] = terminated
        self.truncated[index] = truncated
        self.position = (index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> TransitionBatch:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if batch_size > self.size:
            raise ValueError(
                f"cannot sample {batch_size} transitions from {self.size} stored"
            )
        indices = self._rng.choice(self.size, size=batch_size, replace=False)
        return TransitionBatch(
            observations=self.observations[indices].copy(),
            actions=self.actions[indices].copy(),
            rewards=self.rewards[indices].copy(),
            next_observations=self.next_observations[indices].copy(),
            terminated=self.terminated[indices].copy(),
            truncated=self.truncated[indices].copy(),
        )

    def state_dict(self) -> dict:
        return {
            "capacity": self.capacity,
            "observation_shape": self.observation_shape,
            "action_count": self.action_count,
            "size": self.size,
            "position": self.position,
            "observations": self.observations.copy(),
            "actions": self.actions.copy(),
            "rewards": self.rewards.copy(),
            "next_observations": self.next_observations.copy(),
            "terminated": self.terminated.copy(),
            "truncated": self.truncated.copy(),
            "rng_state": self._rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict) -> None:
        expected = (self.capacity, self.observation_shape, self.action_count)
        actual = (
            state.get("capacity"),
            tuple(state.get("observation_shape", ())),
            state.get("action_count"),
        )
        if actual != expected:
            raise ValueError(f"replay configuration mismatch: expected {expected}, got {actual}")
        size = state.get("size")
        position = state.get("position")
        if not isinstance(size, int) or not 0 <= size <= self.capacity:
            raise ValueError("replay state has an invalid size")
        if not isinstance(position, int) or not 0 <= position < self.capacity:
            raise ValueError("replay state has an invalid write position")

        arrays = {
            "observations": (self.observations, np.float32, (self.capacity, *self.observation_shape)),
            "actions": (self.actions, np.int64, (self.capacity,)),
            "rewards": (self.rewards, np.float32, (self.capacity,)),
            "next_observations": (
                self.next_observations,
                np.float32,
                (self.capacity, *self.observation_shape),
            ),
            "terminated": (self.terminated, np.bool_, (self.capacity,)),
            "truncated": (self.truncated, np.bool_, (self.capacity,)),
        }
        prepared = {}
        for name, (_, dtype, shape) in arrays.items():
            value = np.asarray(state.get(name))
            if value.shape != shape or value.dtype != dtype:
                raise ValueError(f"replay state has invalid {name}")
            prepared[name] = value.copy()
        rng = np.random.default_rng()
        rng.bit_generator.state = state["rng_state"]
        for name, (destination, _, _) in arrays.items():
            destination[:] = prepared[name]
        self.size = size
        self.position = position
        self._rng = rng

    def _validate_observation(self, observation: np.ndarray, name: str) -> np.ndarray:
        value = np.asarray(observation)
        if value.shape != self.observation_shape or value.dtype != np.dtype(np.float32):
            raise ValueError(
                f"{name} must have shape {self.observation_shape} and dtype float32"
            )
        if not np.isfinite(value).all():
            raise ValueError(f"{name} must contain only finite values")
        return value
