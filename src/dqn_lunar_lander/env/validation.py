import math

import gymnasium as gym
import numpy as np

from dqn_lunar_lander.config.schemas.reward import RewardConfig

from .contracts import EpisodeContext, EpisodeStatus, LandingDecision


class EnvironmentValidationError(RuntimeError):
    pass


class ValidationWrapper(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        reward: RewardConfig,
        input_dim: int = 9,
        feature_names: tuple[str, ...] | None = None,
    ):
        self._reward = reward
        self._feature_names = feature_names
        super().__init__(env)
        if feature_names is not None and len(feature_names) != input_dim:
            raise EnvironmentValidationError(
                "observation feature metadata does not match input dimension"
            )
        if not isinstance(self.action_space, gym.spaces.Discrete) or (
            self.action_space.n != 4 or self.action_space.start != 0
        ):
            raise EnvironmentValidationError(
                "wrapped environment must expose discrete actions 0–3"
            )
        if (
            not isinstance(self.observation_space, gym.spaces.Box)
            or self.observation_space.shape != (input_dim,)
            or self.observation_space.dtype != np.dtype(np.float32)
        ):
            raise EnvironmentValidationError(
                f"wrapped environment must expose {input_dim} float32 observations"
            )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        observation, info = self.env.reset(seed=seed, options=options)
        info = dict(info)
        context = self.get_wrapper_attr("current_context")
        if not isinstance(context, EpisodeContext):
            raise EnvironmentValidationError("reset did not create an episode context")
        if info.get("episode_context") != context:
            raise EnvironmentValidationError("reset context differs from episode state")
        self._validate_observation(observation, context, stage="reset")
        return observation, info

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(
                f"invalid action {action!r}; expected an integer from 0 to 3"
            )

        observation, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        context = self.get_wrapper_attr("current_context")
        self._validate_observation(observation, context, stage="step")
        decision = info.get("landing_decision")
        if not isinstance(decision, LandingDecision):
            raise EnvironmentValidationError("step is missing a landing decision")
        ended = terminated or truncated
        if (decision.status is EpisodeStatus.IN_PROGRESS) == ended:
            raise EnvironmentValidationError(
                "landing decision status disagrees with episode termination"
            )
        self._validate_decision(decision)
        self._validate_reward(reward, info)
        return observation, reward, terminated, truncated, info

    def _validate_observation(
        self,
        observation: np.ndarray,
        context: EpisodeContext,
        *,
        stage: str,
    ) -> None:
        if not isinstance(observation, np.ndarray):
            raise EnvironmentValidationError(
                f"{stage} observation must be a NumPy array"
            )
        if (
            observation.shape != self.observation_space.shape
            or observation.dtype != np.dtype(np.float32)
        ):
            raise EnvironmentValidationError(
                f"{stage} observation must have shape {self.observation_space.shape} and dtype float32"
            )
        if not np.isfinite(observation).all():
            raise EnvironmentValidationError(
                f"{stage} observation contains non-finite values"
            )
        self._validate_optional_features(observation)
        if observation[8] != np.float32(context.target_x):
            raise EnvironmentValidationError(
                f"{stage} target feature {observation[8]} does not match "
                f"episode target {np.float32(context.target_x)}"
            )

    def _validate_optional_features(self, observation: np.ndarray) -> None:
        if self._feature_names is not None and "relative_x" in self._feature_names:
            relative_index = self._feature_names.index("relative_x")
            if observation[relative_index] != observation[8] - observation[0]:
                raise EnvironmentValidationError("relative_x must equal target_x - x")
        if self._feature_names is not None and "takeoff_progress" in self._feature_names:
            progress_index = self._feature_names.index("takeoff_progress")
            expected_progress = np.float32(self.get_wrapper_attr("progress"))
            if observation[progress_index] != expected_progress:
                raise EnvironmentValidationError(
                    "takeoff_progress does not match the extra_b takeoff state"
                )

    def _validate_decision(self, decision: LandingDecision) -> None:
        adjustment = decision.reward_adjustment
        if not math.isfinite(adjustment):
            raise EnvironmentValidationError("landing adjustment must be finite")
        if decision.crash and (decision.target_success or decision.safe_landing):
            raise EnvironmentValidationError(
                "crash decision cannot be safe or successful"
            )
        if decision.target_success and (
            not decision.safe_landing or decision.wrong_zone_landing
        ):
            raise EnvironmentValidationError("target success has inconsistent flags")
        precision = decision.precision_adjustment
        expected = self._expected_adjustment(decision)
        if adjustment != expected + precision:
            raise EnvironmentValidationError("incorrect landing reward adjustment")

    def _expected_adjustment(self, decision: LandingDecision) -> float:
        precision = decision.precision_adjustment
        if decision.status is EpisodeStatus.IN_PROGRESS or decision.crash:
            expected = 0.0
        elif decision.wrong_zone_landing:
            expected = self._reward.wrong_zone_adjustment
        else:
            expected = self._reward.success_bonus if decision.target_success else 0.0
        if precision:
            if (
                not self._reward.precision_enabled
                or decision.wrong_zone_landing
                or decision.crash
                or decision.status is EpisodeStatus.IN_PROGRESS
            ):
                raise EnvironmentValidationError("unexpected precision adjustment")
            if precision != self._reward.precision_penalty and not (
                decision.target_success and precision == self._reward.precision_bonus
            ):
                raise EnvironmentValidationError("invalid precision adjustment")
        return expected

    @staticmethod
    def _validate_reward(reward: float, info: dict) -> None:
        required = (
            "base_reward",
            "shaping_correction",
            "landing_adjustment",
            "total_reward",
        )
        if any(key not in info for key in required):
            raise EnvironmentValidationError("step is missing reward components")
        values = (float(reward), *(float(info[key]) for key in required))
        if not all(math.isfinite(value) for value in values):
            raise EnvironmentValidationError("reward components must be finite")
        actual, base_reward, correction, adjustment, total = values
        if not math.isclose(
            base_reward + correction + adjustment, total, rel_tol=0, abs_tol=1e-6
        ):
            raise EnvironmentValidationError(
                "base reward and adjustment do not sum to total"
            )
        if not math.isclose(actual, total, rel_tol=0, abs_tol=1e-6):
            raise EnvironmentValidationError(
                "returned reward differs from recorded total"
            )
