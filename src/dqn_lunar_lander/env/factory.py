from collections.abc import Callable

import gymnasium as gym
import numpy as np

from dqn_lunar_lander.config.validator import ProjectConfig

from .contracts import (
    EpisodeCase,
    EpisodeContext,
    RunMode,
    StartMode,
    TargetSide,
)
from .extra_b import (
    ExtraBRewardWrapper,
    GroundTakeoffWrapper,
    TakeoffProgressObservationWrapper,
)
from .observation import TargetObservationWrapper
from .reward import LandingEvaluator, LandingRewardWrapper
from .terrain import TerrainBuilder, TerrainGeometry
from .validation import ValidationWrapper
from .wrappers import LandingWrapper

_SCHEDULED_MODES = {RunMode.VALIDATION, RunMode.EVALUATION, RunMode.DEMO}
_SEED_UPPER_BOUND = 2**32


class EpisodeEnvironment(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        *,
        config: ProjectConfig,
        mode: RunMode,
        start_mode: StartMode,
        run_id: str | None,
        reset_seed_sequence: np.random.SeedSequence,
        target_seed_sequence: np.random.SeedSequence,
        terrain_builder: TerrainBuilder,
    ):
        super().__init__(env)
        self._config = config
        self.mode = mode
        self.start_mode = start_mode
        self.run_id = run_id
        self._terrain_builder = terrain_builder
        self.current_context: EpisodeContext | None = None
        self.terrain_geometry: TerrainGeometry | None = None
        self._episode_index = 0
        self._reset_rngs(reset_seed_sequence, target_seed_sequence)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        self.current_context = None
        self.terrain_geometry = None
        reset_options = dict(options or {})
        case = reset_options.pop("episode_case", None)
        if self.mode in _SCHEDULED_MODES and case is None:
            raise ValueError(f"{self.mode.value} reset requires an episode_case")
        if case is not None and not isinstance(case, EpisodeCase):
            raise TypeError("episode_case must be an EpisodeCase")
        if self.mode is RunMode.TRAIN and case is not None:
            raise ValueError("training assigns targets from its independent RNG")
        if case is not None and seed is not None and seed != case.reset_seed:
            raise ValueError("reset seed conflicts with the scheduled episode_case")

        if seed is not None:
            reset_sequence, target_sequence = np.random.SeedSequence(seed).spawn(2)
            self._reset_rngs(reset_sequence, target_sequence)
        reset_seed = (
            case.reset_seed
            if case is not None
            else seed
            if seed is not None
            else self._next_reset_seed()
        )
        if case is not None:
            target_side = case.target_side
            episode_id = case.episode_id
        else:
            target_side = self._sample_target()
            episode_id = f"{self.mode.value}-{self._episode_index:06d}"

        observation, info = self.env.reset(
            seed=reset_seed,
            options=reset_options or None,
        )

        environment = self._config.environment
        center = (
            environment.left_center
            if target_side is TargetSide.LEFT
            else environment.right_center
        )
        half_width = environment.zone_width / 2
        context = EpisodeContext(
            run_id=self.run_id,
            mode=self.mode,
            start_mode=self.start_mode,
            episode_id=episode_id,
            reset_seed=reset_seed,
            target_side=target_side,
            target_x=center,
            zone_bounds=(center - half_width, center + half_width),
        )
        self.terrain_geometry = self._terrain_builder.apply(self.env, context)
        self.current_context = context
        self._episode_index += 1
        info = dict(info)
        info["episode_context"] = context
        return observation, info

    def render(self):
        frame = self.env.render()
        if self.current_context is None:
            return frame
        return self._terrain_builder.render(self.env, self.current_context, frame)

    def state_dict(self) -> dict:
        return {
            "reset_rng_state": self._reset_rng.bit_generator.state,
            "target_rng_state": self._target_rng.bit_generator.state,
            "episode_index": self._episode_index,
        }

    def load_state_dict(self, state: dict) -> None:
        episode_index = state.get("episode_index")
        if not isinstance(episode_index, int) or episode_index < 0:
            raise ValueError("environment state has an invalid episode index")
        reset_rng = np.random.default_rng()
        reset_rng.bit_generator.state = state["reset_rng_state"]
        target_rng = np.random.default_rng()
        target_rng.bit_generator.state = state["target_rng_state"]
        self._reset_rng = reset_rng
        self._target_rng = target_rng
        self._episode_index = episode_index

    def _reset_rngs(
        self,
        reset_seed_sequence: np.random.SeedSequence,
        target_seed_sequence: np.random.SeedSequence,
    ) -> None:
        self._reset_rng = np.random.default_rng(reset_seed_sequence)
        self._target_rng = np.random.default_rng(target_seed_sequence)

    def _next_reset_seed(self) -> int:
        return int(self._reset_rng.integers(0, _SEED_UPPER_BOUND, dtype=np.uint32))

    def _sample_target(self) -> TargetSide:
        probability = self._config.environment.left_probability
        return (
            TargetSide.LEFT
            if self._target_rng.random() < probability
            else TargetSide.RIGHT
        )


class EnvironmentFactory:
    def __init__(
        self,
        config: ProjectConfig,
        *,
        base_env_factory: Callable[..., gym.Env] | None = None,
        terrain_builder: TerrainBuilder | None = None,
        run_id: str | None = None,
        seed: int | None = None,
        target_seed: int | None = None,
    ):
        self._config = config
        self._base_env_factory = (
            gym.make if base_env_factory is None else base_env_factory
        )
        self._terrain_builder = (
            TerrainBuilder(config) if terrain_builder is None else terrain_builder
        )
        self._run_id = run_id
        if target_seed is None:
            (
                self._reset_seed_sequence,
                self._target_seed_sequence,
            ) = np.random.SeedSequence(seed).spawn(2)
        else:
            self._reset_seed_sequence = np.random.SeedSequence(seed)
            self._target_seed_sequence = np.random.SeedSequence(target_seed)

    def create(
        self,
        mode: RunMode | str,
        start_mode: StartMode | str | None = None,
        render_mode: str | None = None,
    ) -> EpisodeEnvironment:
        try:
            run_mode = RunMode(mode)
        except (TypeError, ValueError) as error:
            raise ValueError(f"unsupported run mode: {mode!r}") from error
        episode_start_mode = self._resolve_start_mode(start_mode)

        env = self._base_env_factory(
            self._config.environment.env_id,
            continuous=False,
            render_mode=render_mode,
            max_episode_steps=self._config.environment.max_episode_steps,
        )
        try:
            self._validate_base_environment(env)
            episode_environment = EpisodeEnvironment(
                env,
                config=self._config,
                mode=run_mode,
                start_mode=episode_start_mode,
                run_id=self._run_id,
                reset_seed_sequence=self._reset_seed_sequence.spawn(1)[0],
                target_seed_sequence=self._target_seed_sequence.spawn(1)[0],
                terrain_builder=self._terrain_builder,
            )
            extra_b_takeoff = None
            if self._config.extra_b.enabled:
                extra_b_takeoff = GroundTakeoffWrapper(
                    episode_environment,
                    self._config.extra_b,
                    self._config.environment,
                )
                observation_source = extra_b_takeoff
            else:
                observation_source = episode_environment
            observation_environment = TargetObservationWrapper(
                observation_source,
                relative_x=self._config.environment.relative_x,
            )
            if extra_b_takeoff is not None and self._config.extra_b.include_takeoff_progress:
                observation_environment = TakeoffProgressObservationWrapper(
                    observation_environment,
                    extra_b_takeoff,
                )
            landing_environment = LandingWrapper(
                observation_environment,
                LandingEvaluator(self._config.environment, self._config.reward),
            )
            reward_environment = LandingRewardWrapper(
                landing_environment,
                target_relative=self._config.reward.shaping == "target_relative",
            )
            if self._config.extra_b.enabled:
                reward_environment = ExtraBRewardWrapper(
                    reward_environment,
                    self._config.extra_b,
                )
            return ValidationWrapper(
                reward_environment,
                self._config.reward,
                self._config.dqn.input_dim,
                self._config.feature_names,
            )
        except Exception:
            env.close()
            raise

    def _resolve_start_mode(self, start_mode: StartMode | str | None) -> StartMode:
        configured = self._config.environment.start_mode
        requested = configured if start_mode is None else start_mode
        try:
            resolved = StartMode(requested)
        except (TypeError, ValueError) as error:
            raise ValueError(f"unsupported start mode: {requested!r}") from error
        if resolved.value != configured:
            raise ValueError("start_mode must match the validated environment config")
        if (resolved is StartMode.GROUND) != self._config.extra_b.enabled:
            raise ValueError("ground start and extra_b.enabled must be enabled together")
        return resolved

    @staticmethod
    def _validate_base_environment(env: gym.Env) -> None:
        action_space = env.action_space
        if (
            not isinstance(action_space, gym.spaces.Discrete)
            or action_space.n != 4
            or action_space.start != 0
        ):
            raise ValueError("LunarLander must expose the four discrete actions 0–3")
        observation_space = env.observation_space
        if (
            not isinstance(observation_space, gym.spaces.Box)
            or observation_space.shape != (8,)
            or observation_space.dtype != np.dtype(np.float32)
        ):
            raise ValueError(
                "LunarLander must expose the original eight float32 inputs"
            )
