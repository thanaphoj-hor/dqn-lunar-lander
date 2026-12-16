from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from dqn_lunar_lander.config import ConfigManager
from dqn_lunar_lander.env import (
    EnvironmentFactory,
    EpisodeCase,
    EpisodeContext,
    EpisodeOutcome,
    EpisodeRecord,
    EpisodeStatus,
    LandingDecision,
    RunMode,
    StartMode,
    TargetSide,
)

ROOT = Path(__file__).resolve().parents[2]


class DummyLander(gym.Env):
    def __init__(self, *, action_count=4, fail_reset=False):
        self.action_space = gym.spaces.Discrete(action_count)
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(8,),
            dtype=np.float32,
        )
        self.fail_reset = fail_reset
        self.reset_calls = []
        self.step_calls = 0
        self.closed = False

    def reset(self, *, seed=None, options=None):
        if self.fail_reset:
            raise RuntimeError("reset failed")
        super().reset(seed=seed)
        self.reset_calls.append((seed, options))
        return np.zeros(8, dtype=np.float32), {"seed": seed}

    def step(self, action):
        self.step_calls += 1
        return np.zeros(8, dtype=np.float32), 0.0, False, False, {}

    def close(self):
        self.closed = True


class NoOpTerrainBuilder:
    def apply(self, env, context):
        return None

    def render(self, env, context, frame):
        return frame


@pytest.fixture
def config():
    return ConfigManager.load(ROOT / "configs")


def test_factory_creates_fresh_discrete_environments_with_isolated_state(config):
    created = []

    def make_env(env_id, *, continuous, render_mode, max_episode_steps):
        assert env_id == "LunarLander-v3"
        assert continuous is False
        assert render_mode is None
        assert max_episode_steps == config.environment.max_episode_steps
        env = DummyLander()
        created.append(env)
        return env

    factory = EnvironmentFactory(
        config,
        base_env_factory=make_env,
        terrain_builder=NoOpTerrainBuilder(),
        run_id="run-1",
        seed=42,
    )
    first = factory.create(RunMode.TRAIN)
    second = factory.create(RunMode.TRAIN)

    assert first is not second
    assert first.unwrapped is created[0]
    assert second.unwrapped is created[1]
    assert first.action_space == gym.spaces.Discrete(4)
    assert second.action_space == gym.spaces.Discrete(4)

    _, first_info = first.reset(seed=10)
    _, second_info = second.reset(seed=20)
    first_context = first_info["episode_context"]
    second_context = second_info["episode_context"]
    assert first_context.run_id == "run-1"
    assert first_context.mode is RunMode.TRAIN
    assert first_context.start_mode is StartMode.AIR
    assert first_context.reset_seed == 10
    assert first_context.target_x in (-0.3, 0.3)
    assert first_context.zone_bounds[1] - first_context.zone_bounds[0] == pytest.approx(
        0.3
    )

    observation, _ = first.reset()
    assert observation.shape == (9,)
    assert first.get_wrapper_attr("current_context") is not None
    assert second.get_wrapper_attr("current_context") == second_context


def test_seeded_resets_reproduce_target_and_scheduled_case_is_required(config):
    base = DummyLander()
    environment = EnvironmentFactory(
        config,
        base_env_factory=lambda *args, **kwargs: base,
        terrain_builder=NoOpTerrainBuilder(),
    ).create(RunMode.EVALUATION)

    with pytest.raises(ValueError, match="requires an episode_case"):
        environment.reset()
    assert base.reset_calls == []

    case = EpisodeCase("eval-001", TargetSide.RIGHT, reset_seed=123)
    observation, info = environment.reset(
        options={"episode_case": case, "fixture": "preserved"}
    )
    context = info["episode_context"]
    assert context.episode_id == "eval-001"
    assert context.target_side is TargetSide.RIGHT
    assert context.target_x == 0.3
    assert context.reset_seed == 123
    assert observation.shape == (9,)
    assert observation.dtype == np.float32
    assert observation[8] == np.float32(0.3)
    assert base.reset_calls[-1] == (123, {"fixture": "preserved"})


def test_training_streams_are_repeatable_and_independent(config):
    first = EnvironmentFactory(
        config,
        base_env_factory=lambda *args, **kwargs: DummyLander(),
        terrain_builder=NoOpTerrainBuilder(),
        seed=7,
    ).create(RunMode.TRAIN)
    second = EnvironmentFactory(
        config,
        base_env_factory=lambda *args, **kwargs: DummyLander(),
        terrain_builder=NoOpTerrainBuilder(),
        seed=7,
    ).create(RunMode.TRAIN)

    first_context = first.reset(seed=51)[1]["episode_context"]
    second_context = second.reset(seed=51)[1]["episode_context"]
    assert first_context.target_side is second_context.target_side
    assert first_context.reset_seed == second_context.reset_seed == 51
    assert first.reset()[1]["episode_context"].reset_seed != first_context.reset_seed
    assert second.get_wrapper_attr("current_context") == second_context


def test_unsupported_modes_and_ground_start_fail_before_environment_creation(config):
    calls = []

    def make_env(*args, **kwargs):
        calls.append((args, kwargs))
        return DummyLander()

    factory = EnvironmentFactory(
        config,
        base_env_factory=make_env,
        terrain_builder=NoOpTerrainBuilder(),
    )
    with pytest.raises(ValueError, match="unsupported run mode"):
        factory.create("unknown")
    with pytest.raises(ValueError, match="match the validated environment config"):
        factory.create(RunMode.TEST, StartMode.GROUND)
    assert calls == []


def test_invalid_base_environment_is_closed(config):
    base = DummyLander(action_count=3)
    factory = EnvironmentFactory(
        config,
        base_env_factory=lambda *args, **kwargs: base,
        terrain_builder=NoOpTerrainBuilder(),
    )

    with pytest.raises(ValueError, match="four discrete actions"):
        factory.create(RunMode.TEST)
    assert base.closed


def test_reset_failure_does_not_leave_stale_episode_context(config):
    base = DummyLander(fail_reset=True)
    environment = EnvironmentFactory(
        config,
        base_env_factory=lambda *args, **kwargs: base,
        terrain_builder=NoOpTerrainBuilder(),
    ).create(RunMode.TEST)

    with pytest.raises(RuntimeError, match="reset failed"):
        environment.reset(seed=9)
    assert environment.get_wrapper_attr("current_context") is None


def test_invalid_action_is_rejected_before_the_simulator_advances(config):
    base = DummyLander()
    environment = EnvironmentFactory(
        config,
        base_env_factory=lambda *args, **kwargs: base,
        terrain_builder=NoOpTerrainBuilder(),
    ).create(RunMode.TEST)
    environment.reset(seed=9)

    with pytest.raises(ValueError, match="invalid action"):
        environment.step(4)
    assert base.step_calls == 0


def test_episode_records_are_immutable_and_require_final_decisions():
    context = EpisodeContext(
        run_id="run-1",
        mode=RunMode.TEST,
        start_mode=StartMode.AIR,
        episode_id="test-000000",
        reset_seed=1,
        target_side=TargetSide.LEFT,
        target_x=-0.3,
        zone_bounds=(-0.45, -0.15),
    )
    decision = LandingDecision(
        status=EpisodeStatus.SUCCESS,
        reason="safe landing in assigned zone",
        outcome=EpisodeOutcome.SAFE_LEFT,
        target_success=True,
        safe_landing=True,
        reward_adjustment=200,
    )
    record = EpisodeRecord(
        context=context,
        decision=decision,
        base_return=1,
        total_return=201,
        steps=10,
        final_x=-0.3,
    )

    assert record.context == context
    with pytest.raises(AttributeError):
        context.target_x = 0.3
    with pytest.raises(ValueError, match="final decision"):
        EpisodeRecord(
            context=context,
            decision=LandingDecision(
                status=EpisodeStatus.IN_PROGRESS,
                reason="episode is active",
            ),
            base_return=0,
            total_return=0,
            steps=1,
            final_x=0,
        )
