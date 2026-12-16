from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from dqn_lunar_lander.config import ConfigManager
from dqn_lunar_lander.env import (
    EpisodeContext,
    EpisodeOutcome,
    EpisodeStatus,
    LandingDecision,
    LandingEvaluator,
    LandingFacts,
    LandingRewardWrapper,
    RunMode,
    StartMode,
    TargetSide,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def evaluator():
    config = ConfigManager.load(ROOT / "configs")
    return LandingEvaluator(config.environment, config.reward)


@pytest.fixture
def left_context():
    return EpisodeContext(
        run_id="run-1",
        mode=RunMode.TEST,
        start_mode=StartMode.AIR,
        episode_id="left-001",
        reset_seed=1,
        target_side=TargetSide.LEFT,
        target_x=-0.3,
        zone_bounds=(-0.45, -0.15),
    )


def facts(**overrides):
    values = {
        "x": -0.3,
        "vx": 0.0,
        "vy": 0.0,
        "angle": 0.0,
        "angular_velocity": 0.0,
        "left_contact": True,
        "right_contact": True,
        "awake": False,
        "crash": False,
        "terminated": True,
        "truncated": False,
    }
    return LandingFacts(**(values | overrides))


def test_safe_target_landing_includes_float32_endpoints(evaluator, left_context):
    decision = evaluator.classify(facts(x=float(np.float32(-0.45))), left_context)

    assert decision.status is EpisodeStatus.SUCCESS
    assert decision.outcome is EpisodeOutcome.SAFE_LEFT
    assert decision.target_success
    assert decision.safe_landing
    assert not decision.wrong_zone_landing
    assert type(decision.target_success) is bool
    assert type(decision.safe_landing) is bool
    assert type(decision.wrong_zone_landing) is bool
    assert decision.reward_adjustment == 200


def test_next_float32_value_outside_target_gets_wrong_zone_adjustment(
    evaluator, left_context
):
    outside = np.nextafter(np.float32(-0.45), np.float32(-np.inf))
    decision = evaluator.classify(facts(x=float(outside)), left_context)

    assert decision.status is EpisodeStatus.FAILURE
    assert decision.outcome is EpisodeOutcome.SAFE_OUTSIDE
    assert decision.safe_landing
    assert decision.wrong_zone_landing
    assert decision.reward_adjustment == -100


def test_safe_opposite_zone_and_unsafe_wrong_zone_follow_scoring_table(
    evaluator, left_context
):
    safe_opposite = evaluator.classify(facts(x=0.3), left_context)
    unsafe_outside = evaluator.classify(facts(x=0.3, angle=0.3), left_context)

    assert safe_opposite.outcome is EpisodeOutcome.SAFE_RIGHT
    assert safe_opposite.safe_landing and safe_opposite.wrong_zone_landing
    assert not safe_opposite.target_success
    assert safe_opposite.reward_adjustment == -100
    assert unsafe_outside.outcome is EpisodeOutcome.OTHER_FAILURE
    assert not unsafe_outside.safe_landing and unsafe_outside.wrong_zone_landing
    assert unsafe_outside.reward_adjustment == -100


def test_crash_exit_timeout_and_bounce_have_distinct_decisions(
    evaluator, left_context
):
    crash = evaluator.classify(facts(crash=True), left_context)
    exit_decision = evaluator.classify(
        facts(x=1.0, awake=True, left_contact=False, right_contact=False),
        left_context,
    )
    timeout = evaluator.classify(
        facts(awake=True, truncated=True, terminated=False),
        left_context,
    )
    bounce = evaluator.classify(
        facts(awake=True, terminated=False),
        left_context,
    )

    assert crash.crash and crash.reward_adjustment == 0
    assert exit_decision.reason == "horizontal exit"
    assert exit_decision.reward_adjustment == 0
    assert timeout.reason == "time limit"
    assert timeout.outcome is EpisodeOutcome.OTHER_FAILURE
    assert timeout.reward_adjustment == 0
    assert bounce.status is EpisodeStatus.IN_PROGRESS
    assert bounce.outcome is None


class FinalDecisionEnv(gym.Env):
    def __init__(self):
        self.action_space = gym.spaces.Discrete(4)
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(9,),
            dtype=np.float32,
        )
        self.step_count = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(9, dtype=np.float32), {}

    def step(self, action):
        self.step_count += 1
        decision = LandingDecision(
            status=EpisodeStatus.SUCCESS,
            reason="safe target landing",
            outcome=EpisodeOutcome.SAFE_LEFT,
            target_success=True,
            safe_landing=True,
            reward_adjustment=200,
        )
        return np.zeros(9, dtype=np.float32), 5.0, True, False, {
            "landing_decision": decision
        }

    def close(self):
        pass


def test_landing_adjustment_is_applied_once_and_reset_clears_guard():
    base = FinalDecisionEnv()
    environment = LandingRewardWrapper(base)
    environment.reset()

    _, reward, _, _, info = environment.step(0)
    assert reward == 205
    assert info["base_reward"] == 5
    assert info["landing_adjustment"] == 200
    assert info["total_reward"] == 205

    with pytest.raises(RuntimeError, match="already adjusted"):
        environment.step(0)
    assert base.step_count == 1

    environment.reset()
    assert environment.step(0)[1] == 205
