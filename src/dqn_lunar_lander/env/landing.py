from dataclasses import dataclass

import numpy as np

from dqn_lunar_lander.config.schemas.environment import EnvironmentConfig
from dqn_lunar_lander.config.schemas.reward import RewardConfig

from .contracts import (
    EpisodeContext,
    EpisodeOutcome,
    EpisodeStatus,
    LandingDecision,
)


@dataclass(frozen=True, slots=True)
class Touchdown:
    x: float
    simultaneous: bool


@dataclass(frozen=True, slots=True)
class LandingFacts:
    x: float
    vx: float
    vy: float
    angle: float
    angular_velocity: float
    left_contact: bool
    right_contact: bool
    awake: bool
    crash: bool
    terminated: bool
    truncated: bool
    touchdown: Touchdown | None = None


def landing_outcome(
    x: np.float32, safe: bool, config: EnvironmentConfig
) -> EpisodeOutcome:
    """Classify physical landing position independently of the assigned target."""
    if not safe:
        return EpisodeOutcome.OTHER_FAILURE
    half = config.zone_width / 2
    for center, outcome in (
        (config.left_center, EpisodeOutcome.SAFE_LEFT),
        (config.right_center, EpisodeOutcome.SAFE_RIGHT),
    ):
        if np.float32(center - half) <= x <= np.float32(center + half):
            return outcome
    return EpisodeOutcome.SAFE_OUTSIDE


class LandingEvaluator:
    def __init__(self, config: EnvironmentConfig, reward: RewardConfig):
        self._reward = reward
        self._config = config

    def classify(
        self,
        facts: LandingFacts,
        context: EpisodeContext,
    ) -> LandingDecision:
        if facts.crash:
            return self._failure("crash", crash=True)
        if facts.terminated and abs(facts.x) >= 1.0:
            return self._failure("horizontal exit")
        if facts.awake:
            if facts.terminated or facts.truncated:
                reason = "time limit" if facts.truncated else "unexpected termination"
                return self._failure(reason)
            return LandingDecision(
                status=EpisodeStatus.IN_PROGRESS,
                reason="lander remains active",
            )

        x = np.float32(facts.x)
        assigned_low, assigned_high = (
            np.float32(bound) for bound in context.zone_bounds
        )
        in_assigned_zone = bool(assigned_low <= x <= assigned_high)
        safe = self._is_safe(facts)
        target_success = bool(safe and in_assigned_zone)
        wrong_zone = not in_assigned_zone

        if target_success:
            adjustment = self._reward.success_bonus
            reason = "safe landing in assigned zone"
        elif wrong_zone:
            adjustment = self._reward.wrong_zone_adjustment
            reason = "landing outside assigned zone"
        else:
            adjustment = 0.0
            reason = "unsafe landing inside assigned zone"
        precision = self._precision(facts, context, target_success, wrong_zone)
        return LandingDecision(
            status=EpisodeStatus.SUCCESS if target_success else EpisodeStatus.FAILURE,
            reason=reason,
            outcome=landing_outcome(x, safe, self._config),
            target_success=target_success,
            safe_landing=safe,
            wrong_zone_landing=wrong_zone,
            reward_adjustment=adjustment + precision,
            precision_adjustment=precision,
        )

    def _precision(self, facts, context, success: bool, wrong_zone: bool) -> float:
        # Outside the pad the existing wrong-zone penalty already applies.
        if not self._reward.precision_enabled or wrong_zone:
            return 0.0
        touch = facts.touchdown
        if not success or touch is None or not touch.simultaneous:
            return self._reward.precision_penalty
        radius = self._reward.center_tolerance
        low = np.float32(context.target_x - radius)
        high = np.float32(context.target_x + radius)
        if low <= np.float32(touch.x) <= high and low <= np.float32(facts.x) <= high:
            return self._reward.precision_bonus
        return self._reward.precision_penalty

    def _is_safe(self, facts: LandingFacts) -> bool:
        angle_limit = np.float32(np.deg2rad(self._config.max_tilt_degrees))
        velocity_limit = np.float32(self._config.max_abs_velocity)
        return bool(
            facts.left_contact
            and facts.right_contact
            and abs(np.float32(facts.angle)) <= angle_limit
            and abs(np.float32(facts.vx)) <= velocity_limit
            and abs(np.float32(facts.vy)) <= velocity_limit
            and abs(np.float32(facts.angular_velocity)) <= velocity_limit
        )

    @staticmethod
    def _failure(reason: str, *, crash: bool = False) -> LandingDecision:
        return LandingDecision(
            status=EpisodeStatus.FAILURE,
            reason=reason,
            outcome=EpisodeOutcome.OTHER_FAILURE,
            crash=crash,
        )
