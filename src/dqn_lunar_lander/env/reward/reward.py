import numpy as np

from dqn_lunar_lander.config.schemas.environment import EnvironmentConfig
from dqn_lunar_lander.config.schemas.reward import RewardConfig

from ..contracts import (
    EpisodeContext,
    EpisodeOutcome,
    EpisodeStatus,
    LandingDecision,
)
from ..landing import LandingFacts, landing_outcome
from .precision import precision_adjustment


class LandingEvaluator:
    def __init__(self, config: EnvironmentConfig, reward: RewardConfig):
        self._reward = reward
        self._config = config

    def classify(
        self,
        facts: LandingFacts,
        context: EpisodeContext,
    ) -> LandingDecision:
        """Classify a landing and apply the configured terminal reward adjustment.

        Defaults added once to the base environment reward:
        - Safe landing in the assigned zone: +200.
        - Non-crash landing outside the assigned zone: -100.
        - Other outcomes: 0.

        With precision enabled, an in-zone landing adds +50 when both legs
        touch simultaneously and x is within center_tolerance of the target
        center at first contact and rest; otherwise it adds -50. These amounts
        are configurable through RewardConfig.
        """
        if facts.crash:
            return self._failure("crash", crash=True)
        if facts.terminated and abs(facts.x) >= self._config.horizontal_exit_limit:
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
        precision = precision_adjustment(
            self._reward,
            facts,
            context,
            target_success=target_success,
            wrong_zone=wrong_zone,
        )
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
