from dataclasses import dataclass

import numpy as np

from dqn_lunar_lander.config.schemas.environment import EnvironmentConfig

from .contracts import EpisodeOutcome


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
