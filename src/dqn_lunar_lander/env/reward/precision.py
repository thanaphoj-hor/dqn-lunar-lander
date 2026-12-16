import numpy as np

from dqn_lunar_lander.config.schemas.reward import RewardConfig

from ..contracts import EpisodeContext
from ..landing import LandingFacts


def precision_adjustment(
    config: RewardConfig,
    facts: LandingFacts,
    context: EpisodeContext,
    *,
    target_success: bool,
    wrong_zone: bool,
) -> float:
    if not config.precision_enabled or wrong_zone:
        return 0.0
    touchdown = facts.touchdown
    if not target_success or touchdown is None or not touchdown.simultaneous:
        return config.precision_penalty
    radius = config.center_tolerance
    low = np.float32(context.target_x - radius)
    high = np.float32(context.target_x + radius)
    if low <= np.float32(touchdown.x) <= high and low <= np.float32(facts.x) <= high:
        return config.precision_bonus
    return config.precision_penalty
