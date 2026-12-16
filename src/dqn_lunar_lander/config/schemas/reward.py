from typing import Literal

from pydantic import NegativeFloat, PositiveFloat

from .base import Settings


class RewardConfig(Settings):
    shaping: Literal["original", "target_relative"]
    success_bonus: PositiveFloat
    wrong_zone_adjustment: NegativeFloat
    precision_enabled: bool = False
    center_tolerance: PositiveFloat = 0.05
    precision_bonus: PositiveFloat = 50.0
    precision_penalty: NegativeFloat = -50.0
