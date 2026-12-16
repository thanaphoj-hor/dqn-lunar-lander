from typing import Literal

from pydantic import NegativeFloat, PositiveFloat

from .base import Settings


class RewardConfig(Settings):
    shaping: Literal["original", "target_relative"]
    success_bonus: PositiveFloat
    wrong_zone_adjustment: NegativeFloat
