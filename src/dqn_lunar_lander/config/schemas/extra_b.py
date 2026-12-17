from typing import Literal, Self

from pydantic import Field, PositiveFloat, PositiveInt, model_validator

from .base import Settings


class ExtraBConfig(Settings):
    enabled: bool = False
    start_x: float = Field(default=0.0, gt=-1, lt=1)
    takeoff_height_gain: PositiveFloat = 0.1
    takeoff_consecutive_steps: PositiveInt = 5
    include_takeoff_progress: bool = True
    pre_takeoff_sleep_reward: float = 0.0
    takeoff_bonus: float = Field(default=10.0, ge=0)
    stationary_penalty_per_step: float = Field(default=-0.1, le=0)
    center_height_ratio: float = Field(default=0.75, gt=0, le=1)
    center_height_bonus: float = Field(default=50.0, ge=0)
    height_progress_reward_scale: float = Field(default=200.0, ge=0)
    max_altitude_ratio: float = Field(default=0.8, gt=0, le=1)
    high_altitude_penalty_per_step: float = Field(default=-1.0, le=0)

    reward_version: Literal["legacy", "phase_c_v1"] = "legacy"
    ascent_budget: float = Field(default=50.0, ge=0)
    hard_altitude_ratio: float = Field(default=1.0, gt=0, le=1)
    ceiling_reward: float = Field(default=-100.0, lt=0)

    @property
    def phased(self) -> bool:
        return self.reward_version == "phase_c_v1"

    @model_validator(mode="after")
    def validate_limits(self) -> Self:
        if self.phased and not (
            self.center_height_ratio < self.max_altitude_ratio < self.hard_altitude_ratio
        ):
            raise ValueError(
                "require center_height_ratio < max_altitude_ratio < hard_altitude_ratio"
            )
        return self
