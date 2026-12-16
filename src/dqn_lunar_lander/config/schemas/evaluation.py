from typing import Literal

from pydantic import Field, PositiveInt, model_validator

from .base import Settings


class EvaluationConfig(Settings):
    episodes: PositiveInt
    left_episodes: PositiveInt
    right_episodes: PositiveInt
    epsilon: float = Field(ge=0, le=0)
    schedule_file: Literal["evaluation_schedule.csv"]

    @model_validator(mode="after")
    def validate_schedule(self):
        if (self.episodes, self.left_episodes, self.right_episodes) != (20, 10, 10):
            raise ValueError("official evaluation requires 20 episodes, 10 per side")
        return self
