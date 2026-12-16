from typing import Annotated, Literal

from pydantic import Field, PositiveFloat, PositiveInt, model_validator

from .base import Settings, YamlSequence

FEATURES = (
    "x",
    "y",
    "vx",
    "vy",
    "angle",
    "angular_velocity",
    "left_contact",
    "right_contact",
    "target_x",
)


class EnvironmentConfig(Settings):
    env_id: Literal["LunarLander-v3"]
    start_mode: Literal["air", "ground"]
    terrain: Literal["flat"]
    action_count: Literal[4]
    relative_x: bool = False
    features: Annotated[tuple[str, ...], YamlSequence]
    left_center: float = Field(gt=-1, lt=0)
    right_center: float = Field(gt=0, lt=1)
    zone_width: PositiveFloat
    left_probability: float = Field(ge=0.5, le=0.5)
    max_tilt_degrees: float = Field(gt=0, lt=90)
    max_abs_velocity: PositiveFloat
    max_episode_steps: PositiveInt = 1000
    horizontal_exit_limit: PositiveFloat = 1.0
    terrain_check_seeds: PositiveInt
    @model_validator(mode="after")
    def validate_geometry(self):
        expected = FEATURES + (("relative_x",) if self.relative_x else ())
        if self.features != expected:
            raise ValueError("features must match the ordered baseline observation")
        half = self.zone_width / 2
        if not (
            -1
            < self.left_center - half
            < self.left_center + half
            < 0
            < self.right_center - half
            < self.right_center + half
            < 1
        ):
            raise ValueError("zones must fit inside (-1, 1) and leave x=0 clear")
        return self
