from typing import Literal

from pydantic import PositiveInt, model_validator

from .base import Settings


class VideoConfig(Settings):
    codec: Literal["h264"]
    container: Literal["mp4"]
    width: Literal[1280]
    height: Literal[720]
    fps: Literal["native"]
    preserve_aspect_ratio: bool
    overlay: Literal["presentation"]
    required_clips: PositiveInt
    min_left: PositiveInt
    min_right: PositiveInt
    max_extra_attempts: PositiveInt

    @model_validator(mode="after")
    def validate_quota(self):
        if not self.preserve_aspect_ratio:
            raise ValueError("preserve_aspect_ratio must be true")
        if (self.required_clips, self.min_left, self.min_right) != (5, 2, 2):
            raise ValueError("require five clips with at least two per side")
        return self
