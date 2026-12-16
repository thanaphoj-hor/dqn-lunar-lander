from hashlib import sha256
from typing import Literal

from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from .base import Probability, Settings


class WarningConfig(Settings):
    window_episodes: PositiveInt
    safe_target_gap_pp: int = Field(gt=0, le=100)
    side_gap_pp: int = Field(gt=0, le=100)
    consecutive_windows: PositiveInt
    min_assignments_per_side: PositiveInt

    @model_validator(mode="after")
    def validate_window(self):
        if 2 * self.min_assignments_per_side > self.window_episodes:
            raise ValueError("warning window too short for both sides")
        return self


class TrainingConfig(Settings):
    master_seed: NonNegativeInt
    max_episodes: PositiveInt
    max_minutes: PositiveInt
    epsilon_schedule: Literal["linear"]
    epsilon_start: Probability
    epsilon_end: Probability
    epsilon_decay_steps: PositiveInt
    validation_episodes: PositiveInt
    validate_every_episodes: PositiveInt
    patience_checks: PositiveInt
    early_stopping_enabled: bool
    min_improvement_successes: PositiveInt
    checkpoint_every_episodes: PositiveInt
    benchmark_episodes: PositiveInt
    rolling_window: PositiveInt
    warnings: WarningConfig

    def seed_map(self) -> dict[str, int]:
        """Derive stable stream seeds independently of creation order."""
        names = (
            "model",
            "training_resets",
            "targets",
            "exploration",
            "replay",
            "validation",
            "evaluation",
            "demos",
        )
        return {
            name: int.from_bytes(
                sha256(f"{self.master_seed}:{name}".encode()).digest()[:4], "big"
            )
            for name in names
        }

    @model_validator(mode="after")
    def validate_schedule(self):
        if self.epsilon_end > self.epsilon_start:
            raise ValueError("epsilon_end exceeds epsilon_start")
        if self.validation_episodes % 2:
            raise ValueError("validation_episodes must split equally between sides")
        if self.min_improvement_successes > self.validation_episodes:
            raise ValueError("improvement exceeds validation size")
        if self.validate_every_episodes > self.max_episodes:
            raise ValueError("no validation scheduled within max_episodes")
        return self
