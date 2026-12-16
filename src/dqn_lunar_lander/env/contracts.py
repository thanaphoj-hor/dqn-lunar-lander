import math
from dataclasses import dataclass
from enum import Enum


class RunMode(str, Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    EVALUATION = "evaluation"
    DEMO = "demo"
    TEST = "test"


class StartMode(str, Enum):
    AIR = "air"
    GROUND = "ground"


class TargetSide(str, Enum):
    LEFT = "left"
    RIGHT = "right"


class EpisodeStatus(str, Enum):
    IN_PROGRESS = "in_progress"
    SUCCESS = "success"
    FAILURE = "failure"


class EpisodeOutcome(str, Enum):
    SAFE_LEFT = "safe_left"
    SAFE_RIGHT = "safe_right"
    SAFE_OUTSIDE = "safe_outside"
    OTHER_FAILURE = "other_failure"


@dataclass(frozen=True, slots=True)
class EpisodeCase:
    episode_id: str
    target_side: TargetSide
    reset_seed: int

    def __post_init__(self):
        if not isinstance(self.episode_id, str) or not self.episode_id.strip():
            raise ValueError("episode_id cannot be empty")
        if not isinstance(self.target_side, TargetSide):
            raise TypeError("target_side must be a TargetSide")
        if (
            isinstance(self.reset_seed, bool)
            or not isinstance(self.reset_seed, int)
            or self.reset_seed < 0
        ):
            raise ValueError("reset_seed must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class EpisodeContext:
    run_id: str | None
    mode: RunMode
    start_mode: StartMode
    episode_id: str
    reset_seed: int
    target_side: TargetSide
    target_x: float
    zone_bounds: tuple[float, float]


@dataclass(frozen=True, slots=True)
class LandingDecision:
    status: EpisodeStatus
    reason: str
    outcome: EpisodeOutcome | None = None
    target_success: bool = False
    safe_landing: bool = False
    wrong_zone_landing: bool = False
    crash: bool = False
    reward_adjustment: float = 0.0

    def __post_init__(self):
        if not self.reason:
            raise ValueError("reason cannot be empty")
        if self.status is EpisodeStatus.IN_PROGRESS and self.outcome is not None:
            raise ValueError("an in-progress decision cannot have a final outcome")
        if self.status is not EpisodeStatus.IN_PROGRESS and self.outcome is None:
            raise ValueError("a final decision must have an outcome")
        if self.target_success and not self.safe_landing:
            raise ValueError("target success requires a safe landing")
        if self.target_success != (self.status is EpisodeStatus.SUCCESS):
            raise ValueError("success status and target_success flag must agree")
        if self.crash and (self.safe_landing or self.target_success):
            raise ValueError("a crash cannot be a safe or successful landing")
        if self.status is not EpisodeStatus.IN_PROGRESS and self.safe_landing == (
            self.outcome is EpisodeOutcome.OTHER_FAILURE
        ):
            raise ValueError("safe landing and exclusive outcome are inconsistent")


@dataclass(frozen=True, slots=True)
class EpisodeRecord:
    context: EpisodeContext
    decision: LandingDecision
    base_return: float
    total_return: float
    steps: int
    final_x: float

    def __post_init__(self):
        if self.decision.status is EpisodeStatus.IN_PROGRESS:
            raise ValueError("an episode record requires a final decision")
        if (
            isinstance(self.steps, bool)
            or not isinstance(self.steps, int)
            or self.steps < 0
        ):
            raise ValueError("steps must be a non-negative integer")
        if not math.isfinite(self.base_return) or not math.isfinite(self.total_return):
            raise ValueError("episode returns must be finite")
        expected_total = self.base_return + self.decision.reward_adjustment
        if not math.isclose(self.total_return, expected_total, rel_tol=0, abs_tol=1e-6):
            raise ValueError("total_return must equal base_return plus landing adjustment")
        if not math.isfinite(self.final_x):
            raise ValueError("final_x must be finite")
