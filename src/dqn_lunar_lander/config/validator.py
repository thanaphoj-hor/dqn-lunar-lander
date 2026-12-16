from pydantic import Field, model_validator

from .schemas.base import Settings
from .schemas.dqn import DQNConfig
from .schemas.environment import FEATURES, EnvironmentConfig
from .schemas.evaluation import EvaluationConfig
from .schemas.extra_b import ExtraBConfig
from .schemas.reward import RewardConfig
from .schemas.training import TrainingConfig
from .schemas.video import VideoConfig


class ProjectConfig(Settings):
    environment: EnvironmentConfig
    reward: RewardConfig
    dqn: DQNConfig
    extra_b: ExtraBConfig = Field(default_factory=ExtraBConfig)
    training: TrainingConfig
    evaluation: EvaluationConfig
    video: VideoConfig

    @model_validator(mode="before")
    @classmethod
    def expand_optional_inputs(cls, data):
        """Resolve optional observations and migrate legacy takeoff settings."""
        if not isinstance(data, dict):
            return data
        data = dict(data)
        env = dict(data.get("environment") or {})
        dqn = dict(data.get("dqn") or {})
        extra_b = dict(data.get("extra_b") or {})
        for field in ("takeoff_height_gain", "takeoff_consecutive_steps"):
            if field in env:
                extra_b.setdefault(field, env.pop(field))

        relative_x = env.get("relative_x", False)
        features = env.get("features", FEATURES)
        if relative_x and features in (FEATURES, list(FEATURES)):
            features = (*FEATURES, "relative_x")
            env["features"] = features

        input_dim = len(features)
        if extra_b.get("enabled", False) and extra_b.get(
            "include_takeoff_progress", True
        ):
            input_dim += 1
        configured_dim = dqn.get("input_dim")
        if configured_dim in (len(FEATURES), len(features)):
            dqn["input_dim"] = input_dim

        data["environment"] = env
        data["dqn"] = dqn
        data["extra_b"] = extra_b
        return data

    @property
    def feature_names(self) -> tuple[str, ...]:
        if self.extra_b.enabled and self.extra_b.include_takeoff_progress:
            return (*self.environment.features, "takeoff_progress")
        return self.environment.features

    @model_validator(mode="after")
    def check_interfaces(self):
        if self.dqn.input_dim != len(self.feature_names):
            raise ValueError("dqn.input_dim must match the enabled observation features")
        if self.environment.start_mode == "ground" and not self.extra_b.enabled:
            raise ValueError("ground start requires extra_b.enabled")
        if self.extra_b.enabled and self.environment.start_mode != "ground":
            raise ValueError("extra_b.enabled requires environment.start_mode=ground")
        if (
            self.reward.precision_enabled
            and self.reward.center_tolerance > self.environment.zone_width / 2
        ):
            raise ValueError("center_tolerance must fit inside the target zone")
        if self.dqn.output_dim != self.environment.action_count:
            raise ValueError("dqn.output_dim must match environment.action_count")
        return self
