from pydantic import model_validator

from .schemas.base import Settings
from .schemas.dqn import DQNConfig
from .schemas.environment import FEATURES, EnvironmentConfig
from .schemas.evaluation import EvaluationConfig
from .schemas.reward import RewardConfig
from .schemas.training import TrainingConfig
from .schemas.video import VideoConfig


class ProjectConfig(Settings):
    environment: EnvironmentConfig
    reward: RewardConfig
    dqn: DQNConfig
    training: TrainingConfig
    evaluation: EvaluationConfig
    video: VideoConfig

    @model_validator(mode="before")
    @classmethod
    def expand_relative_input(cls, data):
        """Accept baseline YAML or a fully resolved experiment snapshot."""
        if not isinstance(data, dict):
            return data
        env, dqn = data.get("environment"), data.get("dqn")
        if (
            not isinstance(env, dict)
            or not isinstance(dqn, dict)
            or env.get("relative_x") is not True
        ):
            return data
        if env.get("features") in (FEATURES, list(FEATURES)) and dqn.get(
            "input_dim"
        ) == len(FEATURES):
            return {
                **data,
                "environment": {**env, "features": (*FEATURES, "relative_x")},
                "dqn": {**dqn, "input_dim": len(FEATURES) + 1},
            }
        return data

    @model_validator(mode="after")
    def check_interfaces(self):
        if self.dqn.input_dim != len(self.environment.features):
            raise ValueError("dqn.input_dim must match environment.features")
        if (
            self.reward.precision_enabled
            and self.reward.center_tolerance > self.environment.zone_width / 2
        ):
            raise ValueError("center_tolerance must fit inside the target zone")
        if self.dqn.output_dim != self.environment.action_count:
            raise ValueError("dqn.output_dim must match environment.action_count")
        return self
