from pydantic import model_validator

from .schemas.base import Settings
from .schemas.dqn import DQNConfig
from .schemas.environment import EnvironmentConfig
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

    @model_validator(mode="after")
    def check_interfaces(self):
        if self.dqn.input_dim != len(self.environment.features):
            raise ValueError("dqn.input_dim must match environment.features")
        if self.dqn.output_dim != self.environment.action_count:
            raise ValueError("dqn.output_dim must match environment.action_count")
        return self
