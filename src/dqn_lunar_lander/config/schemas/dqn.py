from typing import Annotated, Literal

from pydantic import PositiveFloat, PositiveInt, model_validator

from .base import Probability, Settings, YamlSequence


class DQNConfig(Settings):
    algorithm: Literal["dqn", "double_dqn"]
    input_dim: PositiveInt
    hidden_layers: Annotated[tuple[PositiveInt, PositiveInt], YamlSequence]
    output_dim: PositiveInt
    activation: Literal["relu"]
    optimizer: Literal["adam"]
    loss: Literal["smooth_l1"]
    loss_beta: PositiveFloat
    learning_rate: PositiveFloat
    gamma: Probability
    replay_capacity: PositiveInt
    batch_size: PositiveInt
    warmup_steps: PositiveInt
    update_every_steps: PositiveInt
    target_copy_every_updates: PositiveInt
    max_grad_norm: PositiveFloat

    @model_validator(mode="after")
    def validate_replay(self):
        if not self.batch_size <= self.warmup_steps <= self.replay_capacity:
            raise ValueError("require batch_size <= warmup_steps <= replay_capacity")
        return self
