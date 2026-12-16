from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from dqn_lunar_lander.config.schemas.dqn import DQNConfig
from dqn_lunar_lander.config.schemas.training import TrainingConfig

from .double_dqn import double_dqn_next_values
from .network import QNetwork
from .replay import TransitionBatch


@dataclass(frozen=True, slots=True)
class UpdateMetrics:
    loss: float
    gradient_norm: float
    mean_q_value: float
    max_q_value: float
    mean_absolute_td_error: float
    q_value_percentiles: tuple[float, float, float]
    update_index: int


class DQNAgent:
    def __init__(
        self,
        config: DQNConfig,
        training: TrainingConfig,
        *,
        observation_dim: int,
        action_count: int,
        device: str | torch.device = "cpu",
        seed: int | None = None,
        exploration_seed: int | None = None,
    ):
        if observation_dim != config.input_dim:
            raise ValueError(
                f"observation dimension mismatch: config {config.input_dim}, "
                f"environment {observation_dim}"
            )
        if action_count != config.output_dim:
            raise ValueError(
                f"action count mismatch: config {config.output_dim}, "
                f"environment {action_count}"
            )
        self.config = config
        self.training_config = training
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")
        with torch.random.fork_rng(devices=[]):
            if seed is not None:
                torch.manual_seed(seed)
            self.online = QNetwork(
                config.input_dim,
                tuple(config.hidden_layers),
                config.output_dim,
            ).to(self.device)
            self.target = QNetwork(
                config.input_dim,
                tuple(config.hidden_layers),
                config.output_dim,
            ).to(self.device)
            self.target.load_state_dict(self.online.state_dict())
            self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(
            self.online.parameters(),
            lr=config.learning_rate,
        )
        self.loss_function = nn.SmoothL1Loss(beta=config.loss_beta)
        self._rng = np.random.default_rng(exploration_seed)
        self.update_count = 0

    @classmethod
    def from_environment(
        cls,
        environment,
        config: DQNConfig,
        training: TrainingConfig,
        **kwargs,
    ):
        return cls(
            config,
            training,
            observation_dim=environment.observation_space.shape[0],
            action_count=environment.action_space.n,
            **kwargs,
        )

    def epsilon(self, training_steps: int) -> float:
        if training_steps < 0:
            raise ValueError("training_steps must be non-negative")
        elapsed = max(0, training_steps - self.config.warmup_steps)
        fraction = min(elapsed / self.training_config.epsilon_decay_steps, 1.0)
        return self.training_config.epsilon_start + fraction * (
            self.training_config.epsilon_end - self.training_config.epsilon_start
        )

    def select_action(self, observation: np.ndarray, epsilon: float = 0.0) -> int:
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        observation = np.asarray(observation)
        if observation.shape != (self.config.input_dim,):
            raise ValueError("observation has the wrong shape")
        if observation.dtype != np.dtype(np.float32) or not np.isfinite(observation).all():
            raise ValueError("observation must be finite float32 values")
        if epsilon > 0 and self._rng.random() < epsilon:
            return int(self._rng.integers(self.config.output_dim))
        values = torch.as_tensor(
            observation,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)
        with torch.no_grad():
            return int(self.online(values).argmax(dim=1).item())

    def compute_targets(self, batch: TransitionBatch) -> torch.Tensor:
        rewards = torch.as_tensor(batch.rewards, dtype=torch.float32, device=self.device)
        next_observations = torch.as_tensor(
            batch.next_observations,
            dtype=torch.float32,
            device=self.device,
        )
        terminated = torch.as_tensor(
            batch.terminated,
            dtype=torch.bool,
            device=self.device,
        )
        with torch.no_grad():
            if self.config.algorithm == "double_dqn":
                next_values = double_dqn_next_values(
                    self.online,
                    self.target,
                    next_observations,
                )
            else:
                next_values = self.target(next_observations).max(dim=1).values
            return rewards + self.config.gamma * next_values * (~terminated)

    def update(self, batch: TransitionBatch) -> UpdateMetrics:
        if len(batch) == 0:
            raise ValueError("cannot update from an empty batch")
        observations = torch.as_tensor(
            batch.observations,
            dtype=torch.float32,
            device=self.device,
        )
        actions = torch.as_tensor(batch.actions, dtype=torch.int64, device=self.device)
        targets = self.compute_targets(batch)
        self.optimizer.zero_grad(set_to_none=True)
        selected_q = self.online(observations).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = self.loss_function(selected_q, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("DQN loss is non-finite; update was skipped")
        loss.backward()
        gradients = [
            parameter.grad
            for parameter in self.online.parameters()
            if parameter.grad is not None
        ]
        if not gradients or not all(torch.isfinite(gradient).all() for gradient in gradients):
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("DQN gradients are non-finite; update was skipped")
        gradient_norm = torch.linalg.vector_norm(
            torch.stack([torch.linalg.vector_norm(gradient.detach()) for gradient in gradients])
        )
        if not torch.isfinite(gradient_norm):
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("DQN gradient norm is non-finite; update was skipped")
        torch.nn.utils.clip_grad_norm_(
            self.online.parameters(),
            self.config.max_grad_norm,
        )
        td_error = selected_q.detach() - targets
        q_value_percentiles = torch.quantile(
            selected_q.detach(),
            torch.tensor([0.1, 0.5, 0.9], device=self.device),
        )
        self.optimizer.step()
        self.update_count += 1
        if self.update_count % self.config.target_copy_every_updates == 0:
            self.target.load_state_dict(self.online.state_dict())
        return UpdateMetrics(
            loss=float(loss.detach().item()),
            gradient_norm=float(gradient_norm.item()),
            mean_q_value=float(selected_q.detach().mean().item()),
            max_q_value=float(selected_q.detach().max().item()),
            mean_absolute_td_error=float(td_error.abs().mean().item()),
            q_value_percentiles=tuple(
                float(value) for value in q_value_percentiles.tolist()
            ),
            update_index=self.update_count,
        )

    def state_dict(self) -> dict:
        return {
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "update_count": self.update_count,
            "exploration_rng_state": self._rng.bit_generator.state,
            "torch_rng_state": torch.get_rng_state(),
        }

    def load_state_dict(self, state: dict) -> None:
        update_count = state.get("update_count")
        if not isinstance(update_count, int) or update_count < 0:
            raise ValueError("agent state has an invalid update count")
        exploration_rng = np.random.default_rng()
        exploration_rng.bit_generator.state = state["exploration_rng_state"]
        self.online.load_state_dict(state["online"], strict=True)
        self.target.load_state_dict(state["target"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.update_count = update_count
        self._rng = exploration_rng
        torch.set_rng_state(state["torch_rng_state"])
