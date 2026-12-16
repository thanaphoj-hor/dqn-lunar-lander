import csv
import json
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from torch.utils.tensorboard import SummaryWriter

from dqn_lunar_lander.agent import DQNAgent, ReplayBuffer
from dqn_lunar_lander.config import ConfigManager, ProjectConfig
from dqn_lunar_lander.env import (
    EpisodeCase,
    EpisodeRecord,
    TargetSide,
)

from .checkpoint import load_checkpoint, save_checkpoint
from .monitor import TrainingMonitor
from .run_directory import RunDirectory
from .schedules import (
    build_episode_schedule,
    read_episode_schedule,
    write_episode_schedule,
)

_CSV_FIELDS = (
    "episode",
    "episode_id",
    "reset_seed",
    "target_side",
    "outcome",
    "target_success",
    "safe_landing",
    "wrong_zone_landing",
    "crash",
    "base_return",
    "reward_adjustment",
    "total_return",
    "steps",
    "final_x",
    "epsilon",
)


@dataclass(frozen=True, slots=True)
class TrainingResult:
    run_id: str
    episodes: int
    training_steps: int
    stop_reason: str
    latest_checkpoint: str
    best_checkpoint: str | None


class Trainer:
    def __init__(
        self,
        config: ProjectConfig,
        training_environment,
        validation_environment,
        agent: DQNAgent,
        replay: ReplayBuffer,
        run_directory: RunDirectory,
        *,
        max_episodes: int | None = None,
        tensorboard: bool = True,
    ):
        self.config = config
        self.training_environment = training_environment
        self.validation_environment = validation_environment
        self.agent = agent
        self.replay = replay
        self.run_directory = run_directory
        self.max_episodes = (
            config.training.max_episodes
            if max_episodes is None
            else min(max_episodes, config.training.max_episodes)
        )
        if self.max_episodes <= 0:
            raise ValueError("max_episodes must be positive")
        self.training_steps = 0
        self.completed_episodes = 0
        self.elapsed_before_resume = 0.0
        self.best_successes = -1
        self.best_mean_return = float("-inf")
        self.checks_without_success_improvement = 0
        self._start_time: float | None = None
        self.monitor = TrainingMonitor(config.training, run_directory.run_id)
        self._benchmark_reported = False
        self._episode_updates = []
        self._recent_updates = deque(maxlen=20)
        self._writer = (
            SummaryWriter(log_dir=str(run_directory.path / "logs" / "tensorboard"))
            if tensorboard
            else None
        )
        self.evaluation_cases = self._evaluation_schedule()
        self.validation_cases = self._make_validation_schedule()
        self._write_evaluation_schedule()
        self._write_validation_schedule()

    def run(self) -> TrainingResult:
        self._start_time = time.monotonic()
        budget_seconds = self.config.training.max_minutes * 60
        stop_reason = "episode_limit"
        try:
            while self.completed_episodes < self.max_episodes:
                if self.elapsed_seconds >= budget_seconds:
                    stop_reason = "time_budget"
                    break
                record, epsilon = self._train_episode()
                self.completed_episodes += 1
                self._write_episode(record, epsilon)
                self._write_monitor(record)
                self._record_benchmark()

                if (
                    self.completed_episodes
                    % self.config.training.validate_every_episodes
                    == 0
                ):
                    validation = self._validate()
                    self._write_validation(validation)
                    self._select_checkpoint(validation)
                    if self._should_stop_early():
                        stop_reason = "early_stopping"
                        if (
                            self.completed_episodes
                            % self.config.training.checkpoint_every_episodes
                            == 0
                        ):
                            self._save_numbered()
                        break

                if (
                    self.completed_episodes
                    % self.config.training.checkpoint_every_episodes
                    == 0
                ):
                    self._save_numbered()
                    self._save_latest()
                if self.elapsed_seconds >= budget_seconds:
                    stop_reason = "time_budget"
                    break

            if self.completed_episodes >= self.max_episodes:
                stop_reason = "episode_limit"
            self._save_latest(stop_reason=stop_reason)
            self.run_directory.update_manifest(
                completed_episodes=self.completed_episodes,
                training_steps=self.training_steps,
                elapsed_seconds=self.elapsed_seconds,
                stop_reason=stop_reason,
            )
            return TrainingResult(
                run_id=self.run_directory.run_id,
                episodes=self.completed_episodes,
                training_steps=self.training_steps,
                stop_reason=stop_reason,
                latest_checkpoint="checkpoints/latest.pt",
                best_checkpoint=(
                    "checkpoints/best.pt"
                    if (self.run_directory.path / "checkpoints" / "best.pt").exists()
                    else None
                ),
            )
        finally:
            if self._writer is not None:
                self._writer.flush()
                self._writer.close()
            self.training_environment.close()
            self.validation_environment.close()

    def resume(self, checkpoint_path: str | Path) -> None:
        if self.completed_episodes or self.training_steps:
            raise RuntimeError("cannot restore into a trainer that has already run")
        ConfigManager.restore(self.run_directory.path, requested=self.config)
        state = load_checkpoint(checkpoint_path, map_location="cpu")
        if state.get("run_id") != self.run_directory.run_id:
            raise ValueError("checkpoint belongs to a different run")
        if state.get("schema_version") != 1:
            raise ValueError("unsupported checkpoint schema version")
        checksum = (self.run_directory.path / "config_checksum.sha256").read_text(
            encoding="utf-8"
        )
        if state.get("config_checksum") != checksum:
            raise ValueError("checkpoint configuration checksum does not match")
        self.agent.load_state_dict(state["agent"])
        self.replay.load_state_dict(state["replay"])
        self._load_environment_state(state["training_environment"])
        self.training_steps = state["training_steps"]
        self.completed_episodes = state["completed_episodes"]
        self.elapsed_before_resume = state["elapsed_seconds"]
        self.best_successes = state["best_successes"]
        self.best_mean_return = state["best_mean_return"]
        self.checks_without_success_improvement = state[
            "checks_without_success_improvement"
        ]
        self._benchmark_reported = state.get("benchmark_reported", False)
        self.monitor.load_state_dict(state["monitor"])
        self.validation_cases = tuple(
            EpisodeCase(
                episode_id=item["episode_id"],
                target_side=TargetSide(item["target_side"]),
                reset_seed=item["reset_seed"],
            )
            for item in state["validation_cases"]
        )
        self._write_validation_schedule()

    @property
    def elapsed_seconds(self) -> float:
        active = 0 if self._start_time is None else time.monotonic() - self._start_time
        return self.elapsed_before_resume + active

    def _train_episode(self) -> tuple[EpisodeRecord, float]:
        observation, info = self.training_environment.reset()
        context = info["episode_context"]
        base_return = 0.0
        total_return = 0.0
        steps = 0
        self._episode_updates = []
        epsilon = self.agent.epsilon(self.training_steps)
        while True:
            epsilon = self.agent.epsilon(self.training_steps)
            action = self.agent.select_action(observation, epsilon=epsilon)
            next_observation, reward, terminated, truncated, info = (
                self.training_environment.step(action)
            )
            self.replay.add(
                observation,
                action,
                float(reward),
                next_observation,
                terminated,
                truncated,
            )
            self.training_steps += 1
            if (
                self.training_steps >= self.config.dqn.warmup_steps
                and self.training_steps % self.config.dqn.update_every_steps == 0
                and len(self.replay) >= self.config.dqn.batch_size
            ):
                try:
                    metrics = self.agent.update(
                        self.replay.sample(self.config.dqn.batch_size)
                    )
                except FloatingPointError as error:
                    self._write_update_error(error, context)
                else:
                    self._episode_updates.append(metrics)
                    self._recent_updates.append(metrics)
            base_return += info["base_reward"]
            total_return += reward
            steps += 1
            observation = next_observation
            if terminated or truncated:
                break

        decision = info["landing_decision"]
        record = EpisodeRecord(
            context=context,
            decision=decision,
            base_return=base_return,
            total_return=total_return,
            steps=steps,
            final_x=float(observation[0]),
        )
        return record, epsilon

    def _validate(self) -> dict:
        returns = []
        successes = 0
        for case in self.validation_cases:
            observation, _ = self.validation_environment.reset(
                options={"episode_case": case}
            )
            episode_return = 0.0
            while True:
                action = self.agent.select_action(observation, epsilon=0.0)
                observation, reward, terminated, truncated, info = (
                    self.validation_environment.step(action)
                )
                episode_return += reward
                if terminated or truncated:
                    break
            decision = info["landing_decision"]
            successes += int(decision.target_success)
            returns.append(episode_return)
        return {
            "episodes": len(self.validation_cases),
            "successes": successes,
            "mean_return": float(np.mean(returns)),
            "mean_return_std": float(np.std(returns, ddof=0)),
            "training_episode": self.completed_episodes,
        }

    def _select_checkpoint(self, validation: dict) -> None:
        successes = validation["successes"]
        mean_return = validation["mean_return"]
        better = (
            successes > self.best_successes
            or (
                successes == self.best_successes
                and mean_return > self.best_mean_return
            )
        )
        success_improved = (
            successes >= self.best_successes + self.config.training.min_improvement_successes
        )
        if better:
            self.best_successes = successes
            self.best_mean_return = mean_return
            save_checkpoint(
                self.run_directory.path / "checkpoints" / "best.pt",
                self._checkpoint_state(),
            )
            self.run_directory.update_manifest(
                best_checkpoint="checkpoints/best.pt",
                best_validation_successes=successes,
                best_validation_mean_return=mean_return,
            )
        if self.training_steps >= (
            self.config.dqn.warmup_steps + self.config.training.epsilon_decay_steps
        ):
            self.checks_without_success_improvement = (
                0
                if success_improved
                else self.checks_without_success_improvement + 1
            )

    def _should_stop_early(self) -> bool:
        decay_complete = self.training_steps >= (
            self.config.dqn.warmup_steps + self.config.training.epsilon_decay_steps
        )
        return (
            self.config.training.early_stopping_enabled
            and decay_complete
            and (
                self.checks_without_success_improvement
                >= self.config.training.patience_checks
            )
        )

    def _save_latest(self, *, stop_reason: str | None = None) -> None:
        path = self.run_directory.path / "checkpoints" / "latest.pt"
        save_checkpoint(path, self._checkpoint_state(stop_reason=stop_reason))
        self.run_directory.update_manifest(latest_checkpoint="checkpoints/latest.pt")

    def _save_numbered(self) -> None:
        path = (
            self.run_directory.path
            / "checkpoints"
            / f"episode-{self.completed_episodes:06d}.pt"
        )
        save_checkpoint(path, self._checkpoint_state())

    def _checkpoint_state(self, *, stop_reason: str | None = None) -> dict:
        return {
            "schema_version": 1,
            "run_id": self.run_directory.run_id,
            "config_checksum": (
                self.run_directory.path / "config_checksum.sha256"
            ).read_text(encoding="utf-8"),
            "agent": self.agent.state_dict(),
            "replay": self.replay.state_dict(),
            "training_environment": self._environment_state(),
            "training_steps": self.training_steps,
            "completed_episodes": self.completed_episodes,
            "elapsed_seconds": self.elapsed_seconds,
            "best_successes": self.best_successes,
            "best_mean_return": self.best_mean_return,
            "checks_without_success_improvement": (
                self.checks_without_success_improvement
            ),
            "benchmark_reported": self._benchmark_reported,
            "monitor": self.monitor.state_dict(),
            "validation_cases": [
                {
                    "episode_id": case.episode_id,
                    "target_side": case.target_side.value,
                    "reset_seed": case.reset_seed,
                }
                for case in self.validation_cases
            ],
            "stop_reason": stop_reason,
        }

    def _write_monitor(self, record: EpisodeRecord) -> None:
        metrics, warnings = self.monitor.add(
            record,
            episode=self.completed_episodes,
        )
        if metrics is not None:
            path = self.run_directory.path / "logs" / "rolling_metrics.csv"
            with path.open("a", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=tuple(metrics))
                if stream.tell() == 0:
                    writer.writeheader()
                writer.writerow(metrics)
            if self._writer is not None:
                for name, value in metrics.items():
                    if isinstance(value, (int, float)):
                        self._writer.add_scalar(
                            f"Diagnostics/{name}",
                            value,
                            self.completed_episodes,
                        )
        if warnings:
            path = self.run_directory.path / "logs" / "warnings.jsonl"
            with path.open("a", encoding="utf-8") as stream:
                for warning in warnings:
                    warning["reset_seed"] = record.context.reset_seed
                    warning["checkpoint_reference"] = "checkpoints/latest.pt"
                    stream.write(json.dumps(warning, sort_keys=True) + "\n")

    def _write_update_error(self, error: FloatingPointError, context) -> None:
        path = self.run_directory.path / "logs" / "errors.jsonl"
        report = {
            "run_id": self.run_directory.run_id,
            "episode": self.completed_episodes + 1,
            "reset_seed": context.reset_seed,
            "update_index": self.agent.update_count + 1,
            "metric": "DQN update",
            "error": str(error),
            "recent_losses": [item.loss for item in self._recent_updates],
            "checkpoint_reference": "checkpoints/latest.pt",
        }
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(report, sort_keys=True) + "\n")

    def _record_benchmark(self) -> None:
        benchmark_episodes = self.config.training.benchmark_episodes
        if self._benchmark_reported or self.completed_episodes < benchmark_episodes:
            return
        elapsed = self.elapsed_seconds
        seconds_per_episode = elapsed / self.completed_episodes
        remaining = max(0, self.max_episodes - self.completed_episodes)
        self.run_directory.update_manifest(
            benchmark={
                "episodes": self.completed_episodes,
                "elapsed_seconds": elapsed,
                "seconds_per_episode": seconds_per_episode,
                "estimated_remaining_seconds": remaining * seconds_per_episode,
            }
        )
        self._benchmark_reported = True

    def _environment_state(self) -> dict:
        return self.training_environment.get_wrapper_attr("state_dict")()

    def _load_environment_state(self, state: dict) -> None:
        self.training_environment.get_wrapper_attr("load_state_dict")(state)

    def _evaluation_schedule(self) -> tuple[EpisodeCase, ...]:
        path = self.run_directory.path / "logs" / "evaluation_schedule.csv"
        expected_count = self.config.evaluation.episodes
        if path.exists():
            cases = read_episode_schedule(path)
            if (
                len(cases) != expected_count
                or sum(case.target_side is TargetSide.LEFT for case in cases)
                != self.config.evaluation.left_episodes
                or sum(case.target_side is TargetSide.RIGHT for case in cases)
                != self.config.evaluation.right_episodes
            ):
                raise ValueError("saved evaluation schedule does not match config")
            return cases
        return build_episode_schedule(
            episode_count=expected_count,
            left_count=self.config.evaluation.left_episodes,
            seed=self.config.training.seed_map()["evaluation"],
            prefix="evaluation",
        )

    def _make_validation_schedule(self) -> tuple[EpisodeCase, ...]:
        return build_episode_schedule(
            episode_count=self.config.training.validation_episodes,
            left_count=self.config.training.validation_episodes // 2,
            seed=self.config.training.seed_map()["validation"],
            prefix="validation",
            excluded_seeds={case.reset_seed for case in self.evaluation_cases},
        )

    def _write_evaluation_schedule(self) -> None:
        path = self.run_directory.path / "logs" / "evaluation_schedule.csv"
        write_episode_schedule(path, self.evaluation_cases)
        self.run_directory.update_manifest(
            evaluation_schedule="logs/evaluation_schedule.csv"
        )

    def _write_validation_schedule(self) -> None:
        path = self.run_directory.path / "logs" / "validation_schedule.json"
        path.write_text(
            json.dumps(
                [
                    {
                        "episode_id": case.episode_id,
                        "target_side": case.target_side.value,
                        "reset_seed": case.reset_seed,
                    }
                    for case in self.validation_cases
                ],
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        self.run_directory.update_manifest(
            validation_schedule="logs/validation_schedule.json"
        )

    def _write_episode(self, record: EpisodeRecord, epsilon: float) -> None:
        path = self.run_directory.path / "logs" / "episodes.csv"
        row = {
            "episode": self.completed_episodes,
            "episode_id": record.context.episode_id,
            "reset_seed": record.context.reset_seed,
            "target_side": record.context.target_side.value,
            "outcome": record.decision.outcome.value,
            "target_success": record.decision.target_success,
            "safe_landing": record.decision.safe_landing,
            "wrong_zone_landing": record.decision.wrong_zone_landing,
            "crash": record.decision.crash,
            "base_return": record.base_return,
            "reward_adjustment": record.decision.reward_adjustment,
            "total_return": record.total_return,
            "steps": record.steps,
            "final_x": record.final_x,
            "epsilon": epsilon,
        }
        with path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=_CSV_FIELDS)
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        if self._writer is not None:
            step = self.completed_episodes
            self._writer.add_scalar("Training/Total_Return", record.total_return, step)
            self._writer.add_scalar("Training/Base_Return", record.base_return, step)
            self._writer.add_scalar(
                "Training/Landing_Adjustment",
                record.decision.reward_adjustment,
                step,
            )
            self._writer.add_scalar(
                "Training/Target_Success",
                float(record.decision.target_success),
                step,
            )
            self._writer.add_scalar(
                "Training/Epsilon",
                epsilon,
                step,
            )
            self._writer.add_scalar(
                "Training/Update_Available",
                float(bool(self._episode_updates)),
                step,
            )
            if self._episode_updates:
                metrics = {
                    "Loss": np.mean([item.loss for item in self._episode_updates]),
                    "Learning_Rate": self.agent.optimizer.param_groups[0]["lr"],
                    "Gradient_Norm": np.mean(
                        [item.gradient_norm for item in self._episode_updates]
                    ),
                    "Mean_Q_Value": np.mean(
                        [item.mean_q_value for item in self._episode_updates]
                    ),
                    "Max_Q_Value": np.mean(
                        [item.max_q_value for item in self._episode_updates]
                    ),
                    "Mean_Absolute_TD_Error": np.mean(
                        [
                            item.mean_absolute_td_error
                            for item in self._episode_updates
                        ]
                    ),
                }
                for name, value in metrics.items():
                    self._writer.add_scalar(f"Training/{name}", value, step)
                percentiles = np.mean(
                    [item.q_value_percentiles for item in self._episode_updates],
                    axis=0,
                )
                for name, value in zip(("P10", "P50", "P90"), percentiles):
                    self._writer.add_scalar(
                        f"Training/Q_Value_{name}",
                        value,
                        step,
                    )

    def _write_validation(self, result: dict) -> None:
        path = self.run_directory.path / "logs" / "validation.csv"
        with path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=tuple(result))
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(result)
        if self._writer is not None:
            step = result["training_episode"]
            self._writer.add_scalar(
                "Validation/Target_Successes",
                result["successes"],
                step,
            )
            self._writer.add_scalar(
                "Validation/Mean_Return",
                result["mean_return"],
                step,
            )
