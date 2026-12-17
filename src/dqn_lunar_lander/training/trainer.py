import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dqn_lunar_lander.agent import DQNAgent, ReplayBuffer
from dqn_lunar_lander.config import ConfigManager, ProjectConfig
from dqn_lunar_lander.config.logging import episode_summary, log
from dqn_lunar_lander.env import (
    EpisodeCase,
    EpisodeRecord,
    TargetSide,
)

from ..history import History
from .checkpoint import load_checkpoint, save_checkpoint, verify_features
from .logs import TrainingLogs
from .monitor import TrainingMonitor
from .run_directory import RunDirectory
from .schedules import prepare_schedules, write_validation_schedule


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
        on_best: Callable | None = None,
    ):
        self.on_best = on_best
        self.config = config
        self.training_environment = training_environment
        self.validation_environment = validation_environment
        self.agent = agent
        self.replay = replay
        self.run_directory = run_directory
        self.history = History(run_directory.path)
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
        self.evaluation_cases, self.validation_cases = prepare_schedules(
            run_directory, config
        )
        self.logs = TrainingLogs(
            run_directory.path / "logs",
            tensorboard=tensorboard,
            include_shaping=(
                config.reward.shaping == "target_relative" or config.extra_b.enabled
            ),
        )

    def _run_episode(self) -> bool:
        """Complete one episode and return whether validation requested a stop."""
        record, epsilon = self._train_episode()
        self.completed_episodes += 1
        step = self.completed_episodes
        self.logs.episode(
            step,
            record,
            epsilon,
            self._episode_updates,
            self.agent.optimizer.param_groups[0]["lr"],
        )
        metrics, warnings = self.monitor.add(record, episode=step)
        self.logs.diagnostics(step, record.context.reset_seed, metrics, warnings)
        self._record_benchmark()
        log.info(
            "[Train %d/%d] %s epsilon=%.4f elapsed=%.1fs",
            step, self.max_episodes, episode_summary(record), epsilon, self.elapsed_seconds,
        )
        if metrics is not None:
            log.info(
                "[Last %d] safe=%.1f%% target=%.1f%%",
                self.config.training.rolling_window,
                metrics["safe_landing_rate_pct"], metrics["target_success_rate_pct"],
            )

        training = self.config.training
        stop = False
        if step % training.validate_every_episodes == 0:
            validation = self._validate()
            self.logs.validation(validation)
            self._select_checkpoint(validation)
            stop = self._should_stop_early()
        if step % training.checkpoint_every_episodes == 0:
            self._save_numbered()
            if not stop:
                self._save_latest()
        return stop

    def run(self) -> TrainingResult:
        self._start_time = time.monotonic()
        log.info(
            "[Run %s] device=%s inputs=%d shaping=%s seed=%d",
            self.run_directory.run_id, self.agent.device, self.config.dqn.input_dim,
            self.config.reward.shaping, self.config.training.master_seed,
        )
        budget_seconds = self.config.training.max_minutes * 60
        stop_reason = "episode_limit"
        try:
            while self.completed_episodes < self.max_episodes:
                if self.elapsed_seconds >= budget_seconds:
                    stop_reason = "time_budget"
                    break
                if self._run_episode():
                    stop_reason = "early_stopping"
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
            self.logs.close()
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
        verify_features(state, self.config.feature_names)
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
        write_validation_schedule(self.run_directory, self.validation_cases)

    @property
    def elapsed_seconds(self) -> float:
        active = 0 if self._start_time is None else time.monotonic() - self._start_time
        return self.elapsed_before_resume + active

    def _train_episode(self) -> tuple[EpisodeRecord, float]:
        flight_totals = {}
        observation, info = self.training_environment.reset()
        context = info["episode_context"]
        base_return = shaping_return = 0.0
        total_return = 0.0
        steps = 0
        self._episode_updates = []
        actions = bytearray()
        epsilon = self.agent.epsilon(self.training_steps)
        while True:
            epsilon = self.agent.epsilon(self.training_steps)
            action = self.agent.select_action(observation, epsilon=epsilon)
            next_observation, reward, terminated, truncated, info = (
                self.training_environment.step(action)
            )
            actions.append(action)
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
            flight = info.get("extra_b", {})
            for key, value in flight.get("components", {}).items():
                flight_totals[key] = flight_totals.get(key, 0.0) + value
            base_return += info["base_reward"]
            shaping_return += info.get("shaping_correction", 0.0)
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
            shaping_return=shaping_return,
            total_return=total_return,
            steps=steps,
            final_x=float(observation[0]),
        )
        if flight_totals:
            self.logs.flight(self.completed_episodes + 1, record, flight, flight_totals)
        self.history.save("training", self.completed_episodes + 1, context, total_return, decision, actions)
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
        better = successes > self.best_successes or (
            successes == self.best_successes and mean_return > self.best_mean_return
        )
        log.info(
            "[Validation EP %d] target=%d/%d mean_reward=%.2f",
            self.completed_episodes, successes, validation["episodes"], mean_return,
        )
        success_improved = (
            successes
            >= self.best_successes + self.config.training.min_improvement_successes
        )
        if better:
            self.best_successes = successes
            self.best_mean_return = mean_return
            save_checkpoint(
                self.run_directory.path / "checkpoints" / "best.pt",
                self._checkpoint_state(),
            )
            log.info("[Checkpoint] Saved new best to %s", self.run_directory.path / "checkpoints/best.pt")
            self.run_directory.update_manifest(
                best_checkpoint="checkpoints/best.pt",
                best_validation_successes=successes,
                best_validation_mean_return=mean_return,
            )
            if self.on_best is not None:
                self.on_best(self.completed_episodes, self.agent.online)
        if self.training_steps >= (
            self.config.dqn.warmup_steps + self.config.training.epsilon_decay_steps
        ):
            self.checks_without_success_improvement = (
                0 if success_improved else self.checks_without_success_improvement + 1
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
            "features": self.config.feature_names,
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
            "validation_cases": [case.as_dict() for case in self.validation_cases],
            "stop_reason": stop_reason,
        }

    def _write_update_error(self, error: FloatingPointError, context) -> None:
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
        self.logs.append_event("errors.jsonl", report)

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
