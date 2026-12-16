import csv
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from dqn_lunar_lander.agent import DQNAgent, ReplayBuffer
from dqn_lunar_lander.config import ConfigManager
from dqn_lunar_lander.env import (
    EpisodeContext,
    EpisodeOutcome,
    EpisodeRecord,
    EpisodeStatus,
    LandingDecision,
    RunMode,
    StartMode,
    TargetSide,
)
from dqn_lunar_lander.training import RunDirectory, Trainer, TrainingMonitor
from dqn_lunar_lander.training.checkpoint import load_checkpoint, save_checkpoint
from dqn_lunar_lander.training.logs import TrainingLogs
from dqn_lunar_lander.training.schedules import read_episode_schedule

ROOT = Path(__file__).resolve().parents[2]


class ToyEpisodeEnvironment(gym.Env):
    def __init__(self, *, scheduled=False):
        self.action_space = gym.spaces.Discrete(4)
        self.observation_space = gym.spaces.Box(
            low=-1,
            high=1,
            shape=(9,),
            dtype=np.float32,
        )
        self.scheduled = scheduled
        self._reset_rng = np.random.default_rng(4)
        self._target_rng = np.random.default_rng(5)
        self.current_context = None
        self.episode_index = 0
        self.closed = False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        case = (options or {}).get("episode_case")
        if self.scheduled and case is None:
            raise ValueError("scheduled case required")
        if case is None:
            side = (
                TargetSide.LEFT
                if self._target_rng.random() < 0.5
                else TargetSide.RIGHT
            )
            reset_seed = int(self._reset_rng.integers(0, 2**32))
            episode_id = f"train-{self.episode_index:03d}"
        else:
            side = case.target_side
            reset_seed = case.reset_seed
            episode_id = case.episode_id
        center = -0.3 if side is TargetSide.LEFT else 0.3
        self.current_context = EpisodeContext(
            run_id="toy",
            mode=RunMode.VALIDATION if self.scheduled else RunMode.TRAIN,
            start_mode=StartMode.AIR,
            episode_id=episode_id,
            reset_seed=reset_seed,
            target_side=side,
            target_x=center,
            zone_bounds=(center - 0.15, center + 0.15),
        )
        self.episode_index += 1
        return self._observation(), {"episode_context": self.current_context}

    def step(self, action):
        context = self.current_context
        outcome = (
            EpisodeOutcome.SAFE_LEFT
            if context.target_side is TargetSide.LEFT
            else EpisodeOutcome.SAFE_RIGHT
        )
        decision = LandingDecision(
            status=EpisodeStatus.SUCCESS,
            reason="toy success",
            outcome=outcome,
            target_success=True,
            safe_landing=True,
            reward_adjustment=200,
        )
        base_reward = 0.5
        adjustment = 200.0
        return self._observation(), base_reward + adjustment, True, False, {
            "landing_decision": decision,
            "base_reward": base_reward,
            "landing_adjustment": adjustment,
            "total_reward": base_reward + adjustment,
        }

    def get_wrapper_attr(self, name):
        return getattr(self, name)

    def state_dict(self):
        return {
            "reset_rng_state": self._reset_rng.bit_generator.state,
            "target_rng_state": self._target_rng.bit_generator.state,
            "episode_index": self.episode_index,
        }

    def load_state_dict(self, state):
        self._reset_rng.bit_generator.state = state["reset_rng_state"]
        self._target_rng.bit_generator.state = state["target_rng_state"]
        self.episode_index = state["episode_index"]

    def close(self):
        self.closed = True

    def _observation(self):
        result = np.zeros(9, dtype=np.float32)
        result[8] = self.current_context.target_x
        return result


@pytest.fixture
def config():
    settings = ConfigManager.load(ROOT / "configs")
    training = settings.training.model_copy(
        update={
            "max_episodes": 2,
            "max_minutes": 5,
            "validation_episodes": 2,
            "validate_every_episodes": 1,
            "checkpoint_every_episodes": 1,
            "benchmark_episodes": 1,
        }
    )
    dqn = settings.dqn.model_copy(
        update={
            "batch_size": 1,
            "warmup_steps": 1,
            "update_every_steps": 1,
            "replay_capacity": 10,
            "target_copy_every_updates": 1,
        }
    )
    return settings.model_copy(update={"training": training, "dqn": dqn})


def build_trainer(
    config,
    root: Path,
    run_id: str,
    max_episodes=None,
    run_directory=None,
    tensorboard=False,
):
    if run_directory is None:
        run_directory = RunDirectory.create(config, root=root, run_id=run_id)
    train_env = ToyEpisodeEnvironment()
    validation_env = ToyEpisodeEnvironment(scheduled=True)
    agent = DQNAgent(
        config.dqn,
        config.training,
        observation_dim=9,
        action_count=4,
        seed=3,
        exploration_seed=7,
    )
    replay = ReplayBuffer(10, (9,), seed=11, action_count=4)
    trainer = Trainer(
        config,
        train_env,
        validation_env,
        agent,
        replay,
        run_directory,
        max_episodes=max_episodes,
        tensorboard=tensorboard,
    )
    return trainer, train_env, validation_env


def test_run_directory_captures_config_and_environment_details(config, tmp_path):
    run = RunDirectory.create(config, root=tmp_path, run_id="run-001")
    manifest = json.loads((run.path / "manifest.json").read_text())

    assert manifest["run_id"] == "run-001"
    assert len((run.path / "config_checksum.sha256").read_text().splitlines()) == 7
    assert (run.path / "environment_info.json").exists()
    environment_info = json.loads(
        (run.path / "environment_info.json").read_text()
    )
    assert environment_info["accelerator"]["device"] == "cpu"
    assert all(
        (run.path / name).is_dir()
        for name in ("checkpoints", "configs", "logs", "plots", "videos")
    )
    with pytest.raises(FileExistsError):
        RunDirectory.create(config, root=tmp_path, run_id="run-001")
    with pytest.raises(ValueError, match="safe single path"):
        RunDirectory.create(config, root=tmp_path, run_id="../escape")


def test_episode_schedule_rejects_path_like_ids(tmp_path):
    schedule = tmp_path / "schedule.csv"
    schedule.write_text(
        "episode_id,target_side,reset_seed\n../escape,left,1\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unsafe episode ID"):
        read_episode_schedule(schedule)


def test_atomic_checkpoint_round_trip(config, tmp_path):
    path = tmp_path / "nested" / "state.pt"
    state = {"episode": 4, "scores": [1.0, 2.0]}
    save_checkpoint(path, state)
    assert load_checkpoint(path) == state


def test_trainer_logs_episodes_validates_and_saves_checkpoints(config, tmp_path):
    trainer, train_env, validation_env = build_trainer(
        config,
        tmp_path,
        run_id="train-001",
    )
    rng_state = trainer.agent._rng.bit_generator.state
    replay_size = len(trainer.replay)
    update_count = trainer.agent.update_count
    trainer._validate()
    assert trainer.agent._rng.bit_generator.state == rng_state
    assert len(trainer.replay) == replay_size
    assert trainer.agent.update_count == update_count
    result = trainer.run()

    assert result.episodes == 2
    assert result.training_steps == 2
    assert trainer.agent.update_count == 2
    assert result.stop_reason == "episode_limit"
    assert result.best_checkpoint == "checkpoints/best.pt"
    assert train_env.closed and validation_env.closed
    with (trainer.run_directory.path / "logs" / "episodes.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert float(rows[0]["total_return"]) == pytest.approx(
        float(rows[0]["base_return"]) + float(rows[0]["reward_adjustment"])
    )
    with (trainer.run_directory.path / "logs" / "validation.csv").open() as stream:
        validations = list(csv.DictReader(stream))
    assert [int(row["successes"]) for row in validations] == [2, 2]
    assert len(json.loads((trainer.run_directory.path / "logs" / "validation_schedule.json").read_text())) == 2
    assert (trainer.run_directory.path / "checkpoints" / "latest.pt").exists()
    assert (trainer.run_directory.path / "checkpoints" / "best.pt").exists()
    assert (trainer.run_directory.path / "checkpoints" / "episode-000001.pt").exists()
    assert (trainer.run_directory.path / "checkpoints" / "episode-000002.pt").exists()
    manifest = json.loads(
        (trainer.run_directory.path / "manifest.json").read_text()
    )
    assert manifest["benchmark"]["episodes"] == 1
    assert manifest["validation_schedule"] == "logs/validation_schedule.json"
    assert manifest["evaluation_schedule"] == "logs/evaluation_schedule.csv"
    validation_seeds = {
        row["reset_seed"]
        for row in json.loads(
            (trainer.run_directory.path / "logs" / "validation_schedule.json").read_text()
        )
    }
    evaluation_seeds = {
        int(row["reset_seed"])
        for row in csv.DictReader(
            (trainer.run_directory.path / "logs" / "evaluation_schedule.csv").open()
        )
    }
    assert validation_seeds.isdisjoint(evaluation_seeds)


def test_checkpoint_resume_continues_from_episode_boundary(config, tmp_path):
    first, _, _ = build_trainer(
        config,
        tmp_path,
        run_id="resume-001",
        max_episodes=1,
    )
    first.run()
    checkpoint = first.run_directory.path / "checkpoints" / "latest.pt"

    run_directory = RunDirectory.open_existing(first.run_directory.path)
    resumed, train_env, validation_env = build_trainer(
        config,
        tmp_path,
        run_id="resume-001",
        run_directory=run_directory,
    )
    resumed.resume(checkpoint)
    assert resumed.completed_episodes == 1
    result = resumed.run()

    assert result.episodes == 2
    assert result.training_steps == 2
    assert train_env.closed and validation_env.closed
    assert len(resumed.monitor._episodes) == 2


def test_training_monitor_warns_after_persistent_gaps_without_changing_returns(config):
    warnings_config = config.training.warnings.model_copy(
        update={
            "window_episodes": 4,
            "consecutive_windows": 2,
            "min_assignments_per_side": 2,
        }
    )
    training_config = config.training.model_copy(
        update={"rolling_window": 4, "warnings": warnings_config}
    )
    monitor = TrainingMonitor(training_config, "monitor-test")
    emitted = []
    for episode in range(1, 6):
        side = TargetSide.LEFT if episode % 2 else TargetSide.RIGHT
        outcome = (
            EpisodeOutcome.SAFE_LEFT
            if side is TargetSide.LEFT
            else EpisodeOutcome.SAFE_RIGHT
        )
        decision = LandingDecision(
            status=EpisodeStatus.FAILURE,
            reason="safe but wrong target",
            outcome=outcome,
            safe_landing=True,
        )
        record = EpisodeRecord(
            context=EpisodeContext(
                run_id="monitor-test",
                mode=RunMode.TRAIN,
                start_mode=StartMode.AIR,
                episode_id=f"ep-{episode}",
                reset_seed=episode,
                target_side=side,
                target_x=-0.3 if side is TargetSide.LEFT else 0.3,
                zone_bounds=(-0.4, -0.2) if side is TargetSide.LEFT else (0.2, 0.4),
            ),
            decision=decision,
            base_return=1.0,
            total_return=1.0,
            steps=10,
            final_x=0.0,
        )
        metrics, warnings = monitor.add(record, episode=episode)
        emitted.extend(warnings)
        if episode < 4:
            assert metrics is None
            assert not warnings

    assert {warning["trigger"] for warning in emitted} == {
        "stalled_target_success",
        "safe_target_gap",
    }
    assert all(warning["run_id"] == "monitor-test" for warning in emitted)
    assert metrics["safe_target_gap_pp"] == pytest.approx(100)
    assert all(row["total_return"] == 1.0 for row in monitor._episodes)


def test_early_stopping_can_be_disabled(config, tmp_path):
    trainer, _, _ = build_trainer(config, tmp_path, "no-early-stop")
    trainer.training_steps = (
        config.dqn.warmup_steps + config.training.epsilon_decay_steps
    )
    trainer.checks_without_success_improvement = config.training.patience_checks
    assert not trainer._should_stop_early()

    enabled_training = config.training.model_copy(
        update={"early_stopping_enabled": True}
    )
    enabled_config = config.model_copy(update={"training": enabled_training})
    enabled_trainer, _, _ = build_trainer(
        enabled_config,
        tmp_path,
        "early-stop",
    )
    enabled_trainer.training_steps = (
        enabled_config.dqn.warmup_steps
        + enabled_config.training.epsilon_decay_steps
    )
    enabled_trainer.checks_without_success_improvement = (
        enabled_config.training.patience_checks
    )
    assert enabled_trainer._should_stop_early()

def test_training_log_contract(config, tmp_path):
    trainer, _, _ = build_trainer(config, tmp_path, "logs-001", tensorboard=True)
    trainer.run()
    logs = trainer.run_directory.path / "logs"
    with (logs / "episodes.csv").open() as stream:
        assert next(csv.reader(stream)) == [
            "episode", "episode_id", "reset_seed", "target_side", "outcome",
            "target_success", "safe_landing", "wrong_zone_landing", "crash",
            "base_return", "reward_adjustment", "total_return", "steps", "final_x", "epsilon",
        ]
    events = EventAccumulator(str(logs / "tensorboard")).Reload()
    for name in (
        "Training/Reward_Per_Episode", "Training/Cumulative_Reward",
        "Training/Total_Return", "Training/Base_Return", "Training/Landing_Adjustment",
        "Training/Target_Success", "Training/Epsilon", "Training/Update_Available",
        "Training/Loss", "Training/Learning_Rate", "Training/Gradient_Norm",
        "Training/Mean_Q_Value", "Training/Max_Q_Value", "Training/Mean_Absolute_TD_Error",
        "Training/Q_Value_P10", "Training/Q_Value_P50", "Training/Q_Value_P90",
        "Validation/Target_Successes", "Validation/Mean_Return",
    ):
        assert [event.step for event in events.Scalars(name)] == [1, 2]
    assert [event.value for event in events.Scalars("Training/Reward_Per_Episode")] == [
        200.5, 200.5
    ]
    assert [event.value for event in events.Scalars("Training/Cumulative_Reward")] == [
        200.5, 401.0
    ]

    resumed_logs = TrainingLogs(logs, tensorboard=False)
    assert resumed_logs._cumulative_reward == 401.0
