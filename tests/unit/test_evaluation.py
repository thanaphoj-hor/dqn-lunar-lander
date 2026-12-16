import csv
import json
from pathlib import Path

import numpy as np
import pytest

from dqn_lunar_lander.agent import DQNAgent
from dqn_lunar_lander.config import ConfigManager
from dqn_lunar_lander.env import (
    EpisodeContext,
    EpisodeOutcome,
    EpisodeStatus,
    LandingDecision,
    RunMode,
    StartMode,
    TargetSide,
)
from dqn_lunar_lander.evaluation import EvaluationRunner
from dqn_lunar_lander.training import RunDirectory
from dqn_lunar_lander.training.checkpoint import save_checkpoint
from dqn_lunar_lander.training.schedules import (
    build_episode_schedule,
    write_episode_schedule,
)

ROOT = Path(__file__).resolve().parents[2]


class ToyEvaluationEnvironment:
    def reset(self, *, options):
        case = options["episode_case"]
        center = -0.3 if case.target_side is TargetSide.LEFT else 0.3
        self.context = EpisodeContext(
            run_id="eval-001",
            mode=RunMode.EVALUATION,
            start_mode=StartMode.AIR,
            episode_id=case.episode_id,
            reset_seed=case.reset_seed,
            target_side=case.target_side,
            target_x=center,
            zone_bounds=(center - 0.15, center + 0.15),
        )
        observation = np.zeros(9, dtype=np.float32)
        observation[8] = center
        return observation, {"episode_context": self.context}

    def step(self, action):
        outcome = (
            EpisodeOutcome.SAFE_LEFT
            if self.context.target_side is TargetSide.LEFT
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
        observation = np.zeros(9, dtype=np.float32)
        observation[0] = self.context.target_x
        observation[8] = self.context.target_x
        return observation, 200.5, True, False, {
            "landing_decision": decision,
            "base_reward": 0.5,
        }

    def close(self):
        pass


def test_frozen_evaluation_writes_all_scheduled_results_once(tmp_path):
    config = ConfigManager.load(ROOT / "configs")
    run_directory = RunDirectory.create(config, root=tmp_path, run_id="eval-001")
    seeds = config.training.seed_map()
    evaluation_cases = build_episode_schedule(
        episode_count=config.evaluation.episodes,
        left_count=config.evaluation.left_episodes,
        seed=seeds["evaluation"],
        prefix="evaluation",
    )
    validation_cases = build_episode_schedule(
        episode_count=config.training.validation_episodes,
        left_count=config.training.validation_episodes // 2,
        seed=seeds["validation"],
        prefix="validation",
        excluded_seeds={case.reset_seed for case in evaluation_cases},
    )
    write_episode_schedule(
        run_directory.path / "logs" / "evaluation_schedule.csv",
        evaluation_cases,
    )
    (run_directory.path / "logs" / "validation_schedule.json").write_text(
        json.dumps(
            [
                {
                    "episode_id": case.episode_id,
                    "target_side": case.target_side.value,
                    "reset_seed": case.reset_seed,
                }
                for case in validation_cases
            ]
        )
    )

    environment = ToyEvaluationEnvironment()
    agent = DQNAgent(
        config.dqn,
        config.training,
        observation_dim=9,
        action_count=4,
        seed=seeds["model"],
        exploration_seed=seeds["exploration"],
    )
    checkpoint_path = run_directory.path / "checkpoints" / "best.pt"
    checksum = (run_directory.path / "config_checksum.sha256").read_text()
    save_checkpoint(
        checkpoint_path,
        {
            "schema_version": 1,
            "run_id": run_directory.run_id,
            "config_checksum": checksum,
            "agent": agent.state_dict(),
        },
    )
    result = EvaluationRunner(
        config,
        environment,
        agent,
        run_directory,
        checkpoint_path,
    ).run()

    assert result.episodes == 20
    with result.results_path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 20
    assert len({row["episode_id"] for row in rows}) == 20
    assert sum(row["target_side"] == "left" for row in rows) == 10
    assert sum(row["target_side"] == "right" for row in rows) == 10
    assert all(row["target_success"] == "True" for row in rows)
    assert all(row["checkpoint_sha256"] == result.checkpoint_sha256 for row in rows)
    with pytest.raises(FileExistsError, match="official results already exist"):
        EvaluationRunner(
            config,
            environment,
            agent,
            run_directory,
            checkpoint_path,
        ).run()
