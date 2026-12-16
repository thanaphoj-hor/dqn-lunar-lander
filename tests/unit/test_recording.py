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
from dqn_lunar_lander.evaluation.recording import _choose_clips, fill_video_quota
from dqn_lunar_lander.evaluation.video import validate_video
from dqn_lunar_lander.training import RunDirectory

ROOT = Path(__file__).resolve().parents[2]


class ToyDemoEnvironment:
    def __init__(self):
        self.metadata = {"render_fps": 5}

    def reset(self, *, options):
        case = options["episode_case"]
        center = -0.3 if case.target_side is TargetSide.LEFT else 0.3
        self.context = EpisodeContext(
            run_id="record-001",
            mode=RunMode.DEMO,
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
            reason="demo success",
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

    def render(self):
        return np.full((120, 160, 3), 100, dtype=np.uint8)


def test_demo_recording_fills_side_quotas_without_changing_official_results(
    tmp_path,
):
    settings = ConfigManager.load(ROOT / "configs")
    video = settings.video.model_copy(
        update={
            "required_clips": 2,
            "min_left": 1,
            "min_right": 1,
            "max_extra_attempts": 2,
        }
    )
    config = settings.model_copy(update={"video": video})
    run = RunDirectory.create(settings, root=tmp_path, run_id="record-001")
    (run.path / "checkpoints").mkdir(exist_ok=True)
    checkpoint_path = run.path / "checkpoints" / "best.pt"
    checkpoint_path.write_bytes(b"checkpoint")
    results_path = run.path / "evaluation" / "results.csv"
    results_path.parent.mkdir()
    with results_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "episode_id",
                "target_success",
                "checkpoint",
                "reset_seed",
                "target_side",
                "outcome",
            ),
        )
        writer.writeheader()
        writer.writerow(
            {
                "episode_id": "evaluation-000",
                "target_success": True,
                "checkpoint": "checkpoints/best.pt",
                "reset_seed": 123,
                "target_side": "left",
                "outcome": "safe_left",
            }
        )
    original_results = results_path.read_bytes()
    agent = DQNAgent(
        config.dqn,
        config.training,
        observation_dim=9,
        action_count=4,
        seed=1,
        exploration_seed=2,
    )

    summary = fill_video_quota(
        config,
        ToyDemoEnvironment(),
        agent,
        run,
        checkpoint_path,
    )

    assert summary.selected_count == 2
    assert summary.demo_attempts == 2
    assert summary.shortfall == 0
    assert results_path.read_bytes() == original_results
    report = json.loads(summary.summary_path.read_text())
    assert report["selected_by_side"] == {"left": 1, "right": 1}
    with (run.path / "videos" / "metadata.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["source"] for row in rows] == ["evaluation", "demo", "demo"]
    assert sum(row["selected"] == "True" for row in rows) == 2
    for row in rows:
        if row["selected"] == "True":
            validation = validate_video(run.path / row["selected_path"])
            assert validation.valid
            assert validation.frames >= 11


def test_recording_rejects_metadata_video_paths_outside_the_run(tmp_path):
    row = {
        "source": "evaluation",
        "episode_id": "evaluation-000",
        "target_side": "left",
        "target_success": True,
        "valid": True,
        "video_path": "../outside.mp4",
    }

    with pytest.raises(ValueError, match="escapes run directory"):
        _choose_clips(
            [row],
            {"evaluation-000"},
            min_left=1,
            min_right=0,
            required=1,
            run_path=tmp_path / "run",
        )
