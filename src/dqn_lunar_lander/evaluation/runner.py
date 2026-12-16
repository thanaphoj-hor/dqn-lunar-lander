import csv
import hashlib
import json
import os
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from dqn_lunar_lander.agent import DQNAgent
from dqn_lunar_lander.config import ConfigManager, ProjectConfig
from dqn_lunar_lander.env import EpisodeCase, EpisodeRecord
from dqn_lunar_lander.training.checkpoint import load_checkpoint
from dqn_lunar_lander.training.run_directory import RunDirectory
from dqn_lunar_lander.training.schedules import read_episode_schedule

from .video import VideoRecorder, validate_video

_RESULT_FIELDS = (
    "run_id",
    "episode_id",
    "target_side",
    "reset_seed",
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
    "checkpoint",
    "checkpoint_sha256",
)


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    run_id: str
    episodes: int
    results_path: Path
    checkpoint_sha256: str


def run_episode(
    environment,
    agent: DQNAgent,
    case: EpisodeCase,
    *,
    video_path: Path | None = None,
) -> EpisodeRecord:
    observation, info = environment.reset(options={"episode_case": case})
    context = info["episode_context"]
    base_return = 0.0
    total_return = 0.0
    steps = 0
    recorder = (
        nullcontext(None)
        if video_path is None
        else VideoRecorder(
            video_path,
            fps=int(getattr(environment, "metadata", {}).get("render_fps", 50)),
        )
    )
    with recorder as video:
        if video is not None:
            video.add_frame(
                environment.render(),
                episode_id=context.episode_id,
                target_side=context.target_side.value,
                cumulative_reward=total_return,
                outcome="in progress",
            )
        while True:
            action = agent.select_action(observation, epsilon=0.0)
            observation, reward, terminated, truncated, info = environment.step(action)
            base_return += info["base_reward"]
            total_return += reward
            steps += 1
            finished = terminated or truncated
            if video is not None:
                decision = info["landing_decision"]
                video.add_frame(
                    environment.render(),
                    episode_id=context.episode_id,
                    target_side=context.target_side.value,
                    cumulative_reward=total_return,
                    outcome=decision.outcome.value if finished else "in progress",
                )
            if finished:
                if video is not None:
                    video.repeat_last_frame(video.fps * 2 - 1)
                break

    return EpisodeRecord(
        context=context,
        decision=info["landing_decision"],
        base_return=base_return,
        total_return=total_return,
        steps=steps,
        final_x=float(observation[0]),
    )


class EvaluationRunner:
    def __init__(
        self,
        config: ProjectConfig,
        environment,
        agent: DQNAgent,
        run_directory: RunDirectory,
        checkpoint_path: str | Path,
        *,
        video_directory: str | Path | None = None,
    ):
        self.config = config
        self.environment = environment
        self.agent = agent
        self.run_directory = run_directory
        run_path = run_directory.path.resolve()
        self.checkpoint_path = Path(checkpoint_path).resolve()
        if not self.checkpoint_path.is_relative_to(run_path):
            raise ValueError("checkpoint must be inside the run directory")
        self.checkpoint_reference = self.checkpoint_path.relative_to(run_path)
        self.video_directory = (
            None if video_directory is None else Path(video_directory)
        )
        if self.video_directory is not None:
            self.video_directory = self.video_directory.resolve()
            if not self.video_directory.is_relative_to(run_path):
                raise ValueError("video directory must be inside the run directory")

    def restore_agent(self) -> str:
        checkpoint = load_checkpoint(self.checkpoint_path, map_location="cpu")
        if checkpoint.get("schema_version") != 1:
            raise ValueError("unsupported checkpoint schema version")
        if checkpoint.get("run_id") != self.run_directory.run_id:
            raise ValueError("checkpoint belongs to a different run")
        expected_checksum = (
            self.run_directory.path / "config_checksum.sha256"
        ).read_text(encoding="utf-8")
        if checkpoint.get("config_checksum") != expected_checksum:
            raise ValueError("checkpoint configuration checksum does not match")
        ConfigManager.restore(self.run_directory.path, requested=self.config)
        self.agent.load_state_dict(checkpoint["agent"])
        self.agent.online.eval()
        return hashlib.sha256(self.checkpoint_path.read_bytes()).hexdigest()

    def run(self) -> EvaluationResult:
        schedule = self._load_schedule()
        checkpoint_hash = self.restore_agent()

        output_path = self.run_directory.path / "evaluation" / "results.csv"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists():
            raise FileExistsError(f"official results already exist: {output_path}")
        records = []
        video_metadata = []
        for case in schedule:
            video_path = (
                None
                if self.video_directory is None
                else self.video_directory / f"{case.episode_id}.mp4"
            )
            record = run_episode(
                self.environment,
                self.agent,
                case,
                video_path=video_path,
            )
            records.append(record)
            if video_path is not None:
                expected_fps = int(
                    getattr(self.environment, "metadata", {}).get("render_fps", 50)
                )
                validation = validate_video(
                    video_path,
                    expected_fps=expected_fps,
                )
                video_metadata.append(
                    {
                        "source": "evaluation",
                        "episode_id": case.episode_id,
                        "reset_seed": case.reset_seed,
                        "checkpoint": self.checkpoint_reference.as_posix(),
                        "target_side": record.context.target_side.value,
                        "outcome": record.decision.outcome.value,
                        "target_success": record.decision.target_success,
                        "video_path": str(
                            video_path.resolve().relative_to(
                                self.run_directory.path.resolve()
                            )
                        ),
                        "valid": validation.valid,
                        "selected": False,
                        "selected_path": "",
                    }
                )
        self._write_results(output_path, records, checkpoint_hash)
        if video_metadata:
            self._write_video_metadata(video_metadata)
        return EvaluationResult(
            run_id=self.run_directory.run_id,
            episodes=len(records),
            results_path=output_path,
            checkpoint_sha256=checkpoint_hash,
        )

    def _load_schedule(self) -> tuple[EpisodeCase, ...]:
        path = self.run_directory.path / "logs" / "evaluation_schedule.csv"
        cases = read_episode_schedule(path)
        if len(cases) != self.config.evaluation.episodes:
            raise ValueError("evaluation schedule has the wrong number of episodes")
        if (
            sum(case.target_side.value == "left" for case in cases)
            != self.config.evaluation.left_episodes
            or sum(case.target_side.value == "right" for case in cases)
            != self.config.evaluation.right_episodes
        ):
            raise ValueError("evaluation schedule does not match target quotas")
        validation_path = self.run_directory.path / "logs" / "validation_schedule.json"
        validation_cases = json.loads(validation_path.read_text(encoding="utf-8"))
        validation_seeds = {case["reset_seed"] for case in validation_cases}
        if validation_seeds & {case.reset_seed for case in cases}:
            raise ValueError("evaluation and validation reset seeds overlap")
        return cases


    def _write_video_metadata(self, rows: list[dict]) -> None:
        path = self.run_directory.path / "videos" / "metadata.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = (
            "source",
            "episode_id",
            "reset_seed",
            "checkpoint",
            "target_side",
            "outcome",
            "target_success",
            "video_path",
            "valid",
            "selected",
            "selected_path",
        )
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def _write_results(
        self,
        output_path: Path,
        records: list[EpisodeRecord],
        checkpoint_hash: str,
    ) -> None:
        checkpoint_reference = self.checkpoint_reference.as_posix()
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=output_path.parent,
            prefix=".results.",
            delete=False,
        ) as temporary:
            writer = csv.DictWriter(temporary, fieldnames=_RESULT_FIELDS)
            writer.writeheader()
            for record in records:
                decision = record.decision
                writer.writerow(
                    {
                        "run_id": self.run_directory.run_id,
                        "episode_id": record.context.episode_id,
                        "target_side": record.context.target_side.value,
                        "reset_seed": record.context.reset_seed,
                        "outcome": decision.outcome.value,
                        "target_success": decision.target_success,
                        "safe_landing": decision.safe_landing,
                        "wrong_zone_landing": decision.wrong_zone_landing,
                        "crash": decision.crash,
                        "base_return": record.base_return,
                        "reward_adjustment": decision.reward_adjustment,
                        "total_return": record.total_return,
                        "steps": record.steps,
                        "final_x": record.final_x,
                        "checkpoint": checkpoint_reference,
                        "checkpoint_sha256": checkpoint_hash,
                    }
                )
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary.name, output_path)

