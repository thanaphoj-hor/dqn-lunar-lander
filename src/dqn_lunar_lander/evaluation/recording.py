import csv
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dqn_lunar_lander.agent import DQNAgent
from dqn_lunar_lander.env import EpisodeCase, EpisodeRecord, TargetSide
from dqn_lunar_lander.training.run_directory import RunDirectory

from .runner import run_episode
from .video import validate_video

_METADATA_FIELDS = (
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
_SAFE_EPISODE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


@dataclass(frozen=True, slots=True)
class RecordingSummary:
    selected_count: int
    demo_attempts: int
    shortfall: int
    summary_path: Path


def fill_video_quota(
    config,
    environment,
    agent: DQNAgent,
    run_directory: RunDirectory,
    checkpoint_path: str | Path,
) -> RecordingSummary:
    results_path = run_directory.path / "evaluation" / "results.csv"
    with results_path.open(encoding="utf-8", newline="") as stream:
        results = list(csv.DictReader(stream))
    successful_evaluation_ids = {
        row["episode_id"] for row in results if _as_bool(row["target_success"])
    }

    metadata_path = run_directory.path / "videos" / "metadata.csv"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = _load_metadata(metadata_path, results, run_directory)
    selected = _choose_clips(
        metadata,
        successful_evaluation_ids,
        min_left=config.video.min_left,
        min_right=config.video.min_right,
        required=config.video.required_clips,
        run_path=run_directory.path,
    )
    existing_demos = [row for row in metadata if row["source"] == "demo"]
    attempts = len(existing_demos)
    rng = np.random.default_rng(config.training.seed_map()["demos"])
    excluded_seeds = {
        int(row["reset_seed"])
        for row in metadata
        if row.get("reset_seed") not in (None, "")
    }
    demo_index = max(
        (
            int(row["episode_id"].rsplit("-", 1)[-1])
            for row in existing_demos
        ),
        default=-1,
    ) + 1
    checkpoint_resolved = Path(checkpoint_path).resolve()
    run_path_resolved = run_directory.path.resolve()
    if not checkpoint_resolved.is_relative_to(run_path_resolved):
        raise ValueError("checkpoint must be inside the run directory")
    checkpoint_reference = checkpoint_resolved.relative_to(
        run_path_resolved
    ).as_posix()

    while (
        len(selected) < config.video.required_clips
        and attempts < config.video.max_extra_attempts
    ):
        side = _next_target_side(selected, config.video.min_left, config.video.min_right)
        seed = int(rng.integers(0, 2**32, dtype=np.uint32))
        while seed in excluded_seeds:
            seed = int(rng.integers(0, 2**32, dtype=np.uint32))
        excluded_seeds.add(seed)
        episode_id = f"demo-{demo_index:03d}"
        demo_index += 1
        case = EpisodeCase(episode_id, side, seed)
        video_path = run_directory.path / "videos" / "extra" / f"{episode_id}.mp4"
        record = run_episode(environment, agent, case, video_path=video_path)
        expected_fps = int(getattr(environment, "metadata", {}).get("render_fps", 50))
        validation = validate_video(video_path, expected_fps=expected_fps)
        row = _metadata_row(
            source="demo",
            record=record,
            checkpoint=checkpoint_reference,
            video_path=video_path.relative_to(run_directory.path),
            valid=validation.valid,
        )
        metadata.append(row)
        attempts += 1
        side_minimum = (
            config.video.min_left
            if side is TargetSide.LEFT
            else config.video.min_right
        )
        if (
            record.decision.target_success
            and validation.valid
            and (
                _side_count(selected, side) < side_minimum
                or len(selected) < config.video.required_clips
            )
        ):
            selected.append(row)

    _copy_selected(metadata, selected, run_directory.path)
    _write_metadata(metadata_path, metadata)
    summary_path = run_directory.path / "videos" / "recording_summary.json"
    summary = _summary(
        metadata,
        selected,
        attempts,
        config.video.required_clips,
        config.video.min_left,
        config.video.min_right,
    )
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return RecordingSummary(
        selected_count=len(selected),
        demo_attempts=attempts,
        shortfall=summary["shortfall"]["total"],
        summary_path=summary_path,
    )


def _load_metadata(path: Path, results: list[dict], run: RunDirectory) -> list[dict]:
    if path.exists():
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            row.setdefault("selected_path", "")
            row.setdefault(
                "target_success",
                row["outcome"] == f"safe_{row['target_side']}",
            )
            row["valid"] = _as_bool(row["valid"])
            row["selected"] = _as_bool(row["selected"])
        return rows
    rows = []
    for result in results:
        video_path = (
            run.path / "videos" / "evaluation" / f"{result['episode_id']}.mp4"
        )
        validation = validate_video(video_path)
        rows.append(
            {
                "source": "evaluation",
                "episode_id": result["episode_id"],
                "reset_seed": result["reset_seed"],
                "checkpoint": result["checkpoint"],
                "target_side": result["target_side"],
                "outcome": result["outcome"],
                "video_path": str(video_path.relative_to(run.path)),
                "valid": validation.valid,
                "selected": False,
                "selected_path": "",
            }
        )
    return rows


def _choose_clips(
    metadata: list[dict],
    successful_ids: set[str],
    *,
    min_left: int,
    min_right: int,
    required: int,
    run_path: Path,
) -> list[dict]:
    candidates = [
        row
        for row in metadata
        if (
            row["source"] == "evaluation"
            and row["episode_id"] in successful_ids
            or row["source"] == "demo"
            and _as_bool(row["target_success"])
        )
        and _as_bool(row["valid"])
        and validate_video(_resolve_run_path(run_path, row["video_path"])).valid
    ]
    chosen = []
    for side, minimum in (("left", min_left), ("right", min_right)):
        side_candidates = [row for row in candidates if row["target_side"] == side]
        chosen.extend(side_candidates[:minimum])
    for row in candidates:
        if len(chosen) >= required:
            break
        if row not in chosen:
            chosen.append(row)
    return chosen[:required]


def _next_target_side(
    selected: list[dict],
    min_left: int,
    min_right: int,
) -> TargetSide:
    left = _side_count(selected, TargetSide.LEFT)
    right = _side_count(selected, TargetSide.RIGHT)
    if left < min_left:
        return TargetSide.LEFT
    if right < min_right:
        return TargetSide.RIGHT
    return TargetSide.LEFT if left <= right else TargetSide.RIGHT


def _side_count(selected: list[dict], side: TargetSide) -> int:
    return sum(row["target_side"] == side.value for row in selected)


def _metadata_row(
    *,
    source: str,
    record: EpisodeRecord,
    checkpoint: str,
    video_path: Path,
    valid: bool,
) -> dict:
    return {
        "source": source,
        "episode_id": record.context.episode_id,
        "reset_seed": record.context.reset_seed,
        "checkpoint": checkpoint,
        "target_side": record.context.target_side.value,
        "outcome": record.decision.outcome.value,
        "target_success": record.decision.target_success,
        "video_path": str(video_path),
        "valid": valid,
        "selected": False,
        "selected_path": "",
    }


def _copy_selected(
    metadata: list[dict],
    selected: list[dict],
    run_path: Path,
) -> None:
    selected_directory = run_path / "videos" / "selected"
    selected_directory.mkdir(parents=True, exist_ok=True)
    selected_ids = {row["episode_id"] for row in selected}
    for row in metadata:
        row["selected"] = row["episode_id"] in selected_ids
        row["selected_path"] = ""
        if row["selected"]:
            if not _SAFE_EPISODE_ID.fullmatch(row["episode_id"]):
                raise ValueError(f"unsafe episode ID: {row['episode_id']!r}")
            destination = selected_directory / f"{row['episode_id']}.mp4"
            shutil.copy2(
                _resolve_run_path(run_path, row["video_path"]),
                destination,
            )
            row["selected_path"] = str(destination.relative_to(run_path))


def _write_metadata(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=_METADATA_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _summary(
    metadata: list[dict],
    selected: list[dict],
    attempts: int,
    required: int,
    min_left: int,
    min_right: int,
) -> dict:
    left = _side_count(selected, TargetSide.LEFT)
    right = _side_count(selected, TargetSide.RIGHT)
    counts = {
        source: {
            side: sum(
                row["source"] == source and row["target_side"] == side
                for row in metadata
            )
            for side in ("left", "right")
        }
        for source in ("evaluation", "demo")
    }
    return {
        "attempts": attempts,
        "counts_by_source_and_side": counts,
        "rejected_files": [
            row["video_path"] for row in metadata if not _as_bool(row["valid"])
        ],
        "selected_ids": [row["episode_id"] for row in selected],
        "selected_by_side": {"left": left, "right": right},
        "shortfall": {
            "left": max(0, min_left - left),
            "right": max(0, min_right - right),
            "total": max(0, required - len(selected)),
        },
    }


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if value in ("True", "true", "1", 1):
        return True
    if value in ("False", "false", "0", 0):
        return False
    raise ValueError(f"invalid boolean value: {value!r}")


def _resolve_run_path(run_path: Path, relative_path: str) -> Path:
    candidate = Path(relative_path)
    if candidate.is_absolute():
        raise ValueError(f"artifact path must be relative to run: {relative_path}")
    resolved = (run_path / candidate).resolve()
    if not resolved.is_relative_to(run_path.resolve()):
        raise ValueError(f"artifact path escapes run directory: {relative_path}")
    return resolved
