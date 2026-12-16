import csv
import json
import re
from itertools import count
from pathlib import Path

import numpy as np

from dqn_lunar_lander.config import ProjectConfig
from dqn_lunar_lander.env import EpisodeCase, TargetSide

from .run_directory import RunDirectory

_SAFE_EPISODE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


def build_episode_schedule(
    *,
    episode_count: int,
    left_count: int,
    seed: int,
    prefix: str,
    excluded_seeds: set[int] | None = None,
) -> tuple[EpisodeCase, ...]:
    if not 0 <= left_count <= episode_count:
        raise ValueError("left_count must be between zero and episode_count")
    if episode_count <= 0:
        raise ValueError("episode_count must be positive")
    rng = np.random.default_rng(seed)
    sides = [TargetSide.LEFT] * left_count + [TargetSide.RIGHT] * (
        episode_count - left_count
    )
    rng.shuffle(sides)
    excluded = set() if excluded_seeds is None else set(excluded_seeds)
    seeds = set(excluded)
    schedule_seeds = []
    while len(schedule_seeds) < episode_count:
        candidate = int(rng.integers(0, 2**32, dtype=np.uint32))
        if candidate not in seeds:
            seeds.add(candidate)
            schedule_seeds.append(candidate)
    return tuple(
        EpisodeCase(
            episode_id=f"{prefix}-{index:03d}",
            target_side=side,
            reset_seed=reset_seed,
        )
        for index, (side, reset_seed) in enumerate(zip(sides, schedule_seeds))
    )


def write_episode_schedule(path: Path, cases: tuple[EpisodeCase, ...]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("episode_id", "target_side", "reset_seed"),
        )
        writer.writeheader()
        for case in cases:
            writer.writerow(case.as_dict())


def read_episode_schedule(path: Path) -> tuple[EpisodeCase, ...]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["episode_id", "target_side", "reset_seed"]:
            raise ValueError(f"invalid episode schedule columns in {path}")
        cases = tuple(
            EpisodeCase(
                episode_id=row["episode_id"],
                target_side=TargetSide(row["target_side"]),
                reset_seed=int(row["reset_seed"]),
            )
            for row in reader
        )
    if len({case.episode_id for case in cases}) != len(cases):
        raise ValueError(f"duplicate episode IDs in {path}")
    if any(not _SAFE_EPISODE_ID.fullmatch(case.episode_id) for case in cases):
        raise ValueError(f"unsafe episode ID in {path}")
    if len({case.reset_seed for case in cases}) != len(cases):
        raise ValueError(f"duplicate reset seeds in {path}")
    return cases


def prepare_schedules(
    run: RunDirectory, config: ProjectConfig
) -> tuple[tuple[EpisodeCase, ...], tuple[EpisodeCase, ...]]:
    """Reuse the official assignments and reserve disjoint validation seeds."""
    filename = Path("logs") / config.evaluation.schedule_file
    path = run.path / filename
    seeds = config.training.seed_map()
    evaluation = config.evaluation
    if path.exists():
        cases = read_episode_schedule(path)
        left = sum(case.target_side is TargetSide.LEFT for case in cases)
        if (
            len(cases) != evaluation.episodes
            or left != evaluation.left_episodes
            or len(cases) - left != evaluation.right_episodes
        ):
            raise ValueError("saved evaluation schedule does not match config")
    else:
        cases = build_episode_schedule(
            episode_count=evaluation.episodes,
            left_count=evaluation.left_episodes,
            seed=seeds["evaluation"],
            prefix="evaluation",
        )
    count = config.training.validation_episodes
    validation = build_episode_schedule(
        episode_count=count,
        left_count=count // 2,
        seed=seeds["validation"],
        prefix="validation",
        excluded_seeds={case.reset_seed for case in cases},
    )
    write_episode_schedule(path, cases)
    run.update_manifest(evaluation_schedule=filename.as_posix())
    write_validation_schedule(run, validation)
    return cases, validation


def write_validation_schedule(
    run: RunDirectory, cases: tuple[EpisodeCase, ...]
) -> None:
    filename = "logs/validation_schedule.json"
    (run.path / filename).write_text(
        json.dumps([case.as_dict() for case in cases], indent=2) + "\n",
        encoding="utf-8",
    )
    run.update_manifest(validation_schedule=filename)


def diagnostic_seeds(run: RunDirectory, config: ProjectConfig):
    logs = run.path / "logs"
    excluded = {
        case.reset_seed
        for case in read_episode_schedule(logs / config.evaluation.schedule_file)
    }
    excluded.update(
        case["reset_seed"]
        for case in json.loads((logs / "validation_schedule.json").read_text())
    )
    return (seed for seed in count(80100) if seed not in excluded)
