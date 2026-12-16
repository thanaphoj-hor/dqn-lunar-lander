"""Offline diagnostics. Never append diagnostic trials to official results."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from .agent import DQNAgent
from .config import ConfigManager
from .env import EnvironmentFactory, EpisodeCase, TargetSide
from .evaluation.metrics import _boolean
from .evaluation.runner import EvaluationRunner
from .training.run_directory import RunDirectory
from .training.schedules import read_episode_schedule


def summarize(rows, geometry):
    centers = {"left": geometry.left_center, "right": geometry.right_center}
    half = geometry.zone_width / 2
    counts = {side: Counter() for side in centers}
    positions = {side: [] for side in centers}
    for row in rows:
        side = row["target_side"]
        count = counts[side]
        count["episodes"] += 1
        x = np.float32(row["final_x"])
        if not np.isfinite(x):
            raise ValueError("non-finite final_x")
        safe = _boolean(row["safe_landing"])
        pad = next(
            (
                name
                for name, center in centers.items()
                if np.float32(center - half) <= x <= np.float32(center + half)
            ),
            None,
        )
        expected = f"safe_{pad or 'outside'}" if safe else "other_failure"
        if (
            row["outcome"] != expected
            or _boolean(row["target_success"]) != (safe and pad == side)
            or (safe and _boolean(row["crash"]))
        ):
            raise ValueError(f"inconsistent landing at x={x} for {side}")
        if not safe:
            count["unsafe"] += 1
            continue
        positions[side].append(float(x))
        if pad:
            category = "correct" if pad == side else "opposite"
        else:
            category = "gap" if centers["left"] < x < centers["right"] else "outer"
        count[category] += 1

    result = {}
    for side, count in counts.items():
        xs = positions[side]
        n = count["episodes"]
        result[side] = {
            **{
                k: count[k]
                for k in ("episodes", "unsafe", "correct", "opposite", "gap", "outer")
            },
            "safe": len(xs),
            "safe_rate": len(xs) / n if n else None,
            "target_rate": count["correct"] / n if n else None,
            "safe_mean_x": fmean(xs) if xs else None,
            "safe_mean_abs_error": fmean(abs(x - centers[side]) for x in xs)
            if xs
            else None,
        }
    return result


@torch.inference_mode()
def trial(env, agent, geometry, side, seed):
    case = EpisodeCase(f"probe-{seed}-{side.value}", side, seed)
    obs, _ = env.reset(options={"episode_case": case})
    flips = steps = 0
    q_delta = 0.0
    while True:
        inputs = np.stack([obs, obs])
        inputs[:, 8] = (geometry.left_center, geometry.right_center)
        left, right = agent.online(torch.from_numpy(inputs).to(agent.device))
        flips += int(left.argmax() != right.argmax())
        q_delta += (left - right).abs().mean().item()
        steps += 1
        obs, _, done, timeout, info = env.step(agent.select_action(obs, epsilon=0.0))
        if done or timeout:
            decision = info["landing_decision"]
            return {
                "final_x": float(obs[0]),
                "safe": decision.safe_landing,
                "success": decision.target_success,
                "steps": steps,
                "flips": flips,
                "mean_abs_q_delta": q_delta / steps,
            }


def probe(run, config, pairs):
    logs = run.path / "logs"
    excluded = {
        case.reset_seed
        for case in read_episode_schedule(logs / config.evaluation.schedule_file)
    }
    excluded.update(
        case["reset_seed"]
        for case in json.loads((logs / "validation_schedule.json").read_text())
    )
    env = EnvironmentFactory(config).create("test")
    results = []
    try:
        seeds = config.training.seed_map()
        agent = DQNAgent.from_environment(
            env,
            config.dqn,
            config.training,
            device="cpu",
            seed=seeds["model"],
            exploration_seed=seeds["exploration"],
        )
        runner = EvaluationRunner(
            config, env, agent, run, run.path / "checkpoints/best.pt"
        )
        digest = runner.restore_agent()
        seed = 80100
        while len(results) < pairs:
            if seed not in excluded:
                left, right = [
                    trial(env, agent, config.environment, side, seed)
                    for side in TargetSide
                ]
                results.append(
                    {
                        "seed": seed,
                        "left": left,
                        "right": right,
                        "delta_x": right["final_x"] - left["final_x"],
                    }
                )
            seed += 1
    finally:
        env.close()
    trials = [p[s] for p in results for s in ("left", "right")]
    safe = [p["delta_x"] for p in results if p["left"]["safe"] and p["right"]["safe"]]
    steps = sum(t["steps"] for t in trials)
    return {
        "checkpoint_sha256": digest,
        "action_flip_rate": sum(t["flips"] for t in trials) / steps,
        "mean_abs_q_delta": sum(t["steps"] * t["mean_abs_q_delta"] for t in trials)
        / steps,
        "mean_delta_x": fmean(p["delta_x"] for p in results),
        "both_safe_pairs": len(safe),
        "both_safe_mean_delta_x": fmean(safe) if safe else None,
        "pairs": results,
    }


def analyze(path: Path, pairs: int):
    if pairs < 0:
        raise ValueError("pairs must be non-negative")
    config = ConfigManager.restore(path)
    report = {}
    for name, filename in (
        ("training", "logs/episodes.csv"),
        ("evaluation", "evaluation/results.csv"),
    ):
        if (path / filename).is_file():
            with (path / filename).open(newline="", encoding="utf-8") as stream:
                report[name] = summarize(csv.DictReader(stream), config.environment)
    if pairs and (path / "checkpoints/best.pt").is_file():
        report["probe"] = probe(RunDirectory.open_existing(path), config, pairs)
    elif pairs:
        print("No best.pt found. Skipping paired trials.")
    if not report:
        raise FileNotFoundError("No episode CSV or usable checkpoint found")
    output = path / "diagnostics/behavior.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument(
        "--pairs", default=20, type=int, help="Seed pairs for best.pt (0 for CSV only)"
    )
    args = parser.parse_args()
    print(analyze(args.run_dir, args.pairs))


if __name__ == "__main__":
    main()
