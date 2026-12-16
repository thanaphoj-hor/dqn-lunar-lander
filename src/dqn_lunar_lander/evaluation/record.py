import argparse
import csv
from pathlib import Path

from dqn_lunar_lander.agent import DQNAgent
from dqn_lunar_lander.config import ConfigManager
from dqn_lunar_lander.env import EnvironmentFactory, RunMode
from dqn_lunar_lander.training.checkpoint import load_checkpoint
from dqn_lunar_lander.training.run_directory import RunDirectory

from .recording import fill_video_quota


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Record supplemental clips without changing evaluation results."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    arguments = parser.parse_args()

    run_directory = RunDirectory.open_existing(arguments.run_dir)
    config = ConfigManager.restore(
        run_directory.path,
        requested=ConfigManager.load(arguments.config_dir),
    )
    results_path = run_directory.path / "evaluation" / "results.csv"
    with results_path.open(encoding="utf-8", newline="") as stream:
        results = list(csv.DictReader(stream))
    if not results:
        raise ValueError("official evaluation results are empty")
    checkpoint_path = arguments.checkpoint or (
        run_directory.path / results[0]["checkpoint"]
    )
    state = load_checkpoint(checkpoint_path, map_location="cpu")
    if (
        state.get("run_id") != run_directory.run_id
        or state.get("config_checksum")
        != (run_directory.path / "config_checksum.sha256").read_text(
            encoding="utf-8"
        )
    ):
        raise ValueError("checkpoint is incompatible with this experiment")

    seeds = config.training.seed_map()
    environment = EnvironmentFactory(
        config,
        run_id=run_directory.run_id,
        seed=seeds["demos"],
        target_seed=seeds["demos"],
    ).create(RunMode.DEMO, render_mode="rgb_array")
    try:
        agent = DQNAgent.from_environment(
            environment,
            config.dqn,
            config.training,
            device=arguments.device,
            seed=seeds["model"],
            exploration_seed=seeds["exploration"],
        )
        agent.load_state_dict(state["agent"])
        summary = fill_video_quota(
            config,
            environment,
            agent,
            run_directory,
            checkpoint_path,
        )
    finally:
        environment.close()
    print(
        f"Selected {summary.selected_count} clips after "
        f"{summary.demo_attempts} demo attempts; shortfall "
        f"{summary.shortfall}. Summary: {summary.summary_path}"
    )


if __name__ == "__main__":
    main()
