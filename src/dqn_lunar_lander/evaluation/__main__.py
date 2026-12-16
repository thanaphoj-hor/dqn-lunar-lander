import argparse
from pathlib import Path

from dqn_lunar_lander.agent import DQNAgent
from dqn_lunar_lander.config import ConfigManager
from dqn_lunar_lander.config.logging import configure_progress
from dqn_lunar_lander.env import EnvironmentFactory, RunMode
from dqn_lunar_lander.training.run_directory import RunDirectory

from .runner import EvaluationRunner


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a frozen DQN checkpoint.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--record-videos",
        action="store_true",
        help="record RGB evaluation clips at the environment's native frame rate",
    )
    arguments = parser.parse_args()
    configure_progress()

    run_directory = RunDirectory.open_existing(arguments.run_dir)
    config = ConfigManager.restore(
        run_directory.path,
        requested=ConfigManager.load(arguments.config_dir),
    )
    checkpoint_path = arguments.checkpoint or (
        run_directory.path / "checkpoints" / "best.pt"
    )
    seeds = config.training.seed_map()
    environment = EnvironmentFactory(
        config,
        run_id=run_directory.run_id,
        seed=seeds["evaluation"],
        target_seed=seeds["evaluation"],
    ).create(
        RunMode.EVALUATION,
        render_mode="rgb_array" if arguments.record_videos else None,
    )
    try:
        agent = DQNAgent.from_environment(
            environment,
            config.dqn,
            config.training,
            device=arguments.device,
            seed=seeds["model"],
            exploration_seed=seeds["exploration"],
        )
        result = EvaluationRunner(
            config,
            environment,
            agent,
            run_directory,
            checkpoint_path,
            video_directory=(
                run_directory.path / "videos" / "evaluation"
                if arguments.record_videos
                else None
            ),
        ).run()
    finally:
        environment.close()
    print(
        f"Evaluated {result.episodes} episodes for run {result.run_id}. "
        f"Results: {result.results_path}"
    )


if __name__ == "__main__":
    main()
