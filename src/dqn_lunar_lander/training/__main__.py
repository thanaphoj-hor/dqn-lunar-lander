import argparse
from contextlib import nullcontext
from pathlib import Path

import torch

from dqn_lunar_lander.agent import DQNAgent, ReplayBuffer
from dqn_lunar_lander.config import ConfigManager, ProjectConfig
from dqn_lunar_lander.config.logging import configure_progress
from dqn_lunar_lander.env import EnvironmentFactory, RunMode
from dqn_lunar_lander.viewer.recording import BestRecorder

from .dashboard import dashboards
from .run_directory import RunDirectory
from .trainer import Trainer


def _preflight(config) -> None:
    environment = EnvironmentFactory(
        config,
        seed=config.training.master_seed,
    ).create(RunMode.TEST)
    try:
        environment.reset(seed=config.training.master_seed)
        environment.step(0)
    finally:
        environment.close()


def _load_config(config_directory, precision, extra_b=False):
    config = ConfigManager.load(config_directory)
    if not precision and not extra_b:
        return config
    data = config.model_dump()
    if precision:
        data["reward"]["precision_enabled"] = True
    if extra_b:
        data["extra_b"]["enabled"] = True
        data["environment"]["start_mode"] = "ground"
    return ProjectConfig.model_validate(data)


def run_training(
    *,
    config_directory: Path,
    output_directory: Path,
    run_id: str | None,
    resume: Path | None,
    max_episodes: int | None,
    device: str,
    record_best: bool = True,
    precision: bool = False,
    extra_b: bool = False,
    monitor: bool = False,
    open_browser: bool = True,
) -> None:
    config = _load_config(config_directory, precision, extra_b)
    _preflight(config)
    if resume is None:
        run_directory = RunDirectory.create(
            config,
            root=output_directory,
            run_id=run_id,
            device=device,
        )
    else:
        if run_id is not None:
            raise ValueError("--run-id cannot be used with --resume")
        run_directory = RunDirectory.open_existing(resume)
        ConfigManager.restore(run_directory.path, requested=config)

    seeds = config.training.seed_map()
    training_environment = EnvironmentFactory(
        config,
        run_id=run_directory.run_id,
        seed=seeds["training_resets"],
        target_seed=seeds["targets"],
    ).create(RunMode.TRAIN)
    try:
        validation_environment = EnvironmentFactory(
            config,
            run_id=run_directory.run_id,
            seed=seeds["validation"],
            target_seed=seeds["validation"],
        ).create(RunMode.VALIDATION)
    except Exception:
        training_environment.close()
        raise

    recorder = BestRecorder(run_directory.path) if record_best else None
    try:
        agent = DQNAgent.from_environment(
            training_environment,
            config.dqn,
            config.training,
            device=device,
            seed=seeds["model"],
            exploration_seed=seeds["exploration"],
        )
        replay = ReplayBuffer(
            config.dqn.replay_capacity,
            training_environment.observation_space.shape,
            seed=seeds["replay"],
            action_count=training_environment.action_space.n,
        )
        trainer = Trainer(
            config,
            training_environment,
            validation_environment,
            agent,
            replay,
            run_directory,
            max_episodes=max_episodes,
            on_best=recorder.submit if recorder else None,
        )
        if resume is not None:
            trainer.resume(run_directory.path / "checkpoints" / "latest.pt")
        services = (
            dashboards(run_directory.path, open_browser=open_browser)
            if monitor
            else nullcontext()
        )
        with services:
            result = trainer.run()
    except Exception:
        training_environment.close()
        validation_environment.close()
        raise
    finally:
        if recorder:
            recorder.close()
    print(
        f"Run {result.run_id}: {result.episodes} episodes, "
        f"{result.training_steps} steps; stopped: {result.stop_reason}. "
        f"Artifacts: {run_directory.path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the LunarLander DQN baseline.")
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--output-dir", type=Path, default=Path("experiments"))
    parser.add_argument("--run-id")
    parser.add_argument(
        "--resume",
        type=Path,
        help="resume from an existing run directory's latest checkpoint",
    )
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--no-record-best",
        action="store_true",
        help="Skip automatic left/right checkpoint previews",
    )
    parser.add_argument(
        "--precision",
        action="store_true",
        help="Reward centered, simultaneous two-leg touchdowns",
    )
    parser.add_argument(
        "--extra_b",
        "--extra-b",
        dest="extra_b",
        action="store_true",
        help="Enable the separate ground-takeoff Extra B experiment",
    )
    parser.add_argument(
        "--monitor", action="store_true", help="Launch Live Viewer and TensorBoard"
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Print dashboard URLs without opening tabs",
    )
    arguments = parser.parse_args()
    configure_progress()
    run_training(
        config_directory=arguments.config_dir,
        output_directory=arguments.output_dir,
        run_id=arguments.run_id,
        resume=arguments.resume,
        max_episodes=arguments.max_episodes,
        device=arguments.device,
        record_best=not arguments.no_record_best,
        precision=arguments.precision,
        extra_b=arguments.extra_b,
        monitor=arguments.monitor,
        open_browser=not arguments.no_browser,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
