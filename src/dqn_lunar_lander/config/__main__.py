import argparse
from pathlib import Path

from . import ConfigError, ConfigManager


def main():
    parser = argparse.ArgumentParser(description="Validate project YAML configuration.")
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument(
        "--snapshot", type=Path, help="Compare against a saved run directory"
    )
    args = parser.parse_args()
    try:
        cfg = ConfigManager.load(args.config_dir)
        if args.snapshot:
            ConfigManager.restore(args.snapshot, requested=cfg)
    except ConfigError as exc:
        parser.error(str(exc))
    print(
        f"OK: {args.config_dir} | {cfg.environment.env_id} | "
        f"DQN {cfg.dqn.input_dim} -> {cfg.dqn.hidden_layers} -> {cfg.dqn.output_dim} | "
        f"limits: {cfg.training.max_episodes} episodes / {cfg.training.max_minutes} minutes"
    )


if __name__ == "__main__":
    main()
