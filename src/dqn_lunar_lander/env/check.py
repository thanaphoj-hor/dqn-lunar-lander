import argparse
from pathlib import Path

from dqn_lunar_lander.config import ConfigManager

from .contracts import RunMode
from .factory import EnvironmentFactory


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check the wrapped LunarLander environment."
    )
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    config = ConfigManager.load(parser.parse_args().config_dir)
    environment = EnvironmentFactory(config, seed=config.training.master_seed).create(
        RunMode.TEST
    )
    try:
        environment.reset(seed=config.training.master_seed)
        environment.step(0)
    finally:
        environment.close()
    print("OK: wrapped LunarLander environment and episode checks")


if __name__ == "__main__":
    main()
