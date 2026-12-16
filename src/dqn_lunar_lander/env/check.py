from pathlib import Path

from dqn_lunar_lander.config import ConfigManager

from .contracts import RunMode
from .factory import EnvironmentFactory


def main() -> None:
    config = ConfigManager.load(Path("configs"))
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
