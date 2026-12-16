from pathlib import Path

from .comparator import compare
from .loader import load_config
from .snapshot import load_snapshot, save_snapshot
from .validator import ProjectConfig


class ConfigManager:
    @staticmethod
    def load(directory: str | Path = "configs") -> ProjectConfig:
        return load_config(Path(directory))

    @staticmethod
    def save_snapshot(config: ProjectConfig, run: str | Path) -> None:
        save_snapshot(config, Path(run))

    @staticmethod
    def restore(
        run: str | Path, *, requested: ProjectConfig | None = None
    ) -> ProjectConfig:
        saved = load_snapshot(Path(run))
        if requested is not None:
            compare(saved, requested)
        return saved
