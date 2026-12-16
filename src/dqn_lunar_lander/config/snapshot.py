from pathlib import Path

import yaml

from .checksum import checksums
from .loader import ConfigError, load_config
from .validator import ProjectConfig

CHECKSUM_FILE = "config_checksum.sha256"


def save_snapshot(config: ProjectConfig, run: Path) -> None:
    directory = run / "configs"
    if (run / CHECKSUM_FILE).exists():
        raise ConfigError(f"snapshot already exists in {run}")
    directory.mkdir(parents=True, exist_ok=False)
    for name, values in config.model_dump(mode="json").items():
        (directory / f"{name}.yaml").write_text(
            yaml.safe_dump(values, sort_keys=False), encoding="utf-8"
        )
    (run / CHECKSUM_FILE).write_text(checksums(run), encoding="utf-8")


def load_snapshot(run: Path) -> ProjectConfig:
    try:
        expected = (run / CHECKSUM_FILE).read_text(encoding="utf-8")
        actual = checksums(run)
    except (OSError, UnicodeError) as exc:
        raise ConfigError(f"cannot verify {run}: {exc}") from exc
    if expected != actual:
        raise ConfigError(f"configuration checksum mismatch in {run}")
    return load_config(run / "configs")
