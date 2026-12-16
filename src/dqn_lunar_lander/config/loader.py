from pathlib import Path

import yaml
from pydantic import ValidationError

from .validator import ProjectConfig


class ConfigError(ValueError):
    """Invalid file, setting, or saved experiment configuration."""


class UniqueKeyLoader(yaml.SafeLoader):
    """Keep safe YAML construction and reject silently overwritten settings."""

    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise yaml.YAMLError(
                f"duplicate key in mapping at line {node.start_mark.line + 1}"
            )
        return mapping


def load_config(directory: Path) -> ProjectConfig:
    raw = {}
    for name in ProjectConfig.model_fields:
        path = directory / f"{name}.yaml"
        if not path.exists() and not ProjectConfig.model_fields[name].is_required():
            continue
        try:
            raw[name] = yaml.load(
                path.read_text(encoding="utf-8"), Loader=UniqueKeyLoader
            )
        except (OSError, UnicodeError, yaml.YAMLError) as exc:
            raise ConfigError(f"{path}: {exc}") from exc
    try:
        return ProjectConfig.model_validate(raw)
    except ValidationError as exc:
        messages = []
        for error in exc.errors():
            loc = error["loc"]
            source = directory / f"{loc[0]}.yaml" if loc else directory
            field = ".".join(map(str, loc[1:]))
            messages.append(f"{source} {field}: {error['msg']}")
        raise ConfigError("\n".join(messages)) from exc
