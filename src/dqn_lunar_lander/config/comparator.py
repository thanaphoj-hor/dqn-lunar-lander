from .loader import ConfigError
from .validator import ProjectConfig


def compare(saved: ProjectConfig, requested: ProjectConfig) -> None:
    """Mode-specific values already coexist in the six files. Never mutate them."""

    def differences(left, right, prefix=""):
        for key, value in left.items():
            path = f"{prefix}{key}"
            if isinstance(value, dict):
                yield from differences(value, right[key], path + ".")
            elif value != right[key]:
                yield f"{path}: expected {value!r}, got {right[key]!r}"

    errors = list(differences(saved.model_dump(), requested.model_dump()))
    if errors:
        raise ConfigError("\n".join(errors))
