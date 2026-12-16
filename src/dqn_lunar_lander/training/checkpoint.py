import os
import tempfile
from pathlib import Path

import torch

from dqn_lunar_lander.config.schemas.environment import FEATURES


def save_checkpoint(path: str | Path, state: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w+b",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as temporary:
        torch.save(state, temporary)
        temporary.flush()
        os.fsync(temporary.fileno())
    os.replace(temporary.name, path)


def load_checkpoint(path: str | Path, *, map_location="cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)


def verify_features(state: dict, expected: tuple[str, ...]) -> None:
    """Before feature metadata was saved, only the baseline order existed."""
    if state.get("features", FEATURES) != expected:
        raise ValueError("checkpoint feature order does not match environment")
