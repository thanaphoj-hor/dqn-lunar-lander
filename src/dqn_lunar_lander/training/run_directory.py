from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import torch

from dqn_lunar_lander.config import ConfigManager, ProjectConfig


@dataclass(frozen=True, slots=True)
class RunDirectory:
    path: Path
    run_id: str

    @classmethod
    def create(
        cls,
        config: ProjectConfig,
        *,
        root: str | Path = "experiments",
        run_id: str | None = None,
        device: str = "cpu",
    ) -> RunDirectory:
        run_id = run_id or (
            datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
        )
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
            raise ValueError("run_id must be a safe single path component")
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        path = root / run_id
        path.mkdir(exist_ok=False)
        for name in ("checkpoints", "logs", "plots", "videos"):
            (path / name).mkdir()
        ConfigManager.save_snapshot(config, path)
        run = cls(path=path, run_id=run_id)
        run._write_json(
            path / "manifest.json",
            {
                "run_id": run_id,
                "created_at": datetime.now(UTC).isoformat(),
                "git_revision": run._git("rev-parse", "--verify", "HEAD"),
                "git_status": run._git("status", "--short"),
                "seeds": config.training.seed_map(),
                "config_snapshot": "configs/",
                "config_checksum": "config_checksum.sha256",
                "validation_schedule": None,
                "latest_checkpoint": None,
                "best_checkpoint": None,
                "stop_reason": None,
            },
        )
        run._write_json(
            path / "environment_info.json",
            run._environment_info(device=device),
        )
        return run

    @classmethod
    def open_existing(cls, path: str | Path) -> RunDirectory:
        path = Path(path)
        manifest_path = path / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        run_id = manifest.get("run_id")
        if not isinstance(run_id, str) or path.name != run_id:
            raise ValueError(f"invalid run manifest in {path}")
        ConfigManager.restore(path)
        return cls(path=path, run_id=run_id)

    def update_manifest(self, **updates) -> None:
        manifest_path = self.path / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.update(updates)
        self._write_json(manifest_path, manifest)

    @staticmethod
    def _write_json(path: Path, data: dict) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as temporary:
            json.dump(data, temporary, indent=2, sort_keys=True)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary.name, path)

    @staticmethod
    def _git(*arguments: str) -> str:
        root = Path(__file__).resolve().parents[3]
        result = subprocess.run(
            ["git", *arguments],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    @staticmethod
    def _environment_info(*, device: str) -> dict:
        uv_version = subprocess.run(
            ["uv", "--version"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        package_names = (
            "gymnasium",
            "numpy",
            "torch",
            "matplotlib",
            "moviepy",
            "pandas",
            "tensorboard",
            "pyyaml",
            "pydantic",
        )
        return {
            "python": sys.version,
            "uv": uv_version,
            "dependencies": {name: version(name) for name in package_names},
            "os": platform.platform(),
            "architecture": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "accelerator": {
                "cuda_available": torch.cuda.is_available(),
                "device": (
                    torch.cuda.get_device_name(0)
                    if device.startswith("cuda") and torch.cuda.is_available()
                    else device
                ),
            },
        }
