import subprocess
import sys
from pathlib import Path

import pytest

ENTRYPOINT = Path(__file__).resolve().parents[2] / "main.py"


@pytest.mark.parametrize(
    ("args", "status", "message"),
    [
        ([], 0, "train"),
        (["config"], 0, "LunarLander-v3"),
        (["train", "--help"], 0, "--max-episodes"),
        (["config", "--invalid-option"], 2, "unrecognized arguments"),
        (["unknown"], 2, "invalid choice"),
    ],
)
def test_entrypoint_from_external_directory(tmp_path, args, status, message):
    result = subprocess.run(
        [sys.executable, ENTRYPOINT, *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == status
    assert message in result.stdout + result.stderr
    assert not list(tmp_path.iterdir())
