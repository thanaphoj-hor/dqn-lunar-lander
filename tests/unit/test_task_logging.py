import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("code", [0, 7])
def test_logging_preserves_output_and_status(tmp_path, code):
    script = Path(__file__).resolve().parents[2] / "scripts" / "run_logged.py"
    sample = f"import sys; print('normal'); print('diagnostic', file=sys.stderr); sys.exit({code})"
    result = subprocess.run(
        [sys.executable, script, "probe", "-c", sample],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == code
    (log,) = (tmp_path / "logs").glob("probe-*.log")
    saved = log.read_text()
    for message in ("normal", "diagnostic"):
        assert message in result.stdout and message in saved
    assert f"Exit code: {code}" in saved
