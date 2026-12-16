"""Run Poe development tasks through the shared task logger."""

import sys
from pathlib import Path

from dqn_lunar_lander.config.logging import run_logged

if __name__ == "__main__":
    raise SystemExit(run_logged(sys.argv[1], sys.argv[2:], Path("logs")))
