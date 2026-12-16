"""Mirror a Python task's combined output to the terminal and a per-run log."""

import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path


def run_logged(task: str, args: list[str], directory: Path) -> int:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    path = directory / f"{task}-{stamp}.log"
    print(f"Log: {path}", flush=True)
    with path.open("xb") as log:
        log.write(f"Task: {task} | Started (UTC): {stamp}\n".encode())
        with subprocess.Popen(
            [sys.executable, "-u", *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ) as process:
            assert process.stdout is not None
            for chunk in iter(lambda: process.stdout.read1(65536), b""):
                log.write(chunk)
                log.flush()
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
            code = process.wait()
        log.write(f"\nExit code: {code}\n".encode())
    return code


if __name__ == "__main__":
    raise SystemExit(run_logged(sys.argv[1], sys.argv[2:], Path("logs")))
