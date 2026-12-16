"""Coordinate task execution, console output and persistent logs."""

import subprocess
import sys
from pathlib import Path

from .console import configure_progress, log, write_console
from .file import open_task_log
from .progress import episode_summary

__all__ = ["configure_progress", "episode_summary", "log", "run_logged"]


def run_logged(
    task: str, args: list[str], directory: Path, *, cwd: Path | None = None
) -> int:
    if cwd is not None:
        directory = cwd / directory
    with open_task_log(directory, task) as stream:
        print(f"Log: {stream.name}", flush=True)
        with subprocess.Popen(
            [sys.executable, "-u", *args],
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ) as process:
            assert process.stdout is not None
            try:
                for chunk in iter(lambda: process.stdout.read1(65536), b""):
                    stream.write(chunk)
                    stream.flush()
                    write_console(chunk)
                code = process.wait()
            except KeyboardInterrupt:
                process.terminate()
                code = 130
        stream.write(f"\nExit code: {code}\n".encode())
    return code
