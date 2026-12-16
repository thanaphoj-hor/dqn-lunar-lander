"""Timestamped per-task log files."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO


@contextmanager
def open_task_log(directory: Path, task: str) -> Iterator[BinaryIO]:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    path = directory / f"{task}-{stamp}.log"
    with path.open("xb") as stream:
        stream.write(f"Task: {task} | Started (UTC): {stamp}\n".encode())
        stream.flush()
        yield stream
