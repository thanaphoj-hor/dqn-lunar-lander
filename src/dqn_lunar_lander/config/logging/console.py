"""Live episode messages and raw task output."""

import logging
import sys

log = logging.getLogger("dqn_lunar_lander.progress")


def configure_progress() -> None:
    log.setLevel(logging.INFO)
    if not log.handlers:
        log.addHandler(logging.StreamHandler())
    log.propagate = False


def write_console(chunk: bytes) -> None:
    sys.stdout.buffer.write(chunk)
    sys.stdout.buffer.flush()
