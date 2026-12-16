"""Manage the local viewer and TensorBoard for one training session."""

import errno
import signal
import socket
import subprocess
import sys
import time
import webbrowser
from contextlib import contextmanager
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

HOST = "127.0.0.1"


def available_port(preferred: int) -> int:
    with socket.socket() as sock:
        try:
            sock.bind((HOST, preferred))
        except OSError as error:
            if error.errno != errno.EADDRINUSE:
                raise
            sock.bind((HOST, 0))
        return sock.getsockname()[1]


def wait_ready(process, url: str) -> None:
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Dashboard exited during startup at {url}")
        try:
            with urlopen(url, timeout=1) as response:
                if response.status == 200:
                    return
        except (OSError, HTTPException):
            pass
        time.sleep(0.2)
    raise TimeoutError(f"Dashboard did not start at {url}")


def launch(module, *args):
    return subprocess.Popen(
        [sys.executable, "-u", "-m", module, *args],
        start_new_session=True,
    )


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextmanager
def dashboards(run: Path, *, open_browser: bool):
    children = []
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        viewer_port = available_port(8765)
        board_port = available_port(6006)
        while board_port == viewer_port:
            board_port = available_port(0)
        children.append(
            launch(
                "dqn_lunar_lander.viewer",
                "--web",
                "--run-dir",
                str(run),
                "--port",
                str(viewer_port),
            )
        )
        children.append(
            launch(
                "tensorboard.main",
                "--logdir",
                str(run.parent.resolve()),
                "--host",
                HOST,
                "--port",
                str(board_port),
            )
        )
        for process, port, name in zip(
            children,
            (viewer_port, board_port),
            ("Live Viewer", "TensorBoard"),
            strict=True,
        ):
            url = f"http://{HOST}:{port}/"
            wait_ready(process, url)
            print(f"[{name}] {url}", flush=True)
            if open_browser:
                try:
                    webbrowser.open_new_tab(url)
                except (webbrowser.Error, OSError):
                    print(f"Open {url} manually.", flush=True)
        yield
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            for process in children:
                stop(process)
        finally:
            signal.signal(signal.SIGTERM, previous)
