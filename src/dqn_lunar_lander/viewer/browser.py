"""Loopback-only display for sessions without a desktop video driver."""

import errno
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from time import monotonic

import pygame
from PIL import Image

from .display import ACTIONS, BUTTONS, SIZE

PAGE = Path(__file__).with_name("index.html").read_bytes()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            mime, body = "text/html", PAGE
        elif path == "/history":
            mime, body = (
                "application/json",
                json.dumps(self.server.history.ranked()).encode(),
            )
        elif path == "/state":
            mime, body = (
                "application/json",
                json.dumps(
                    self.server.state
                    | {"stamp": str(self.server.history.path.stat().st_mtime_ns)}
                ).encode(),
            )
        elif path == "/frame":
            self.server.last_request = monotonic()
            mime, body = "image/jpeg", self.server.frame
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        action = self.path[1:]
        if self.headers.get("X-Viewer") != "1":
            self.send_error(400)
            return
        if (
            action.startswith("replay/")
            and action[7:].isascii()
            and action[7:].isdigit()
            and len(action) < 26
        ):
            action = int(action[7:])
        elif action not in (*BUTTONS, "Quit", "Live"):
            self.send_error(400)
            return
        self.server.actions.put(action)
        self.send_response(204)
        self.end_headers()


def jpeg(canvas):
    buffer = BytesIO()
    Image.frombytes("RGB", SIZE, pygame.image.tobytes(canvas, "RGB")).save(
        buffer, "JPEG", quality=88
    )
    return buffer.getvalue()


def _open_server(port):
    try:
        return ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError as error:
        if error.errno != errno.EADDRINUSE:
            raise
        print(
            f"Port {port} is already in use. Selecting a free local port.", flush=True
        )
        return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


def viewer_state(viewer):
    f = viewer.flight
    row = f.replay
    mode = (
        f"Replay #{row['id']} · {row['source']}" if row else f"Live · {viewer.selected}"
    )
    action = ACTIONS[f.actions[-1]] if viewer.active and f.actions else "Ready"
    return {"selected": row["id"] if row else None, "mode": mode, "action": action}


def serve(viewer, port, limit):
    canvas = pygame.Surface(SIZE)
    clock = pygame.time.Clock()
    with _open_server(port) as server:
        server.history = viewer.history
        server.state = {"selected": None, "mode": "Starting", "action": "Ready"}
        server.actions = Queue()
        server.frame = jpeg(canvas)
        server.last_request = 0
        Thread(target=server.serve_forever, daemon=True).start()
        print(
            f"Open http://127.0.0.1:{server.server_port} to watch {viewer.flight.run.run_id}",
            flush=True,
        )
        try:
            while viewer.running and (not limit or viewer.completed < limit):
                try:
                    viewer.handle(server.actions.get_nowait())
                except Empty:
                    pass
                if monotonic() - server.last_request < 1:
                    viewer.render(canvas)
                    server.frame = jpeg(canvas)
                    server.state = viewer_state(viewer)
                clock.tick(viewer.flight.fps)
        finally:
            server.shutdown()
