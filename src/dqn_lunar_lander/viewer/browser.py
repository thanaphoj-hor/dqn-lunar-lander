"""Loopback-only display for sessions without a desktop video driver."""

import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from queue import Empty, Queue
from threading import Thread
from time import monotonic

import pygame
from PIL import Image

from .display import BUTTONS, SIZE

PAGE = b"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Lunar Lander | Live preview</title>
<style>
body{margin:0;background:#0b1321;display:grid;place-content:center;min-height:100vh}
img{width:min(100vw,177.77vh,1280px);display:block;cursor:pointer;aspect-ratio:16/9}
</style>
<img alt="Live checkpoint preview" draggable="false" id="flight">
<script>
const image=document.getElementById("flight");
function refresh(){image.src="/frame?t="+Date.now()}
image.onload=()=>setTimeout(refresh,16);
image.onerror=()=>setTimeout(refresh,1000);
function send(action){fetch("/"+action,{method:"POST",headers:{"X-Viewer":"1"}})}
image.onclick=e=>{
 const x=e.offsetX*1280/image.clientWidth,y=e.offsetY*720/image.clientHeight;
 const i=Math.floor((x-20)/129);
 if(y>=660&&y<703&&i>=0&&i<7&&x-20-i*129<117)
   send(["Pause","Next","1x","2x","4x","Best","Latest"][i]);
};
document.onkeydown=e=>{
 const a={" ":"Pause",n:"Next","1":"1x","2":"2x","4":"4x",b:"Best",l:"Latest",Escape:"Quit"}[e.key];
 if(a&&!e.repeat){e.preventDefault();send(a)}
};
refresh();
</script></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            mime, body = "text/html", PAGE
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
        if self.headers.get("X-Viewer") != "1" or action not in (*BUTTONS, "Quit"):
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
        print(f"Port {port} is already in use. Selecting a free local port.", flush=True)
        return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


def serve(viewer, port, limit):
    canvas = pygame.Surface(SIZE)
    clock = pygame.time.Clock()
    with _open_server(port) as server:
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
                clock.tick(viewer.flight.fps)
        finally:
            server.shutdown()
