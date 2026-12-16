import argparse
import os
import time
from pathlib import Path

import pygame

from ..history import History
from .display import BUTTONS, SIZE, button, controls, draw, text
from .flight import Flight

KEYS = {
    pygame.K_SPACE: "Pause",
    pygame.K_n: "Next",
    pygame.K_1: "1x",
    pygame.K_2: "2x",
    pygame.K_4: "4x",
    pygame.K_b: "Best",
    pygame.K_l: "Latest",
    pygame.K_ESCAPE: "Quit",
}


def command(event):
    if event.type == pygame.QUIT:
        return "Quit"
    if event.type == pygame.KEYDOWN:
        return KEYS.get(event.key)
    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
        return next(
            (
                name
                for i, name in enumerate(BUTTONS)
                if button(i).collidepoint(event.pos)
            ),
            None,
        )
    return None


class Viewer:
    def __init__(self, flight, selected, speed):
        self.flight = flight
        self.history = History(flight.run.path)
        self.cases = flight.cases()
        self.selected = selected
        self.speed = speed
        self.paused = False
        self.active = False
        self.running = True
        self.next_at = 0
        self.completed = 0

    def handle(self, action):
        if isinstance(action, int):
            row = self.history.get(action)
            if row is not None:
                self.flight.replay_saved(row)
                self.active = True
                self.next_at = 0
                self.paused = False
        elif action == "Quit":
            self.running = False
        elif action == "Pause":
            self.paused = not self.paused
        elif action in ("1x", "2x", "4x"):
            self.speed = int(action[0])
        elif action in ("Next", "Best", "Latest", "Live"):
            self.flight.replay = None
            if action in ("Best", "Latest"):
                self.selected = action.lower()
            self.active = False
            self.paused = False
            self.next_at = 0

    def advance(self, now):
        if self.paused or now < self.next_at:
            return
        if self.flight.replay is not None and (self.flight.result is not None or self.flight.mismatch):
            return
        if not self.active or self.flight.result is not None:
            if not self.flight.load(self.selected):
                self.active = False
                self.next_at = now + 500
                return
            self.flight.reset(next(self.cases))
            self.active = True
            return
        self._play_steps(now)

    def _play_steps(self, now):
        for _ in range(self.speed):
            try:
                self.flight.step()
            except ValueError:
                if self.flight.replay is None:
                    raise
                self.flight.mismatch = True
                self.paused = True
                return
            if self.flight.result is not None:
                if self.flight.replay is not None:
                    return
                self.history.save(
                    self.selected,
                    self.flight.episode,
                    self.flight.context,
                    self.flight.reward,
                    self.flight.result,
                    self.flight.actions,
                )
                self.completed += 1
                print(
                    f"Preview {self.completed}: {self.flight.context.target_side.value} "
                    f"x={self.flight.obs[0]:+.4f} | {self.flight.result.reason}",
                    flush=True,
                )
                self.next_at = now + 1600
                break

    def render(self, canvas):
        now = int(time.monotonic() * 1000)
        self.advance(now)
        if self.active:
            if self.flight.mismatch:
                text(
                    canvas,
                    "Replay mismatch. Select another flight or return to Live.",
                    44,
                    70,
                    30,
                )
            elif not self.paused and now >= self.next_at:
                draw(canvas, self.flight, self.selected)
        else:
            canvas.fill("#0b1321")
            text(canvas, f"Waiting for {self.selected}.pt ...", 50, 280, 36)
            text(canvas, self.flight.run.run_id, 50, 340)
        controls(canvas, self.paused, self.speed, self.selected)

    def run(self, limit):
        canvas = pygame.display.set_mode(SIZE)
        pygame.display.set_caption("Lunar Lander  /  Checkpoint viewer")
        clock = pygame.time.Clock()
        while self.running and (not limit or self.completed < limit):
            for event in pygame.event.get():
                self.handle(command(event))
            self.render(canvas)
            pygame.display.flip()
            clock.tick(self.flight.fps)


def main():
    parser = argparse.ArgumentParser(
        description="Watch greedy preview flights. Reload weights between flights."
    )
    parser.add_argument(
        "--run-dir", type=Path, help="Default: most recently started experiment"
    )
    parser.add_argument("--checkpoint", choices=("best", "latest"), default="latest")
    parser.add_argument("--speed", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument(
        "--episodes", type=int, help="Exit after this many completed previews"
    )
    parser.add_argument(
        "--web", action="store_true", help="Serve the viewer in a local browser"
    )
    parser.add_argument("--port", type=int, default=8765, help="Local browser port")
    args = parser.parse_args()
    path = args.run_dir
    if path is None:
        candidates = (p.parent for p in Path("experiments").glob("*/manifest.json"))
        path = max(
            candidates,
            key=lambda p: (p / "config_checksum.sha256").stat().st_mtime_ns,
            default=None,
        )
    if path is None:
        parser.error("Start training first or pass --run-dir")
    if args.episodes is not None and args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.web:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    flight = Flight(path)
    try:
        pygame.font.init()
        viewer = Viewer(flight, args.checkpoint, args.speed)
        if not args.web:
            try:
                pygame.display.init()
            except pygame.error as error:
                print(f"Desktop display unavailable ({error}). Using browser viewer.")
            else:
                viewer.run(args.episodes)
                return
        from .browser import serve

        serve(viewer, args.port, args.episodes)
    finally:
        flight.close()
        pygame.quit()


if __name__ == "__main__":
    main()
