"""Queue independent previews without touching the trainer's physics or RNG."""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import islice

import torch

from ..config.logging import log


def _record_pair(path, episode, weights):
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame

    from ..evaluation.video import VideoRecorder
    from .display import SIZE, draw, text
    from .flight import Flight

    torch.set_num_threads(1)
    pygame.font.init()
    canvas = pygame.Surface(SIZE)
    flight = Flight(path)
    try:
        flight.policy.load_state_dict(
            {key: torch.from_numpy(value) for key, value in weights.items()}
        )
        flight.episode = episode
        folder = path / "videos" / "progress"
        for case in islice(flight.cases(), 2):
            flight.reset(case)
            output = folder / f"best-{episode:06d}-{case.target_side.value}.mp4"
            with VideoRecorder(output, fps=flight.fps) as video:
                while True:
                    draw(canvas, flight, "best")
                    text(
                        canvas,
                        "TRAINING PREVIEW    /    Greedy policy    /    Independent of official evaluation",
                        22,
                        671,
                        25,
                    )
                    video.write_frame(
                        pygame.surfarray.array3d(canvas).swapaxes(0, 1).copy()
                    )
                    if flight.result is not None:
                        video.repeat_last_frame(2 * flight.fps)
                        break
                    flight.step()
        return folder
    finally:
        flight.close()


def _finished(future):
    if error := future.exception():
        log.error("Could not record checkpoint previews: %s", error)
    else:
        log.info("[Preview] Saved left and right flights to %s", future.result())


class BestRecorder:
    def __init__(self, path):
        self.path = path
        self.worker = ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        )

    def submit(self, episode, policy):
        # Freeze only the small online network before the next optimizer update.
        weights = {
            k: v.detach().cpu().numpy().copy() for k, v in policy.state_dict().items()
        }
        try:
            task = self.worker.submit(_record_pair, self.path, episode, weights)
        except RuntimeError:
            log.exception("Preview worker unavailable")
            return
        task.add_done_callback(_finished)
        log.info("[Preview] Queued best checkpoint EP %d", episode)

    def close(self):
        self.worker.shutdown(wait=True)
