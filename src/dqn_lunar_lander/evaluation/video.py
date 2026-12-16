from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_OUTPUT_SIZE = (1280, 720)


@dataclass(frozen=True, slots=True)
class VideoValidation:
    path: Path
    valid: bool
    frames: int
    width: int
    height: int
    fps: float | None
    codec: str | None


class VideoRecorder:
    def __init__(self, path: str | Path, *, fps: int):
        if fps <= 0:
            raise ValueError("fps must be positive")
        self.fps = fps
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._temporary_path = self.path.with_name(
            f".{self.path.stem}.{uuid.uuid4().hex}.partial{self.path.suffix}"
        )
        self._writer = imageio.get_writer(
            self._temporary_path,
            format="FFMPEG",
            mode="I",
            fps=fps,
            codec="libx264",
            quality=8,
            macro_block_size=1,
            pixelformat="yuv420p",
        )
        self._closed = False
        self._last_frame: np.ndarray | None = None

    def add_frame(
        self,
        frame: np.ndarray,
        *,
        episode_id: str,
        target_side: str,
        cumulative_reward: float,
        outcome: str,
    ) -> None:
        image = Image.fromarray(np.asarray(frame, dtype=np.uint8)).convert("RGB")
        source_width, source_height = image.size
        scale = min(
            _OUTPUT_SIZE[0] / source_width,
            _OUTPUT_SIZE[1] / source_height,
        )
        resized_size = (
            round(source_width * scale),
            round(source_height * scale),
        )
        image = image.resize(resized_size, Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", _OUTPUT_SIZE, "black")
        canvas.paste(
            image,
            (
                (_OUTPUT_SIZE[0] - resized_size[0]) // 2,
                (_OUTPUT_SIZE[1] - resized_size[1]) // 2,
            ),
        )
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((16, 16, 490, 112), fill=(0, 0, 0))
        font = ImageFont.load_default()
        draw.text((28, 27), f"Episode: {episode_id}", fill="white", font=font)
        draw.text((28, 48), f"Target: {target_side}", fill="white", font=font)
        draw.text(
            (28, 69),
            f"Cumulative reward: {cumulative_reward:.2f}",
            fill="white",
            font=font,
        )
        draw.text((28, 90), f"Outcome: {outcome}", fill="white", font=font)
        self.write_frame(np.asarray(canvas))

    def write_frame(self, frame: np.ndarray) -> None:
        """Append a fully composed RGB frame at presentation size."""
        if frame.shape != (720, 1280, 3) or frame.dtype != np.uint8:
            raise ValueError("expected a 1280 x 720 uint8 RGB frame")
        self._last_frame = frame
        self._writer.append_data(self._last_frame)

    def repeat_last_frame(self, count: int) -> None:
        if count < 0:
            raise ValueError("frame repeat count must be non-negative")
        if self._last_frame is None:
            raise RuntimeError("no frame has been recorded")
        for _ in range(count):
            self._writer.append_data(self._last_frame)

    def close(self) -> None:
        if self._closed:
            return
        try:
            self._writer.close()
            os.replace(self._temporary_path, self.path)
        except Exception:
            self._temporary_path.unlink(missing_ok=True)
            raise
        finally:
            self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if exc_type is None:
            self.close()
        else:
            self._writer.close()
            self._temporary_path.unlink(missing_ok=True)
            self._closed = True


def validate_video(
    path: str | Path,
    *,
    expected_fps: float | None = None,
) -> VideoValidation:
    path = Path(path)
    if not path.is_file():
        return VideoValidation(path, False, 0, 0, 0, None, None)
    try:
        reader = imageio.get_reader(path, format="FFMPEG")
        metadata = reader.get_meta_data()
        width, height = metadata["size"]
        fps = float(metadata["fps"])
        codec = metadata.get("codec")
        frames = sum(1 for _ in reader)
        reader.close()
    except (OSError, RuntimeError, ValueError, KeyError):
        return VideoValidation(path, False, 0, 0, 0, None, None)
    valid_fps = expected_fps is None or abs(fps - expected_fps) < 0.01
    return VideoValidation(
        path,
        frames > 0
        and (width, height) == _OUTPUT_SIZE
        and valid_fps
        and codec == "h264",
        frames,
        width,
        height,
        fps,
        codec,
    )
