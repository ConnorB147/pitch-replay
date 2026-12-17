"""Seekable, window-relative BGR video reader."""

from dataclasses import dataclass
from pathlib import Path
from collections.abc import Iterable, Iterator
import cv2
import numpy as np
from ..tracking import frame_range


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    fps: float
    n_frames: int
    width: int
    height: int


def _straightening_maps(width, height, lens_k):
    """For each output pixel, the source pixel to read, so painted straight lines come out straight."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    dx, dy = x - width / 2, y - height / 2
    stretch = 1 + lens_k * (dx**2 + dy**2) / (width / 2) ** 2
    return (width / 2 + dx * stretch).astype(np.float32), (height / 2 + dy * stretch).astype(np.float32)


def straighten_points(points, width: int, height: int, lens_k: float) -> np.ndarray:
    """Source pixels -> pixels in the straightened frames a VideoReader with this lens_k returns."""
    offset = np.asarray(points, float).reshape(-1, 2) - [width / 2, height / 2]
    straight = offset
    for _ in range(10):  # inverts the stretch above; converges in a few steps for |k| < 0.1
        radius2 = (straight**2).sum(axis=1, keepdims=True) / (width / 2) ** 2
        straight = offset / (1 + lens_k * radius2)
    return straight + [width / 2, height / 2]


class VideoReader:
    def __init__(self, path: Path, start_s: float = 0.0, end_s: float | None = None, lens_k: float = 0.0):
        self.path = Path(path)
        self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            self._cap.release()
            raise ValueError(f"Unreadable video: {path}")
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            self.close()
            raise ValueError(f"Unreadable video frame rate: {path}")
        n = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        try:
            self.first, stop = frame_range(n, fps, start_s, end_s)
        except Exception:
            self.close()
            raise
        self.info = VideoInfo(
            self.path,
            fps,
            stop - self.first,
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        self._next = -1
        self._maps = _straightening_maps(self.info.width, self.info.height, lens_k) if lens_k else None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._cap.release()

    def read(self, frame: int) -> np.ndarray:
        if not 0 <= frame < self.info.n_frames:
            raise IndexError(f"frame outside video window: {frame}")
        source = self.first + frame
        if self._next != source:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, source)
        ok, image = self._cap.read()
        if not ok:
            raise ValueError(f"Cannot decode video frame {source}: {self.path}")
        self._next = source + 1
        return image if self._maps is None else cv2.remap(image, *self._maps, cv2.INTER_LINEAR)

    def frames(self, wanted: Iterable[int]) -> Iterator[tuple[int, np.ndarray]]:
        """The wanted frames in order, stepping through short gaps because seeking is slow."""
        for frame in wanted:
            while self._next >= 0 and 0 < self.first + frame - self._next < 300 and self._cap.grab():
                self._next += 1
            yield frame, self.read(frame)

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        for frame in range(self.info.n_frames):
            yield frame, self.read(frame)
