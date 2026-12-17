"""The broadcast picture with a ring under every tracked person, beside the replay."""

from collections.abc import Iterable, Iterator
from dataclasses import replace

import cv2
import numpy as np
import pandas as pd

from ..renderer import BALL_COLOUR, Renderer, RenderOptions
from ..tracking import Clip
from .court_mapping import to_image
from .video import VideoReader


DARK = (10, 17, 22)


def _rgb(colour):
    return tuple(int(colour[i : i + 2], 16) for i in (1, 3, 5))


def annotate_frame(
    image_bgr: np.ndarray, people: pd.DataFrame, court_to_image: np.ndarray | None, colours: dict[str, str]
) -> np.ndarray:
    """An RGB copy of a straightened video frame with a ring on the floor under everyone from Renderer.people."""
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if court_to_image is None or people.empty:
        return image
    points = people[["x", "y"]].to_numpy(float)
    feet, depth = to_image(court_to_image, points)
    foot = np.linalg.norm(to_image(court_to_image, points + [1, 0])[0] - feet, axis=1)  # pixels in one foot
    height, width = image.shape[:2]
    for row, (x, y), size, d in zip(people.itertuples(), feet, foot, depth):
        if d <= 0 or not (0 <= x < width and 0 <= y < height):
            continue
        rings = [(1.3, 5, DARK), (1.3, 1 if row.hollow else 3, _rgb(colours[row.role]))]
        if row.has_ball:
            rings += [(1.9, 8, DARK), (1.9, 5, _rgb(BALL_COLOUR))]
        for feet_wide, thickness, ink in rings:
            axes = max(3, round(size * feet_wide)), max(2, round(size * feet_wide * 0.4))
            cv2.ellipse(image, (round(x), round(y)), axes, 0, 0, 360, ink, thickness, cv2.LINE_AA)
    return image


def side_by_side_frames(
    clip: Clip, renderer: Renderer, reader: VideoReader, frames: Iterable[int], opts: RenderOptions
) -> Iterator[np.ndarray]:
    """RGB pictures with the video on the left half and the replay on the right."""
    left = opts.width // 2
    replay = replace(opts, width=opts.width - left)
    scale = min(left / reader.info.width, opts.height / reader.info.height)
    width, height = round(reader.info.width * scale), round(reader.info.height * scale)
    x, y = (left - width) // 2, (opts.height - height) // 2
    frames = list(frames)
    for frame, (_, image) in zip(frames, reader.frames(clip.timeline.video_frame.iloc[frames].tolist())):
        mapping = clip.timeline.court_to_image.iloc[frame]
        mapping = None if mapping is None else np.asarray(mapping, float).reshape(3, 3)
        annotated = annotate_frame(image, renderer.people(frame), mapping, renderer.colours)
        canvas = np.zeros((opts.height, opts.width, 3), np.uint8)
        canvas[y : y + height, x : x + width] = cv2.resize(annotated, (width, height), interpolation=cv2.INTER_AREA)
        canvas[:, left:] = renderer.frame_image(frame, replay)
        yield canvas
