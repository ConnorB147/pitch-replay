"""The slow pass over the video: where the court is and who is on it in every live frame.

Everything that needs the pictures happens here and is saved in chunks, so a stopped run carries on where it
left off and the rest of the extraction can be rerun in seconds.
"""

from collections.abc import Callable
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from ..court_model import LENGTH, WIDTH
from .court_mapping import GameCalibration, CourtMapper
from .detect import RFDetrDetector
from .uniforms import NUMBER_COLUMNS, NumberReader, box_picture, read_numbers
from .video import VideoReader

CHUNK = 3000  # live frames per saved file, under two minutes of work
OUTSIDE_FT = (8.0, 2.0)  # keep people standing this far past the baselines and sidelines; referees use the first
PLAYER_HEIGHT = 6.2  # box height over pixels per foot of floor at the feet, for a player standing up
MIN_HEIGHT = 0.45  # share of that height; seated people and heads in front of the camera fall below it
# Share of a box's height between its bottom and the floor between the player's feet, measured against hand marks.
FEET_ABOVE_BOTTOM = 0.067


def _save_parquet(table, path):
    """Write to a temporary file first, so a stopped run never leaves half a chunk behind."""
    # Windows can't write to or rename a temporary file that is still open, so close it first.
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=path.suffix)
    os.close(handle)
    try:
        table.to_parquet(temporary, index=False)
        Path(temporary).replace(path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def feet_on_court(boxes: pd.DataFrame, mappings: dict[int, np.ndarray]) -> pd.DataFrame:
    """Add to each box: x and y on the court where its player stands, and its height over a player's there."""
    boxes = boxes.copy()
    if boxes.empty:
        return boxes.assign(x=0.0, y=0.0, height_ratio=0.0)
    frames, which = np.unique(boxes.frame, return_inverse=True)
    inverse = np.linalg.inv(np.array([mappings[f] for f in frames]))[which]

    def on_court(column, row):
        q = np.einsum("nij,nj->ni", inverse, np.column_stack((column, row, np.ones(len(column)))))
        return q[:, :2] / q[:, 2:]

    middle = ((boxes.x1 + boxes.x2) / 2).to_numpy()
    bottom = (boxes.y2 - FEET_ABOVE_BOTTOM * (boxes.y2 - boxes.y1)).to_numpy()
    boxes[["x", "y"]] = on_court(middle, bottom)
    foot_per_pixel = np.linalg.norm(on_court(middle + 1, bottom) - boxes[["x", "y"]].to_numpy(), axis=1)
    boxes["height_ratio"] = (boxes.y2 - boxes.y1).to_numpy() * foot_per_pixel / PLAYER_HEIGHT
    return boxes


def _observe_chunk(reader, frames, mapper, detector):
    mappings, tables, batch = {}, [], []

    def flush():
        images = dict(batch)
        boxes = feet_on_court(detector.detect(batch), mappings)
        person = (
            (boxes.x.abs() < LENGTH / 2 + OUTSIDE_FT[0]) & (boxes.y.abs() < WIDTH / 2 + OUTSIDE_FT[1])
            & (boxes.height_ratio > MIN_HEIGHT)
        )
        boxes = boxes[boxes.cls.eq("ball") | person].copy()
        boxes["picture"] = [box_picture(images[r.frame], r.x1, r.y1, r.x2, r.y2) for r in boxes.itertuples()]
        tables.append(boxes)
        batch.clear()

    for frame, image in reader.frames(frames):
        P = mapper.locate(image)
        if P is None:
            continue
        mappings[frame] = P
        batch.append((frame, image))
        if len(batch) == detector.batch:
            flush()
    if batch:
        flush()
    mapping = pd.DataFrame(
        [(f, *P.ravel()) for f, P in mappings.items()], columns=["frame", *(f"p{i}" for i in range(9))]
    )
    columns = ["frame", "x1", "y1", "x2", "y2", "confidence", "cls", "x", "y", "height_ratio", "picture"]
    return mapping, pd.concat(tables)[columns] if tables else pd.DataFrame(columns=columns)


def observe(
    video: Path, calibration: GameCalibration, frames: np.ndarray, detector: RFDetrDetector, cache: Path,
    progress: Callable[[int, int], None] = lambda done, total: None,
) -> tuple[dict[int, np.ndarray], pd.DataFrame]:
    """Court mapping of every frame that shows the court, and the people and balls detected in them.

    People whose jersey number could be read have it in the number column. Without EasyOCR installed, nobody does.
    """
    court = [calibration.lens_k, calibration.graphics, calibration.clicked, calibration.derived]
    settings = json.dumps([court, detector.size, detector.resolution, CHUNK])
    folder = Path(cache) / f"observed_{sha256(settings.encode()).hexdigest()[:12]}"
    folder.mkdir(parents=True, exist_ok=True)
    mapper = number_reader = None
    can_read_numbers = importlib.util.find_spec("easyocr") is not None
    mappings, tables = [], []
    wanted = set(frames.tolist())
    # Chunks cover fixed stretches of video, so asking for a longer clip reuses the ones already done.
    chunks = sorted({f // CHUNK for f in wanted})
    with VideoReader(video, lens_k=calibration.lens_k) as reader:
        for i, chunk in enumerate(chunks):
            inside = [f for f in range(chunk * CHUNK, (chunk + 1) * CHUNK) if f in wanted]
            key = sha256(np.array(inside).tobytes()).hexdigest()[:8]
            court_path, boxes_path, numbers_path = (
                folder / f"{chunk:03d}_{key}_{name}.parquet" for name in ("court", "boxes", "numbers")
            )
            if not (court_path.exists() and boxes_path.exists()):
                mapper = mapper or CourtMapper(video, calibration)
                for path, table in zip((court_path, boxes_path), _observe_chunk(reader, inside, mapper, detector)):
                    _save_parquet(table, path)
            boxes = pd.read_parquet(boxes_path)
            if not numbers_path.exists() and can_read_numbers:
                number_reader = number_reader or NumberReader()
                _save_parquet(read_numbers(reader, boxes, calibration.uniforms, number_reader), numbers_path)
            numbers = pd.read_parquet(numbers_path) if numbers_path.exists() else pd.DataFrame(columns=NUMBER_COLUMNS)
            mappings.append(pd.read_parquet(court_path))
            tables.append(boxes.merge(numbers, on=["frame", "x1", "y1"], how="left"))
            progress(i + 1, len(chunks))
    mappings = {int(r[0]): np.array(r[1:]).reshape(3, 3) for r in pd.concat(mappings).itertuples(index=False)}
    # Saved chunks may have placed the feet in an older way, so place them again. It takes seconds.
    return mappings, feet_on_court(pd.concat(tables, ignore_index=True), mappings)
