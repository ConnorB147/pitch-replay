"""Tell uniforms apart by colour, and read the numbers on them."""

from itertools import pairwise
import math

import cv2
import numpy as np
import pandas as pd

from ..espn import Player
from ..tracking import PlayerName
from .video import VideoReader

PICTURE = (6, 12)  # columns, rows of the small picture saved with each box
EVERY_FRAMES = 5  # reading a number takes 25 ms, and players keep their backs turned for longer than this
CLEAR_BOX = {"confidence": 0.5, "height_ratio": 0.8}  # smaller values are too blurred or too hidden to read
NUMBER_MIDDLE = (0.25, 0.75)  # share of the box's width; a number further out is mostly a neighbour's
MIN_READS = 3  # sightings of the same number in a row before a name is trusted
NAME_SECONDS = 2.0  # a name reaches this far past its first and last sighting
NUMBER_COLUMNS = ["frame", "x1", "y1", "number", "number_confidence"]  # the first three say which box
MAX_TEAM_GAP = 45.0  # CIELAB distance from a team's uniform, a little stricter than for tracking


def box_picture(image: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> bytes:
    """The middle of the box shrunk to a few pixels: enough to see the colours of the jersey and shorts."""
    width = x2 - x1
    crop = image[max(0, int(y1)) : max(1, int(y2)), max(0, int(x1 + 0.2 * width)) : max(1, int(x2 - 0.2 * width))]
    if not crop.size:
        return bytes(3 * PICTURE[0] * PICTURE[1])
    return cv2.resize(crop, PICTURE, interpolation=cv2.INTER_AREA).tobytes()


def _lab(bgr):
    return cv2.cvtColor(bgr.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)


def _lab_of(colour):
    """CIELAB values of "#RRGGBB"."""
    return _lab(np.uint8([[[int(colour[i : i + 2], 16) for i in (5, 3, 1)]]]))[0, 0]


def uniform_distances(
    boxes: pd.DataFrame, uniforms: dict[str, tuple[str, str]], visible: np.ndarray | None = None
) -> np.ndarray:
    """CIELAB distance of each box (row) from each uniform (column): role -> (jersey, shorts) as "#RRGGBB".

    visible is the share of the body each box shows, from the head down. All of it if left out.
    """
    columns, rows = PICTURE
    pictures = np.frombuffer(b"".join(boxes.picture), np.uint8).reshape(-1, columns, 3)
    lab = _lab(pictures).reshape(-1, rows, columns, 3)[:, :, 1:-1]
    wanted = np.array([[_lab_of(colour) for colour in colours] for colours in uniforms.values()])
    share = np.ones(len(lab)) if visible is None else np.clip(np.round(visible, 1), 0.4, 1)
    distances = np.empty((len(lab), len(uniforms)))
    for s in np.unique(share):  # the less of the body shows, the further down the picture its jersey reaches
        chosen = share == s
        waist, knees = round(6 / s), round(8 / s)
        jersey = np.median(lab[chosen, round(2 / s) : waist].reshape(chosen.sum(), -1, 3), axis=1)
        gap = np.linalg.norm(jersey[:, None] - wanted[:, 0], axis=2)
        shorts_gap = gap  # says nothing new when the shorts are covered
        if waist < rows - 1:
            shorts = np.median(lab[chosen, waist:knees].reshape(chosen.sum(), -1, 3), axis=1)
            shorts_gap = np.linalg.norm(shorts[:, None] - wanted[:, 1], axis=2)
        distances[chosen] = np.hypot(gap, shorts_gap)
    return distances


def uniform_gaps(uniforms: dict[str, tuple[str, str]]) -> np.ndarray:
    """CIELAB distance between every two uniforms, the way uniform_distances measures a box against one."""
    wanted = np.array([[_lab_of(colour) for colour in colours] for colours in uniforms.values()])
    jersey, shorts = np.linalg.norm(wanted[:, None] - wanted[None], axis=3).transpose(2, 0, 1)
    return np.hypot(jersey, shorts)


class NumberReader:
    """Reads jersey numbers with EasyOCR, a general text reader."""

    def __init__(self):
        import easyocr
        import torch

        self._reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)

    def read(self, crop: np.ndarray) -> list[tuple[str, float, tuple[int, int, int, int]]]:
        """Every number in a picture of a player's upper body: text, how sure the reader is, and its box in pixels."""
        large = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        found = []
        for corners, text, sure in self._reader.readtext(large, allowlist="0123456789"):
            (left, top), (right, bottom) = np.min(corners, axis=0) / 4, np.max(corners, axis=0) / 4
            if text:
                found.append((text, float(sure), (max(0, int(left)), max(0, int(top)), math.ceil(right), math.ceil(bottom))))
        return found


def is_own_number(crop: np.ndarray, box: tuple[int, int, int, int], role: str, jerseys: dict[str, str]) -> bool:
    """Whether a number is on the player the picture is of, not on someone beside or in front of them."""
    left, top, right, bottom = box
    if not NUMBER_MIDDLE[0] <= (left + right) / 2 / crop.shape[1] <= NUMBER_MIDDLE[1]:
        return False
    around = np.median(_lab(crop[top:bottom, left:right]).reshape(-1, 3), axis=0)
    gaps = {side: np.linalg.norm(around - _lab_of(colour)) for side, colour in jerseys.items()}
    return min(gaps, key=gaps.get) == role


def read_numbers(
    reader: VideoReader, boxes: pd.DataFrame, uniforms: dict[str, tuple[str, str]], numbers: NumberReader
) -> pd.DataFrame:
    """Numbers found on clearly visible players of both teams, one row each."""
    clear = boxes[
        boxes.cls.eq("person") & boxes.frame.mod(EVERY_FRAMES).eq(0)
        & boxes.confidence.ge(CLEAR_BOX["confidence"]) & boxes.height_ratio.ge(CLEAR_BOX["height_ratio"])
    ]
    rows = []
    if len(clear):
        distances = uniform_distances(clear, uniforms)
        roles = np.array(list(uniforms))[distances.argmin(axis=1)]
        clear = clear.assign(role=roles)[(distances.min(axis=1) < MAX_TEAM_GAP) & (roles != "referee")]
        jerseys = {role: uniforms[role][0] for role in ("home", "away")}
        by_frame = dict(tuple(clear.groupby("frame")))
        for frame, image in reader.frames(sorted(by_frame)):
            for box in by_frame[frame].itertuples():
                height = box.y2 - box.y1
                top, bottom = max(0, int(box.y1 + 0.12 * height)), int(box.y1 + 0.55 * height)
                crop = image[top:bottom, max(0, int(box.x1)) : int(box.x2)]
                own = [(text, sure) for text, sure, at in numbers.read(crop) if is_own_number(crop, at, box.role, jerseys)]
                if own:
                    rows.append((frame, box.x1, box.y1, *max(own, key=lambda found: found[1])))
    return pd.DataFrame(rows, columns=NUMBER_COLUMNS)


def _runs(rows, numbers, longest_gap):
    """(number, frames) for each run of the same number on a track. Numbers nobody on the floor wears are misreads."""
    runs = []
    for frame, number in zip(rows.frame, rows.number):
        if number not in numbers:
            continue
        soon = bool(runs) and frame - runs[-1][1][-1] <= longest_gap
        if soon and number == runs[-1][0]:
            runs[-1][1].append(frame)
        elif not (soon and number in runs[-1][0]):  # half of a 23 is often out of sight, and then it reads 2
            runs.append((number, [frame]))
    return runs


def name_tracks(
    tracks: pd.DataFrame, boxes: pd.DataFrame, on_floor: list[Player], fps: float
) -> tuple[pd.DataFrame, dict[int, PlayerName]]:
    """Name the parts of tracks whose number was read often enough. Each of them becomes a track of its own.

    A track can slip onto a teammate when the two cross, so a name is not trusted far from where it was read.
    """
    reach = round(NAME_SECONDS * fps)
    reads = tracks[tracks.box >= 0].join(boxes[["number", "number_confidence"]], on="box").dropna(subset="number")
    reads = reads[reads.number_confidence >= 0.5]
    claims = []
    for (track_id, role), rows in reads.groupby(["track_id", "role"]):
        wearing = {p.jersey: p for p in on_floor if p.side == role}
        runs = _runs(rows, wearing, 2 * reach)
        # Between two different numbers, each gets half.
        turns = [(before[1][-1] + after[1][0]) // 2 for before, after in pairwise(runs)]
        for (number, frames), start, end in zip(runs, [-math.inf, *turns], [*turns, math.inf]):
            if len(frames) >= MIN_READS:
                first, last = max(frames[0] - reach, start + 1), min(frames[-1] + reach, end)
                claims.append((len(frames), track_id, first, last, wearing[number]))
    tracks, names, taken = tracks.copy(), {}, {}
    next_id = int(tracks.track_id.max()) + 1 if len(tracks) else 1
    for _, track_id, first, last, player in sorted(claims, key=lambda c: -c[0]):
        mine = tracks.track_id.eq(track_id) & tracks.frame.between(first, last)
        frames = set(tracks.frame[mine])
        # Nobody can be in two places at once; the one with more sightings keeps the name.
        if not frames & taken.get(player.id, set()):
            tracks.loc[mine, "track_id"] = next_id
            names[next_id] = PlayerName(player.jersey, player.name)
            taken[player.id] = taken.get(player.id, set()) | frames
            next_id += 1
    return tracks.sort_values(["frame", "track_id"], ignore_index=True), names
