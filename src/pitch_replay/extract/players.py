"""Turn person boxes into smooth tracks on the court, each belonging to a team or the referees.

Tracking happens in feet on the court, where the camera's panning has already been taken out. A track keeps the
uniform it started with, so it can never turn into a player from the other team.
"""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from ..court_model import LENGTH, WIDTH
from .observe import FEET_ABOVE_BOTTOM, PLAYER_HEIGHT
from .uniforms import uniform_distances, uniform_gaps

MOST_ON_FLOOR = {"home": 5, "away": 5, "referee": 3}
STANDING_RATIO = 0.95  # a covered player is taken to be this share of PLAYER_HEIGHT tall, as most boxes are
CROWD_ROW = 0.74  # below this share of the picture's height the front rows and score graphic cover feet
MAX_COLOUR_GAP = 50.0  # CIELAB distance from every uniform beyond which it is somebody else
# A new track's uniform must be this much closer than the next one, or this share of the gap between the two
# uniforms when they look more alike, as dark shirts and the referees' grey can under warm light.
CLEAR_COLOUR_GAP, CLEAR_SHARE = 20.0, 0.6
# When players overlap, a box shows some of each uniform. A track may take a box up to this much closer to
# another uniform, and each COLOUR_PER_FOOT of it counts like a foot of distance.
MIXED_COLOUR_GAP, COLOUR_PER_FOOT = 35.0, 20.0
# A box's certainty is the detector's confidence times the share of a full-height person it shows, which is low
# for seated people and for heads in front of the camera.
START_CERTAINTY = 0.35  # weaker boxes can continue a track but not start one
KEEP_CERTAINTY = 0.2  # average over a whole track, counting frames without a box as 0
LOST_SECONDS = 2.0
SHORTEST_SECONDS = 1.0  # a dot that comes and goes faster than this is distracting, and often a mistake
MAX_SPEED = 30.0  # feet per second; the fastest NBA players reach about 28
# Feet past the (baselines, sidelines) that each uniform is still followed. Coaches in dark suits stand just
# outside the sideline, and photographers sit behind the baseline.
OUTSIDE_FT = {"home": (2.5, 0.5), "away": (2.5, 0.5), "referee": (6.0, 1.5)}
BENCH_FT = 1.0  # a team's track that is usually this close to the far sideline, or past it, is the bench
TRACK_COLUMNS = ["frame", "track_id", "role", "x", "y", "observed", "confidence", "box"]


def _overlap(corners):
    """Share of the smaller box that lies inside the other one, for every pair."""
    low = np.maximum(corners[:, None, :2], corners[None, :, :2])
    high = np.minimum(corners[:, None, 2:], corners[None, :, 2:])
    area = (corners[:, 2:] - corners[:, :2]).prod(axis=1)
    return np.clip(high - low, 0, None).prod(axis=2) / np.minimum(area[:, None], area)


def _guess_hidden_feet(boxes, court_to_image, height):
    """x and y with covered feet moved to where they would be if the player stands up straight, and who that was."""
    corners = boxes[["x1", "y1", "x2", "y2"]].to_numpy()
    middle, bottom = (corners[:, 0] + corners[:, 2]) / 2, corners[:, 3]
    behind_someone = (
        (middle[:, None] > corners[None, :, 0]) & (middle[:, None] < corners[None, :, 2])
        & (bottom[:, None] > corners[None, :, 1]) & (bottom[:, None] < corners[None, :, 3])
    ).any(axis=1)
    xy = boxes[["x", "y"]].to_numpy(copy=True)
    hidden = (boxes.height_ratio.to_numpy() < STANDING_RATIO) & (behind_someone | (bottom > CROWD_ROW * height))
    # Someone cut short beyond the far sideline is sitting on the bench, not a player with covered feet.
    hidden &= xy[:, 1] > -WIDTH / 2
    if hidden.any():
        inverse = np.linalg.inv(court_to_image)

        def on_court(column, row):
            q = np.column_stack((column, row, np.ones(len(column)))) @ inverse.T
            return q[:, :2] / q[:, 2:]

        column, top, row = middle[hidden], corners[hidden, 1], bottom[hidden]
        for _ in range(6):  # the size of a foot changes with the row, so step towards the answer
            foot = np.linalg.norm(on_court(column + 1, row) - on_court(column, row), axis=1)
            row = top + (1 - FEET_ABOVE_BOTTOM) * STANDING_RATIO * PLAYER_HEIGHT / foot
        xy[hidden] = on_court(column, row)
    return xy, hidden


class _Track:
    def __init__(self, role, frame, xy, confidence, box):
        self.role, self.velocity = role, np.zeros(2)  # role is a column of the uniform distances
        self.frames, self.points, self.confidences, self.boxes = [frame], [xy], [confidence], [box]

    def predict(self, frame):
        # Players change direction often, so trust the last velocity for only a few frames.
        return self.points[-1] + self.velocity * min(frame - self.frames[-1], 5)

    def add(self, frame, xy, confidence, box, fps):
        step = (xy - self.points[-1]) / (frame - self.frames[-1])
        speed = np.linalg.norm(step) * fps
        self.velocity = 0.8 * self.velocity + 0.2 * step * min(1, MAX_SPEED / max(speed, 1e-9))
        self.frames.append(frame)
        self.points.append(xy)
        self.confidences.append(confidence)
        self.boxes.append(box)


def _follow(by_frame, first, last, fps, clear):
    """Link the boxes of frames first..last into tracks. clear[a, b] is how much closer to uniform a than to b a
    box must be to start a track."""
    active, finished = [], []
    for frame in range(first, last + 1):
        if frame not in by_frame:
            continue
        points, confidences, colour, boxes = by_frame[frame]
        finished += [t for t in active if frame - t.frames[-1] > LOST_SECONDS * fps]
        active = [t for t in active if frame - t.frames[-1] <= LOST_SECONDS * fps]
        closest = colour.min(axis=1, initial=np.inf)
        free = set(range(len(points)))
        if active and len(points):
            offset = points[None] - np.array([t.predict(frame) for t in active])[:, None]
            # Depth (y) is measured half as well as x: a foot of it covers half as many pixels.
            distance = np.hypot(offset[:, :, 0], offset[:, :, 1] / 2)
            reach = np.array([min(0.8 + MAX_SPEED / fps * (frame - t.frames[-1]), 10) for t in active])
            mismatch = (colour[:, [t.role for t in active]] - closest[:, None]).T
            allowed = (distance <= reach[:, None]) & (mismatch <= MIXED_COLOUR_GAP)
            cost = np.where(allowed, distance + mismatch / COLOUR_PER_FOOT, 1000)
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < 1000:
                    active[i].add(frame, points[j], confidences[j], boxes[j], fps)
                    free.discard(j)
        for j in sorted(free):
            best, runner_up = np.argsort(colour[j])[:2]
            clearly = closest[j] < min(MAX_COLOUR_GAP, colour[j, runner_up] - clear[best, runner_up])
            if confidences[j] >= START_CERTAINTY and clearly:
                active.append(_Track(int(colour[j].argmin()), frame, points[j], confidences[j], boxes[j]))
    return finished + active


def _smooth(track, fps, smooth_s=0.35):
    """The track as tables with one row per frame: outliers dropped, short gaps filled in as not observed.

    Usually one table. A gap nobody could run across splits the track, because it joined two players.
    """
    frames, points = np.array(track.frames), np.array(track.points)
    confidences, boxes = np.array(track.confidences), np.array(track.boxes)
    # A box that jumps for a frame or two (another player's legs, say) is far from the median around it.
    around = pd.DataFrame(points).rolling(round(0.8 * fps) | 1, center=True, min_periods=1).median().to_numpy()
    keep = np.linalg.norm(points - around, axis=1) < 3
    frames, points, confidences, boxes = frames[keep], points[keep], confidences[keep], boxes[keep]
    gap = np.diff(frames)
    too_fast = (gap > 3) & (np.linalg.norm(np.diff(points, axis=0), axis=1) > MAX_SPEED / fps * gap)
    tables = []
    for part in np.split(np.arange(len(frames)), np.flatnonzero(too_fast) + 1):
        shortest = SHORTEST_SECONDS * fps
        if len(part) < shortest / 2 or frames[part[-1]] - frames[part[0]] + 1 < shortest:
            continue
        every = np.arange(frames[part[0]], frames[part[-1]] + 1)
        xy = pd.DataFrame({i: np.interp(every, frames[part], points[part, i]) for i in (0, 1)})
        # Two passes of a moving average: a smoother curve than one pass of the same length.
        for _ in range(2):
            xy = xy.rolling(round(smooth_s * fps / 2) | 1, center=True, min_periods=1).mean()
        observed = np.isin(every, frames[part])
        table = pd.DataFrame({"frame": every, "x": xy[0], "y": xy[1], "observed": observed, "confidence": 0.0, "box": -1})
        table.loc[observed, ["confidence", "box"]] = np.column_stack((confidences[part], boxes[part]))
        tables.append(table.astype({"box": int}))
    return tables


def track_players(
    boxes: pd.DataFrame, mappings: dict[int, np.ndarray], segments: list[tuple[int, int]], fps: float,
    uniforms: dict[str, tuple[str, str]], picture_height: int,
) -> pd.DataFrame:
    """Tracks within each (first, last) stretch of unbroken footage, with no more people than can be on the floor.

    The box column is the index in boxes of the sighting, or -1 where the position was filled in.
    """
    people = boxes[boxes.cls.eq("person")].sort_values(["frame", "confidence"], ascending=[True, False])
    feet, hidden = np.empty((len(people), 2)), np.zeros(len(people), bool)
    frames = people.groupby("frame").indices
    for frame, rows in frames.items():
        feet[rows], hidden[rows] = _guess_hidden_feet(people.iloc[rows], mappings[frame], picture_height)
    colours = uniform_distances(people, uniforms, np.where(hidden, people.height_ratio, 1.0))
    roles = list(uniforms)
    outside = np.array([OUTSIDE_FT[role] for role in roles]) + [LENGTH / 2, WIDTH / 2]
    by_frame = {}
    for frame, rows in frames.items():
        group, colour, xy = people.iloc[rows], colours[rows], feet[rows]
        closest = colour.argmin(axis=1)
        corners = group[["x1", "y1", "x2", "y2"]].to_numpy()
        # The detector sometimes boxes one player twice; keep the more confident one.
        twice = np.triu((_overlap(corners) > 0.8) & (closest[:, None] == closest), 1).any(axis=0)
        keep = ~twice & (np.abs(xy) < outside[closest]).all(axis=1) & (colour.min(axis=1) < MAX_COLOUR_GAP)
        certainty = (group.confidence * group.height_ratio.clip(upper=1)).to_numpy()
        by_frame[frame] = xy[keep], certainty[keep], colour[keep], group.index.to_numpy()[keep]
    clear = np.minimum(CLEAR_COLOUR_GAP, CLEAR_SHARE * uniform_gaps(uniforms))
    tables, next_id = [], 1
    for first, last in segments:
        tracks = [(roles[t.role], part) for t in _follow(by_frame, first, last, fps, clear) for part in _smooth(t, fps)]
        tracks = [
            (role, table) for role, table in tracks
            if table.confidence.mean() >= KEEP_CERTAINTY
            and (role == "referee" or table.y.median() > BENCH_FT - WIDTH / 2)
        ]
        count = {role: np.zeros(last - first + 1, int) for role in roles}
        # The surest tracks get the places on the floor first.
        for role, table in sorted(tracks, key=lambda t: -t[1].confidence.mean()):
            table = table[count[role][table.frame - first] < MOST_ON_FLOOR[role]]
            piece = table.frame.diff().ne(1).cumsum()
            table = table[piece.groupby(piece).transform("size") >= SHORTEST_SECONDS * fps]
            count[role][table.frame - first] += 1
            tables.append(table.assign(track_id=next_id, role=role))
            next_id += 1
    result = pd.concat(tables) if tables else pd.DataFrame(columns=TRACK_COLUMNS)
    return result[TRACK_COLUMNS].sort_values(["frame", "track_id"], ignore_index=True)

