"""Measurements from tracked positions, in feet and miles per hour.

Only positions backed by a sighting count. Those filled in between two sightings are left out.
"""

import numpy as np
import pandas as pd

from .court_model import LENGTH, WIDTH
from .tracking import Clip

MPH = 3600 / 5280  # feet per second to miles per hour
MAX_MPH = 22.0  # the fastest NBA players reach about 20; anything above this is a tracking mistake
TEAMS = ("home", "away")


def speeds(clip: Clip, window_s: float = 0.6) -> pd.DataFrame:
    """frame, track_id and mph of every player, measured over a window centred on the frame."""
    half = max(1, round(window_s * clip.meta.fps / 2))
    players = clip.frames[clip.frames.role.isin(TEAMS)].sort_values(["track_id", "frame"])
    by_track = players.groupby("track_id")
    before, after = by_track.shift(half), by_track.shift(-half)
    mph = np.hypot(after.x - before.x, after.y - before.y) / (2 * half) * clip.meta.fps * MPH
    seen = players.observed.astype(int).groupby(players.track_id).cumsum()
    all_seen = seen.groupby(players.track_id).shift(-half) - seen.groupby(players.track_id).shift(half) == 2 * half
    unbroken = after.frame - before.frame == 2 * half
    result = players[["frame", "track_id"]].copy()
    result["mph"] = mph.where(all_seen & unbroken & (mph <= MAX_MPH))
    return result.sort_values(["frame", "track_id"], ignore_index=True)


def distances(clip: Clip) -> pd.Series:
    """Feet each player covered while in view, by track_id."""
    measured = speeds(clip)
    return (measured.mph / MPH / clip.meta.fps).groupby(measured.track_id).sum().rename("feet")


def offence_heatmap(clips: list[Clip], role: str) -> np.ndarray:
    """Seconds a team's players spent in each square foot on offence, turned so it always attacks to the right.

    Rows run from the far sideline to the near one, columns from left to right.
    """
    total = np.zeros((int(WIDTH), int(LENGTH)))
    edges = np.arange(WIDTH + 1) - WIDTH / 2, np.arange(LENGTH + 1) - LENGTH / 2
    for clip in clips:
        if clip.meta.offence == role:
            players = clip.frames[clip.frames.role.eq(role) & clip.frames.observed]
            turn = 1 if clip.meta.attacks == "right" else -1
            total += np.histogram2d(turn * players.y, turn * players.x, bins=edges)[0] / clip.meta.fps
    return total


def hull(points: np.ndarray) -> np.ndarray:
    """Corners of the smallest fence around the points, in order; none for fewer than three."""
    points = sorted(set(map(tuple, np.asarray(points, float))))
    if len(points) < 3:
        return np.empty((0, 2))

    def half(sequence):
        result = []
        for p in sequence:
            while len(result) >= 2:
                a, b = result[-2:]
                if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) > 0:
                    break
                result.pop()
            result.append(p)
        return result

    return np.array(half(points)[:-1] + half(reversed(points))[:-1])


def _area(corners):
    x, y = corners[:, 0], corners[:, 1]
    return abs(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))) / 2


def spacing(clip: Clip, frame: int) -> tuple[np.ndarray, float] | None:
    """The fence around the offence's five players and its square feet, or None unless all five are tracked."""
    now = clip.at(frame)
    points = now.loc[now.role.eq(clip.meta.offence), ["x", "y"]].to_numpy()
    corners = hull(points) if len(points) == 5 else np.empty((0, 2))
    return (corners, _area(corners)) if len(corners) else None


def inside(polygon: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Which points lie in a convex polygon or on its edge, whichever way round its corners go."""
    ahead = np.roll(polygon, -1, axis=0) - polygon
    offset = points[:, None] - polygon[None]
    cross = ahead[None, :, 0] * offset[:, :, 1] - ahead[None, :, 1] * offset[:, :, 0]
    return (cross >= -1e-6).all(axis=1) | (cross <= 1e-6).all(axis=1)


def floor_control(clip: Clip, frame: int) -> tuple[np.ndarray, dict[str, float]] | None:
    """Which team's player is nearest to each square foot in view: 0 home, 1 away, -1 out of view.

    Also each team's share of the floor in view. None when either team has fewer than three players tracked.
    """
    polygon, now = clip.visible_polygon(frame), clip.at(frame)
    players = [now.loc[now.role.eq(role), ["x", "y"]].to_numpy() for role in TEAMS]
    if polygon is None or any(len(p) < 3 for p in players):
        return None
    x, y = np.meshgrid(np.arange(LENGTH) + 0.5 - LENGTH / 2, np.arange(WIDTH) + 0.5 - WIDTH / 2)
    floor = np.column_stack((x.ravel(), y.ravel()))
    nearest = [np.linalg.norm(floor[:, None] - p[None], axis=2).min(axis=1) for p in players]
    grid = np.where(nearest[0] <= nearest[1], 0, 1).astype(np.int8)
    grid[~inside(polygon, floor)] = -1
    seen = (grid >= 0).sum()
    if not seen:
        return None
    return grid.reshape(x.shape), {role: float((grid == i).sum() / seen) for i, role in enumerate(TEAMS)}


def summary(clip: Clip) -> dict:
    """What the clip shows in numbers: each player's distance and speed, and the offence's usual spacing."""
    measured = speeds(clip)
    feet = distances(clip)
    roles = clip.frames.drop_duplicates("track_id").set_index("track_id").role
    tracks = {}
    for track_id, rows in measured.groupby("track_id"):
        mph = rows.mph.dropna()
        tracks[str(track_id)] = {
            "role": str(roles[track_id]),
            "feet": round(float(feet[track_id]), 1),
            "top_mph": round(float(mph.max()), 1) if len(mph) else None,
            "seconds": round(len(rows) / clip.meta.fps, 1),
        }
    areas = [s[1] for s in (spacing(clip, f) for f in range(0, clip.n_frames, round(clip.meta.fps / 5))) if s]
    return {
        "possession": clip.meta.number,
        "period": clip.meta.period,
        "offence": getattr(clip.meta, clip.meta.offence).name,
        "seconds": round(clip.n_frames / clip.meta.fps, 1),
        "seconds_in_view": round(sum(clip.visible_polygon(f) is not None for f in range(clip.n_frames)) / clip.meta.fps, 1),
        "median_spacing_sq_ft": round(float(np.median(areas))) if areas else None,
        "players": tracks,
    }
