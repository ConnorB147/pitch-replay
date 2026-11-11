"""Measurements from observed tracks in usable frames only."""
import math

import numpy as np
import pandas as pd

from .tracking import Clip


def _usable_rows(clip: Clip) -> pd.DataFrame:
    usable = np.fromiter((clip.usable(f) for f in range(clip.meta.n_frames)), bool)
    df = clip.frames
    return df.loc[df.observed & usable[df.frame.to_numpy()]]


def track_kinematics(clip: Clip, max_speed: float = 12.0) -> pd.DataFrame:
    df = clip.frames.loc[clip.frames.role != "ball"].sort_values(["track_id", "frame"]).copy()
    groups = df.groupby("track_id", sort=False)
    dx, dy = groups.x.diff(), groups.y.diff()
    distance = np.hypot(dx, dy)
    usable = df.frame.map(clip.usable)
    eligible = df.observed & usable
    previous_eligible = eligible.groupby(df.track_id).shift(fill_value=False)
    valid = groups.frame.diff().eq(1) & eligible & previous_eligible
    speed = distance * clip.meta.fps
    valid &= speed.le(max_speed)
    result = df[["frame", "track_id"]].copy()
    result["speed_mps"] = speed.where(valid)
    result["cum_distance_m"] = distance.where(valid, 0).groupby(df.track_id).cumsum()
    return result.sort_values(["frame", "track_id"]).reset_index(drop=True)


def possession(clip: Clip, radius_m: float = 2.5) -> pd.DataFrame:
    result = pd.DataFrame({"frame": np.arange(clip.meta.n_frames, dtype="int32")})
    df = _usable_rows(clip)
    balls = df.loc[df.role == "ball", ["frame", "x", "y"]].drop_duplicates("frame")
    players = df.loc[df.role.isin(["home", "away"])]
    near = players.merge(balls, on="frame", suffixes=("", "_ball"))
    near["distance"] = np.hypot(near.x - near.x_ball, near.y - near.y_ball)
    owners = (near.loc[near.distance <= radius_m].sort_values(["distance", "track_id"])
              .drop_duplicates("frame").set_index("frame"))
    result["owner_track_id"] = result.frame.map(owners.track_id).astype("Int32")
    result["owner_role"] = result.frame.map(owners.role).astype("string")
    return result


def _share(owners: pd.DataFrame) -> dict[str, float]:
    counts = owners.owner_role.value_counts()
    total = int(counts.sum())
    return {role: float(counts.get(role, 0) / total) if total else 0.0 for role in ("home", "away")}


def possession_share(clip: Clip) -> dict[str, float]:
    return _share(possession(clip))


def _pass_events(owners: pd.DataFrame) -> np.ndarray:
    events = np.zeros((len(owners), 2), dtype=np.int64)
    known = owners.dropna()
    previous_id, previous_role = known.owner_track_id.shift(), known.owner_role.shift()
    changed = (known.owner_track_id.ne(previous_id).fillna(False).to_numpy(dtype=bool)
               & known.owner_role.eq(previous_role).fillna(False).to_numpy(dtype=bool))
    for column, role in enumerate(("home", "away")):
        events[known.index, column] = changed & known.owner_role.eq(role).to_numpy(dtype=bool)
    return events


def _passes(owners: pd.DataFrame) -> dict[str, int]:
    totals = _pass_events(owners).sum(axis=0)
    return {role: int(totals[i]) for i, role in enumerate(("home", "away"))}


def cumulative_team_stats(clip: Clip) -> tuple[np.ndarray, np.ndarray]:
    """Inclusive running possession shares and pass counts; columns home, away."""
    owners = possession(clip)
    counts = np.column_stack([owners.owner_role.eq(role).fillna(False).to_numpy(dtype=bool)
                              for role in ("home", "away")]).cumsum(axis=0)
    total = counts.sum(axis=1, keepdims=True)
    shares = np.divide(counts, total, out=np.zeros(counts.shape, dtype=float), where=total != 0)
    return shares, _pass_events(owners).cumsum(axis=0)


def pass_count(clip: Clip) -> dict[str, int]:
    return _passes(possession(clip))


def heatmap(clip: Clip, role: str, cell_m: float = 1.0) -> np.ndarray:
    if not math.isfinite(cell_m) or cell_m <= 0:
        raise ValueError("cell_m must be positive")
    df = _usable_rows(clip)
    df = df.loc[df.role == role]
    length, width = clip.meta.pitch_length, clip.meta.pitch_width
    xedges = np.minimum(np.arange(math.ceil(length / cell_m) + 1) * cell_m, length) - length / 2
    yedges = np.minimum(np.arange(math.ceil(width / cell_m) + 1) * cell_m, width) - width / 2
    return np.histogram2d(df.y, df.x, bins=(yedges, xedges))[0].astype("int64")


def team_hull(clip: Clip, frame: int, role: str) -> np.ndarray:
    empty = np.empty((0, 2), dtype=float)
    if not clip.usable(frame):
        return empty
    df = clip.at(frame)
    points = sorted(set(map(tuple, df.loc[df.observed & df.role.eq(role), ["x", "y"]].to_numpy())))
    if len(points) < 3:
        return empty

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def half(sequence):
        hull = []
        for p in sequence:
            while len(hull) >= 2 and cross(hull[-2], hull[-1], p) <= 0:
                hull.pop()
            hull.append(p)
        return hull

    hull = half(points)[:-1] + half(reversed(points))[:-1]
    return np.array(hull, dtype=float) if len(hull) >= 3 else empty


def summary(clip: Clip) -> dict:
    owners = possession(clip)
    kinetics = track_kinematics(clip)
    observed = _usable_rows(clip).groupby("track_id").size()
    roles = clip.frames.drop_duplicates("track_id").set_index("track_id").role
    tracks = {}
    for track, group in kinetics.groupby("track_id", sort=True):
        speeds = group.speed_mps.dropna()
        tracks[str(track)] = {
            "role": str(roles.loc[track]),
            "distance_m": float(group.cum_distance_m.max()),
            "top_speed_mps": float(speeds.max()) if len(speeds) else None,
            "mean_speed_mps": float(speeds.mean()) if len(speeds) else None,
            "observed_frames": int(observed.get(track, 0)),
        }
    return {"possession_share": _share(owners), "pass_count": _passes(owners), "tracks": tracks}
