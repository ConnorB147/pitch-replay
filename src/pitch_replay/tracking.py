"""The on-disk format shared by the extractor and the viewer: one folder per possession.

Positions are feet from the centre of the floor (see court_model). A clip keeps only the live part of the video,
so its frames are numbered from 0 and the timeline says which video frame each one came from.
"""

from bisect import bisect_right
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd

ROLES = ("home", "away", "referee", "ball")
FORMAT_VERSION = 2  # version 1 was football, in metres
FRAME_COLUMNS = {
    "frame": "int32",
    "track_id": "int32",
    "role": "string",
    "x": "float32",
    "y": "float32",
    "observed": "bool",  # False where the position was filled in between two sightings
    "confidence": "float32",
}
TIMELINE_COLUMNS = {
    "frame": "int32",
    "video_frame": "int32",
    "clock_s": "float32",  # seconds left in the period
    "polygon": object,  # x, y, x, y... corners of the floor in view, or None when the camera was elsewhere
    "court_to_image": object,  # 3x3 mapping to straightened video pixels, row by row, or None
}


class TrackingFormatError(ValueError):
    """A clip does not follow the tracking format."""


def frame_range(
    n_frames: int | None, fps: float, start_s: float = 0.0, end_s: float | None = None
) -> tuple[int, int | None]:
    """Start-inclusive, end-exclusive frame bounds; None means no known end."""
    if (
        not math.isfinite(start_s)
        or start_s < 0
        or (end_s is not None and (not math.isfinite(end_s) or end_s < start_s))
    ):
        raise ValueError("invalid time window")
    first = math.ceil(start_s * fps - 1e-7)
    stop = math.ceil(end_s * fps - 1e-7) if end_s is not None else n_frames
    if n_frames is not None:
        first = min(first, n_frames)
        stop = min(stop, n_frames)
    return first, stop


@dataclass(frozen=True)
class TeamMeta:
    name: str
    colour: str  # "#RRGGBB"


@dataclass(frozen=True)
class Event:
    """What was true from this frame on: the latest ESPN play, the score and the ten players on the floor."""

    frame: int
    text: str
    home_score: int
    away_score: int
    home_five: tuple[str, ...] = ()
    away_five: tuple[str, ...] = ()


@dataclass(frozen=True)
class PlayerName:
    number: str  # jersey
    name: str


@dataclass
class ClipMeta:
    fps: float
    home: TeamMeta
    away: TeamMeta
    source: str
    number: int  # of the possession, counting from 1 over the game
    period: int
    offence: str  # "home" or "away"
    attacks: str  # side of the picture the offence shoots at, "left" or "right"
    events: list[Event]  # in order, the first at frame 0
    names: dict[int, PlayerName] = field(default_factory=dict)  # track_id -> player, where the jersey was readable
    source_video: str | None = None
    lens_k: float = 0.0  # lens curvature court_to_image assumes has been removed
    format_version: int = FORMAT_VERSION


def _validate_meta(meta):
    if meta.format_version != FORMAT_VERSION:
        raise TrackingFormatError(f"unsupported format_version: {meta.format_version}")
    if not np.isfinite(meta.fps) or meta.fps <= 0:
        raise TrackingFormatError("fps must be positive")
    if meta.offence not in ("home", "away") or meta.attacks not in ("left", "right"):
        raise TrackingFormatError("offence must be home or away, and attacks left or right")
    for team in (meta.home, meta.away):
        if not isinstance(team.colour, str) or not re.fullmatch(r"#[0-9A-Fa-f]{6}", team.colour):
            raise TrackingFormatError("team colour must be #RRGGBB")
    frames = [event.frame for event in meta.events]
    if not frames or frames[0] != 0 or frames != sorted(frames):
        raise TrackingFormatError("events must be in order and start at frame 0")


def _typed(table, columns):
    missing = set(columns) - set(table.columns)
    if missing:
        raise TrackingFormatError(f"missing columns: {', '.join(sorted(missing))}")
    try:
        return table[list(columns)].astype(columns)
    except (ValueError, TypeError, OverflowError) as exc:
        raise TrackingFormatError(f"invalid column values: {exc}") from exc


def _validate_frames(frames, n_frames):
    result = _typed(frames, FRAME_COLUMNS)
    if not result.role.isin(ROLES).all():
        raise TrackingFormatError("role must be one of " + ", ".join(ROLES))
    if not np.isfinite(result[["x", "y"]].to_numpy()).all():
        raise TrackingFormatError("x and y must be finite")
    if result.duplicated(["frame", "track_id"]).any():
        raise TrackingFormatError("duplicate (frame, track_id)")
    if not result.frame.between(0, n_frames - 1).all():
        raise TrackingFormatError("frame outside clip bounds")
    return result.sort_values(["frame", "track_id"], ignore_index=True)


def _validate_timeline(timeline):
    result = _typed(timeline, TIMELINE_COLUMNS).reset_index(drop=True)
    if not result.frame.eq(np.arange(len(result))).all():
        raise TrackingFormatError("timeline must list every frame once, from 0")
    for polygon in result.polygon.dropna():
        if len(polygon) < 6 or len(polygon) % 2 or not np.isfinite(np.asarray(polygon, float)).all():
            raise TrackingFormatError("polygon needs at least 3 finite corners")
    return result


class Clip:
    """One possession. Treat its tables as immutable; build a new Clip after edits."""

    def __init__(self, meta: ClipMeta, frames: pd.DataFrame, timeline: pd.DataFrame):
        _validate_meta(meta)
        self.meta = meta
        self.timeline = _validate_timeline(timeline)
        self.n_frames = len(self.timeline)
        self.frames = _validate_frames(frames, self.n_frames)
        self._polygons = [None if p is None else np.asarray(p, float).reshape(-1, 2) for p in self.timeline.polygon]
        # The table is sorted, so each frame's rows are one slice.
        self._bounds = np.searchsorted(self.frames.frame.to_numpy(), np.arange(self.n_frames + 1))

    def at(self, frame: int) -> pd.DataFrame:
        """The rows of one frame, none if it is outside the clip."""
        inside = 0 <= frame < self.n_frames
        return self.frames.iloc[self._bounds[frame] : self._bounds[frame + 1]] if inside else self.frames.iloc[:0]

    def visible_polygon(self, frame: int) -> np.ndarray | None:
        """Corners of the floor the camera saw, or None when it wasn't showing the court."""
        return self._polygons[frame] if 0 <= frame < self.n_frames else None

    def event(self, frame: int) -> Event:
        """The latest event at a frame."""
        return self.meta.events[max(0, bisect_right(self.meta.events, frame, key=lambda e: e.frame) - 1)]


def save_clip(clip: Clip, folder: Path) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "clip.json").write_text(json.dumps(asdict(clip.meta), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    clip.frames.to_parquet(folder / "frames.parquet", index=False)
    clip.timeline.to_parquet(folder / "timeline.parquet", index=False)


def load_clip(folder: Path) -> Clip:
    folder = Path(folder)
    try:
        data = json.loads((folder / "clip.json").read_text(encoding="utf-8"))
        data["home"], data["away"] = TeamMeta(**data["home"]), TeamMeta(**data["away"])
        data["events"] = [
            Event(**{**event, "home_five": tuple(event["home_five"]), "away_five": tuple(event["away_five"])})
            for event in data["events"]
        ]
        data["names"] = {int(track): PlayerName(**name) for track, name in data["names"].items()}
        return Clip(
            ClipMeta(**data), pd.read_parquet(folder / "frames.parquet"), pd.read_parquet(folder / "timeline.parquet")
        )
    except TrackingFormatError:
        raise
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise TrackingFormatError(f"invalid clip {folder}: {exc}") from exc


def clip_folders(folder: Path) -> list[Path]:
    """The clip itself, or every possession inside a game folder, in order."""
    folder = Path(folder)
    if (folder / "clip.json").exists():
        return [folder]
    clips = sorted(path.parent for path in folder.glob("*/clip.json"))
    if not clips:
        raise TrackingFormatError(f"no possessions in {folder}")
    return clips
