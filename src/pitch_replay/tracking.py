"""The versioned on-disk contract between tracking producers and consumers."""
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROLES = ("home", "away", "referee", "ball", "unknown")
FORMAT_VERSION = 1
FRAME_COLUMNS = {
    "frame": "int32", "t": "float64", "track_id": "int32", "role": "string",
    "x": "float32", "y": "float32", "observed": "bool", "confidence": "float32",
}


class TrackingFormatError(ValueError):
    """A clip does not conform to the tracking contract."""


@dataclass(frozen=True)
class Segment:
    start_frame: int
    end_frame: int
    usable: bool


@dataclass(frozen=True)
class TeamMeta:
    name: str
    colour: str


@dataclass
class MatchMeta:
    fps: float
    home: TeamMeta
    away: TeamMeta
    source: str
    n_frames: int
    segments: list[Segment]
    pitch_length: float = 105.0
    pitch_width: float = 68.0
    format_version: int = FORMAT_VERSION


def validate_frames(frames: pd.DataFrame, meta: MatchMeta) -> pd.DataFrame:
    if meta.format_version != FORMAT_VERSION:
        raise TrackingFormatError(f"unsupported format_version: {meta.format_version}")
    if not np.isfinite(meta.fps) or meta.fps <= 0 or meta.n_frames < 0:
        raise TrackingFormatError("fps must be positive and n_frames nonnegative")
    if not all(np.isfinite(v) and v > 0 for v in (meta.pitch_length, meta.pitch_width)):
        raise TrackingFormatError("pitch dimensions must be positive")
    missing = set(FRAME_COLUMNS) - set(frames.columns)
    if missing:
        raise TrackingFormatError(f"missing columns: {', '.join(sorted(missing))}")
    for column in ("frame", "track_id"):
        try:
            values = pd.to_numeric(frames[column], errors="raise")
            valid = (values.notna().all() and values.between(-(2**31), 2**31 - 1).all()
                     and values.mod(1).eq(0).all())
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            raise TrackingFormatError(f"{column} must contain non-null int32 integers")
    if frames.observed.isna().any() or not frames.observed.isin([True, False]).all():
        raise TrackingFormatError("observed must contain boolean values (or 0/1), with no nulls")
    try:
        result = frames.loc[:, list(FRAME_COLUMNS)].astype(FRAME_COLUMNS).copy()
    except (ValueError, TypeError, OverflowError) as exc:
        raise TrackingFormatError(f"invalid column values: {exc}") from exc
    if not result.role.isin(ROLES).all():
        raise TrackingFormatError("role must be one of " + ", ".join(ROLES))
    if not np.isfinite(result[["x", "y"]].to_numpy()).all():
        raise TrackingFormatError("x and y must be finite")
    if result.duplicated(["frame", "track_id"]).any():
        raise TrackingFormatError("duplicate (frame, track_id)")
    if not result.frame.between(0, meta.n_frames - 1).all():
        raise TrackingFormatError("frame outside clip bounds")
    return result.sort_values(["frame", "track_id"]).reset_index(drop=True)


@dataclass
class Clip:
    """Validated clip. Treat frames as immutable; build a new Clip after edits."""
    meta: MatchMeta
    frames: pd.DataFrame
    _index: dict = field(init=False, repr=False)
    _empty: pd.DataFrame = field(init=False, repr=False)
    _usable: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.frames = validate_frames(self.frames, self.meta)
        self._index = {}
        for key, indices in self.frames.groupby("frame", sort=False).indices.items():
            self._index[int(key)] = slice(int(indices[0]), int(indices[-1]) + 1)
        self._empty = self.frames.iloc[:0]
        self._usable = np.ones(self.meta.n_frames, dtype=bool)
        for segment in self.meta.segments:
            if not segment.usable:
                self._usable[max(0, segment.start_frame):segment.end_frame + 1] = False

    @property
    def duration(self) -> float:
        return self.meta.n_frames / self.meta.fps

    def at(self, frame: int) -> pd.DataFrame:
        index = self._index.get(frame)
        return self._empty if index is None else self.frames.iloc[index]

    def usable(self, frame: int) -> bool:
        return 0 <= frame < self.meta.n_frames and bool(self._usable[frame])


def save_clip(clip: Clip, folder: Path) -> None:
    folder = Path(folder)
    frames = validate_frames(clip.frames, clip.meta)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "match.json").write_text(json.dumps(asdict(clip.meta), indent=2) + "\n")
    frames.to_parquet(folder / "frames.parquet", index=False)


def load_clip(folder: Path) -> Clip:
    folder = Path(folder)
    try:
        data = json.loads((folder / "match.json").read_text())
        if not isinstance(data, dict):
            raise TrackingFormatError("match.json must contain a metadata object")
        if data.get("format_version") != FORMAT_VERSION:
            raise TrackingFormatError(f"unsupported format_version: {data.get('format_version')}")
        data["home"] = TeamMeta(**data["home"])
        data["away"] = TeamMeta(**data["away"])
        data["segments"] = [Segment(**s) for s in data["segments"]]
        return Clip(MatchMeta(**data), pd.read_parquet(folder / "frames.parquet"))
    except TrackingFormatError:
        raise
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise TrackingFormatError(f"invalid clip: {exc}") from exc
