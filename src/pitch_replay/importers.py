"""Open tracking data enters the same Clip contract as any future extractor."""
from hashlib import sha256
import math
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .tracking import Clip, FRAME_COLUMNS, MatchMeta, TeamMeta, load_clip, save_clip


def clip_from_kloppy(dataset, start_s: float = 0.0, end_s: float | None = None) -> Clip:
    from kloppy.domain import Ground, Unit, Provider

    _validate_window(start_s, end_s)
    metadata = dataset.metadata
    fps = float(metadata.frame_rate or 25.0)
    dims = metadata.pitch_dimensions
    factor = .9144 if dims.unit == Unit.YARDS else .01 if dims.unit == Unit.CENTIMETERS else 1
    length = float(dims.pitch_length or (dims.x_dim.max - dims.x_dim.min) * factor)
    width = float(dims.pitch_width or (dims.y_dim.max - dims.y_dim.min) * factor)
    teams = {team.ground: team for team in metadata.teams}
    home = teams.get(Ground.HOME)
    away = teams.get(Ground.AWAY)
    records = list(dataset.records)
    if metadata.provider == Provider.SKILLCORNER:
        for record in records:
            if (any("is_detected" not in data.other_data for data in record.players_data.values())
                    or (record.ball_coordinates is not None and "ball_is_detected" not in record.other_data)):
                raise ValueError("SkillCorner visibility flags missing; use import_open_data to preserve raw detections")

    def timestamp(record):
        # Kloppy timestamps are period-relative. Period starts provide match time.
        start = record.period.start_timestamp
        return record.timestamp.total_seconds() + (start.total_seconds() if hasattr(start, "total_seconds") else 0)

    origin = timestamp(records[0]) if records else 0
    times = [timestamp(record) - origin for record in records]
    first = math.ceil(start_s * fps - 1e-7)
    available = round(times[-1] * fps) + 1 if times else 0
    stop = min(available, math.ceil(end_s * fps - 1e-7)) if end_s is not None else available
    n_frames = max(0, stop - first)
    ids, last, rows = {}, {}, []

    def coordinates(point):
        if point is None or not np.isfinite([point.x, point.y]).all():
            return None
        return ((point.x - dims.x_dim.min) / (dims.x_dim.max - dims.x_dim.min) * length - length / 2,
                (point.y - dims.y_dim.min) / (dims.y_dim.max - dims.y_dim.min) * width - width / 2)

    for record, t in zip(records, times):
        source_frame = round(t * fps)
        if source_frame >= stop:
            break
        current = {}
        for player, data in record.players_data.items():
            if player not in ids:
                ids[player] = len(ids) + 1
            role = "home" if player.team.ground == Ground.HOME else "away" if player.team.ground == Ground.AWAY else "unknown"
            detected = data is not None and data.other_data.get("is_detected", True) is True
            pos = coordinates(data.coordinates) if detected else None
            if pos is not None:
                last[player] = (pos, role)
                current[player] = True
        ball = coordinates(record.ball_coordinates) if record.other_data.get("ball_is_detected", True) is True else None
        if ball is not None:
            last[None] = (ball, "ball")
            current[None] = True
        if source_frame < first:
            continue
        frame = source_frame - first
        for key, (pos, role) in last.items():
            observed = current.get(key, False)
            rows.append((frame, frame / fps, 0 if key is None else ids[key], role,
                         *pos, observed, float(observed)))
    meta = MatchMeta(fps, TeamMeta(home.name if home else "Home", "#E63946"),
                     TeamMeta(away.name if away else "Away", "#2A6FDB"),
                     f"Open tracking data via kloppy ({metadata.provider.value})",
                     n_frames, [], length, width)
    return Clip(meta, pd.DataFrame(rows, columns=FRAME_COLUMNS))


def import_open_data(provider: str, match_id: str | int, start_s: float = 0.0,
                     end_s: float | None = 60.0) -> Clip:
    from kloppy import metrica, skillcorner
    from kloppy.config import config_context

    if provider not in ("metrica", "skillcorner"):
        raise ValueError("valid providers: metrica, skillcorner")
    _validate_window(start_s, end_s)
    key = sha256(f"v2:{provider}:{match_id}:{start_s}:{end_s}".encode()).hexdigest()[:24]
    cache = Path(".pitch-replay-cache") / key
    if (cache / "match.json").exists():
        return load_clip(cache)
    # Load one extra frame because provider timestamps can start at 1/fps.
    rate = 25 if provider == "metrica" else 10
    limit = math.ceil(end_s * rate) + 1 if end_s is not None else None
    loader = metrica.load_open_data if provider == "metrica" else skillcorner.load_open_data
    kwargs = {"include_empty_frames": True} if provider == "skillcorner" else {}
    with config_context("cache", str((Path(".pitch-replay-cache") / "raw").resolve())):
        dataset = loader(match_id=match_id, limit=limit, **kwargs)
        if provider == "skillcorner":
            _restore_skillcorner_visibility(dataset, match_id)
    clip = clip_from_kloppy(dataset, start_s, end_s)
    save_clip(clip, cache)
    return clip


def _restore_skillcorner_visibility(dataset, match_id) -> None:
    """kloppy 3.19 drops detection flags. Reattach them from the same cached JSONL.

    Missing flags are conservatively unobserved. Never use extrapolated coordinates
    as a last *measured* position. No third-party fixture is bundled with the app.
    """
    from kloppy.io import open_as_file
    from kloppy.utils import github_resolve_raw_data_url

    remaining = {record.frame_id: record for record in dataset.records}
    if not remaining:
        return
    uri = github_resolve_raw_data_url(
        repository="SkillCorner/opendata", branch="master",
        file=f"data/matches/{match_id}/{match_id}_tracking_extrapolated.jsonl")
    with open_as_file(uri) as raw:
        for line in raw:
            if not line.strip():
                continue
            item = json.loads(line)
            record = remaining.pop(item["frame"], None)
            if record is not None:
                detected = {str(p["player_id"]): p.get("is_detected") is True
                            for p in item.get("player_data", [])}
                for player, data in record.players_data.items():
                    data.other_data["is_detected"] = detected.get(player.player_id, False)
                record.other_data["ball_is_detected"] = (item.get("ball_data") or {}).get("is_detected") is True
            if not remaining:
                break
    if remaining:
        raise ValueError("SkillCorner visibility data does not cover imported frames")


def _validate_window(start_s, end_s):
    if not np.isfinite(start_s) or start_s < 0 or (end_s is not None and
            (not np.isfinite(end_s) or end_s < start_s)):
        raise ValueError("invalid time window")
