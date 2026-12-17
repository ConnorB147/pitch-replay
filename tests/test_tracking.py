from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pitch_replay.tracking import (
    FRAME_COLUMNS, Clip, ClipMeta, Event, PlayerName, TeamMeta, TrackingFormatError, clip_folders, load_clip, save_clip,
)

FLOOR = [-47.0, -25.0, 47.0, -25.0, 47.0, 25.0, -47.0, 25.0]


def meta(**changes):
    made = ClipMeta(25.0, TeamMeta("HOM", "#E63946"), TeamMeta("AWY", "#2A6FDB"), "test", 1, 1, "home", "right",
                    [Event(0, "", 0, 0)])
    return replace(made, **changes)


def rows(*data):
    """(frame, track_id, role, x, y) with an optional observed."""
    full = [(*r[:5], r[5] if len(r) > 5 else True, 1.0) for r in data]
    return pd.DataFrame(full, columns=list(FRAME_COLUMNS))


def timeline(n, polygon=FLOOR):
    return pd.DataFrame({"frame": range(n), "video_frame": range(100, 100 + n), "clock_s": 700 - np.arange(n) / 25,
                         "polygon": [polygon] * n, "court_to_image": [None] * n})


def clip(*data, n=10, polygon=FLOOR, **changes):
    return Clip(meta(**changes), rows(*data), timeline(n, polygon))


def test_round_trip(tmp_path):
    saved = clip((1, 2, "away", 1, 2), (0, 1, "home", 0, 0), names={1: PlayerName("30", "Stephen Curry")},
                 events=[Event(0, "", 0, 0, ("A",), ("B",)), Event(4, "shot", 2, 0)])
    save_clip(saved, tmp_path)
    loaded = load_clip(tmp_path)
    assert loaded.meta == saved.meta
    pd.testing.assert_frame_equal(loaded.frames, saved.frames)
    np.testing.assert_array_equal(loaded.visible_polygon(3), saved.visible_polygon(3))
    assert loaded.at(1).track_id.tolist() == [2] and loaded.at(99).empty
    assert [loaded.event(f).text for f in (0, 3, 4, 9)] == ["", "", "shot", "shot"]


@pytest.mark.parametrize("bad", [
    rows((0, 1, "goalkeeper", 0, 0)), rows((0, 1, "home", np.nan, 0)), rows((10, 1, "home", 0, 0)),
    rows((0, 1, "home", 0, 0), (0, 1, "home", 1, 1)), rows((0, 1, "home", 0, 0)).drop(columns="x"),
])
def test_bad_rows_are_refused(bad):
    with pytest.raises(TrackingFormatError):
        Clip(meta(), bad, timeline(10))


@pytest.mark.parametrize("change", [
    {"fps": 0}, {"offence": "ball"}, {"attacks": "up"}, {"format_version": 1}, {"events": []},
    {"events": [Event(3, "", 0, 0)]}, {"home": TeamMeta("HOM", "red")},
])
def test_bad_details_are_refused(change):
    with pytest.raises(TrackingFormatError):
        clip(**change)


def test_game_folder_lists_its_possessions_in_order(tmp_path):
    for name in ("002_b", "001_a"):
        save_clip(clip(), tmp_path / name)
    assert [f.name for f in clip_folders(tmp_path)] == ["001_a", "002_b"]
    assert clip_folders(tmp_path / "001_a") == [tmp_path / "001_a"]
    with pytest.raises(TrackingFormatError, match="no possessions"):
        clip_folders(tmp_path / "001_a" / "nothing")
