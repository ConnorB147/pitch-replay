from datetime import timedelta

import numpy as np
import pytest
from kloppy.domain import (
    DatasetFlag, Frame, Ground, Metadata, MetricaCoordinateSystem, Orientation,
    Period, Player, PlayerData, Point, Point3D, Provider, Team, TrackingDataset,
)

from pitch_replay.importers import clip_from_kloppy, import_open_data
from pitch_replay.tracking import validate_frames


def tiny_dataset():
    home, away = Team("h", "Home", Ground.HOME), Team("a", "Away", Ground.AWAY)
    p = Player("p", home, 1)
    q = Player("q", away, 2)
    never = Player("never", home, 3)
    home.players = [p, never]
    away.players = [q]
    period = Period(1, timedelta(0), timedelta(seconds=1))
    cs = MetricaCoordinateSystem()
    meta = Metadata([period], [home, away], cs, cs.pitch_dimensions,
                    Orientation.HOME_AWAY, DatasetFlag(0), Provider.METRICA, frame_rate=25)
    records = []
    for i in range(4):
        coords = {q: PlayerData(Point(1, 1))}
        if i == 0:
            coords[p] = PlayerData(Point(.5, .5))
        elif i == 2:
            coords[p] = PlayerData(Point(float("nan"), float("nan")))
        elif i == 3:
            coords[p] = PlayerData(Point(.6, .5))
        records.append(Frame(period, timedelta(seconds=i / 25), [], None, None,
                             100 + i, coords, {}, Point3D(.5, .5, 0)))
    return TrackingDataset(records, meta)


def test_clip_from_kloppy_coordinates_centred_metres():
    clip = clip_from_kloppy(tiny_dataset())
    home = clip.at(0).query("role == 'home'").iloc[0]
    away = clip.at(0).query("role == 'away'").iloc[0]
    assert (home.x, home.y) == (0, 0)
    np.testing.assert_allclose([abs(away.x), abs(away.y)], [52.5, 34])


def test_clip_from_kloppy_roles_and_ball():
    clip = clip_from_kloppy(tiny_dataset())
    assert set(clip.at(0).role) == {"home", "away", "ball"}
    assert clip.meta.home.colour == "#E63946"
    assert clip.meta.away.colour == "#2A6FDB"
    assert (clip.frames.confidence == clip.frames.observed.astype(float)).all()


def test_missing_coords_become_unobserved_at_last_position():
    clip = clip_from_kloppy(tiny_dataset())
    home = clip.frames.query("role == 'home'")
    assert home.observed.tolist() == [True, False, False, True]
    assert home.x.tolist()[:3] == [0, 0, 0]


def test_never_seen_player_has_no_rows():
    clip = clip_from_kloppy(tiny_dataset())
    assert len(clip.at(0)) == 3
    assert clip.frames.query("role == 'home'").track_id.nunique() == 1


def test_window_renumbers_frames_from_zero():
    clip = clip_from_kloppy(tiny_dataset(), .04, .12)
    assert clip.meta.n_frames == 2
    assert sorted(clip.frames.frame.unique()) == [0, 1]
    assert sorted(clip.frames.t.unique()) == [0, .04]
    # Carry history into the cut without claiming a new measurement.
    assert not clip.at(0).query("role == 'home'").observed.any()


def test_unknown_provider_raises():
    with pytest.raises(ValueError, match="metrica.*skillcorner"):
        import_open_data("other", 1)


@pytest.mark.network
def test_import_metrica_five_seconds():
    clip = import_open_data("metrica", 1, end_s=5)
    assert clip.meta.n_frames == 125
    assert len(clip.frames) > 1000
    validate_frames(clip.frames, clip.meta)


def test_loader_cache_stays_in_project_and_config_restored(tmp_path, monkeypatch):
    from kloppy import metrica
    from kloppy.config import get_config
    monkeypatch.chdir(tmp_path)
    previous = get_config("cache")
    calls = []

    def load(**kwargs):
        calls.append(kwargs)
        assert str(tmp_path / ".pitch-replay-cache") in get_config("cache")
        return tiny_dataset()

    monkeypatch.setattr(metrica, "load_open_data", load)
    clip = import_open_data("metrica", 1, end_s=.12)
    assert get_config("cache") == previous
    assert import_open_data("metrica", 1, end_s=.12).meta == clip.meta
    assert len(calls) == 1


def test_skillcorner_extrapolated_players_and_ball_are_not_measurements(tmp_path, monkeypatch):
    import io
    import json
    from contextlib import nullcontext
    from kloppy import skillcorner
    dataset = tiny_dataset()
    dataset.metadata.provider = Provider.SKILLCORNER
    home = dataset.metadata.teams[0].players[0]
    dataset.records[1].players_data[home] = PlayerData(Point(.9, .9))
    dataset.records[1].ball_coordinates = Point3D(.9, .9, 0)
    raw = []
    for i, record in enumerate(dataset.records):
        raw.append({"frame": record.frame_id,
                    "player_data": [{"player_id": p.player_id, "is_detected":
                                     (p == home and i == 0) or i == 3}
                                    for p in record.players_data],
                    "ball_data": {"is_detected": i != 1}})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(skillcorner, "load_open_data", lambda **kwargs: dataset)
    monkeypatch.setattr("kloppy.io.open_as_file", lambda uri: nullcontext(io.BytesIO(
        "\n".join(json.dumps(item) for item in raw).encode())))
    c = import_open_data("skillcorner", "test", end_s=.16)
    h = c.frames.query("role == 'home'")
    assert h.observed.tolist() == [True, False, False, True]
    assert h.x.tolist()[:3] == [0, 0, 0]
    assert c.frames.query("role == 'away'").frame.tolist() == [3]
    balls = c.frames.query("role == 'ball'")
    assert balls.observed.tolist() == [True, False, True, True]
    assert balls.x.tolist()[:2] == [0, 0]


def test_skillcorner_dataset_without_visibility_is_rejected():
    dataset = tiny_dataset()
    dataset.metadata.provider = Provider.SKILLCORNER
    with pytest.raises(ValueError, match="visibility"):
        clip_from_kloppy(dataset)


@pytest.mark.parametrize("start,end", [(0, float("inf")), (0, float("nan")),
                                        (float("nan"), 1), (-1, 1), (2, 1)])
def test_import_window_validated_before_network(start, end, tmp_path, monkeypatch):
    from kloppy import metrica
    calls = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(metrica, "load_open_data", lambda **kw: calls.append(kw))
    with pytest.raises(ValueError, match="time window"):
        import_open_data("metrica", 1, start, end)
    assert calls == []
