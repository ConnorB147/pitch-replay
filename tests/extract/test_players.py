"""Players are drawn as boxes 60 pixels tall on a flat floor seen from straight ahead: 10 pixels to the foot."""

import numpy as np
import pandas as pd
import pytest

from pitch_replay.espn import Player
from pitch_replay.extract.ball import find_holder
from pitch_replay.extract.observe import FEET_ABOVE_BOTTOM, feet_on_court
from pitch_replay.extract.players import track_players
from pitch_replay.extract.uniforms import box_picture, is_own_number, name_tracks

FPS = 30.0
MAPPING = np.array([[10.0, 0, 500], [0, 10, 400], [0, 0, 1]])
UNIFORMS = {"home": ("#E0E0E0", "#E0E0E0"), "away": ("#202020", "#202020"), "referee": ("#8080A0", "#101010")}


def person(frame, x, y, role="home", confidence=0.9, height=62, number=None, uniforms=UNIFORMS):
    column, row = 10 * x + 500, 10 * y + 400
    jersey, shorts = (tuple(int(c[i : i + 2], 16) for i in (5, 3, 1)) for c in uniforms[role])
    image = np.zeros((60, 30, 3), np.uint8)
    image[:30], image[30:] = jersey, shorts
    return {"frame": frame, "x1": column - 12, "y1": row - height, "x2": column + 12, "y2": row, "confidence": confidence,
            "cls": "person", "picture": box_picture(image, 0, 0, 30, 60), "number": number, "number_confidence": 0.9}


def ball(frame, x, y, up, confidence=0.5):
    column, row = 10 * x + 500, 10 * y + 400 - 10 * up
    return {"frame": frame, "x1": column - 4, "y1": row - 4, "x2": column + 4, "y2": row + 4, "confidence": confidence,
            "cls": "ball", "picture": b"", "number": None, "number_confidence": np.nan}


def track(boxes, last=59, uniforms=UNIFORMS):
    mappings = {f: MAPPING for f in range(last + 1)}
    boxes = feet_on_court(pd.DataFrame(boxes), mappings)
    return track_players(boxes, mappings, [(0, last)], FPS, uniforms, 720), boxes, mappings


def test_crossing_opponents_keep_their_teams_and_a_short_gap_is_filled_in():
    boxes = []
    for f in range(60):
        boxes.append(person(f, -6 + 0.2 * f, 0, "away"))
        if not 20 <= f < 30:
            boxes.append(person(f, 6 - 0.2 * f, 1))
    tracks, *_ = track(boxes)
    assert tracks.groupby("role").track_id.nunique().to_dict() == {"home": 1, "away": 1}
    home = tracks[tracks.role == "home"].set_index("frame")
    assert len(home) == 60 and (~home.observed).sum() == 10 and not home.observed[20:29].any()
    np.testing.assert_allclose(home.x[10:50], 6 - 0.2 * np.arange(10, 50), atol=0.3)


def test_a_team_dressed_almost_like_the_referees_is_still_told_apart():
    uniforms = {**UNIFORMS, "home": ("#5A5A78", "#101010")}  # 15 apart in CIELAB, where most uniforms are 30 or more
    boxes = [person(f, x, 0, role, uniforms=uniforms) for f in range(60) for x, role in ((-5, "home"), (5, "referee"))]
    tracks, *_ = track(boxes, uniforms=uniforms)
    assert tracks.groupby("role").x.median().round().to_dict() == {"home": -5, "referee": 5}


def test_at_most_five_of_a_team_and_the_surest_stay():
    boxes = [person(f, 6 * i - 15, 0, confidence=0.9 if i else 0.5) for f in range(60) for i in range(6)]
    tracks, *_ = track(boxes)
    assert tracks.groupby("frame").size().eq(5).all() and tracks.x.min() > -10


def test_people_off_the_floor_and_in_other_clothes_are_left_out():
    boxes = [person(f, 0, 27) for f in range(60)]
    green = np.full((60, 30, 3), (0, 200, 0), np.uint8)
    boxes += [{**person(f, 0, 0), "picture": box_picture(green, 0, 0, 30, 60)} for f in range(60)]
    assert track(boxes)[0].empty


def test_feet_are_a_little_above_the_bottom_of_the_box():
    boxes = feet_on_court(pd.DataFrame([person(0, 3, 2)]), {0: MAPPING})
    assert boxes[["x", "y"]].iloc[0].tolist() == pytest.approx([3, 2 - FEET_ABOVE_BOTTOM * 6.2])


def test_hidden_feet_are_guessed_from_height():
    # The front player covers the lower third of the one behind, who stands 2 feet further away.
    boxes = []
    for f in range(60):
        boxes += [person(f, 0, 0, "away"), {**person(f, 0.5, -2), "y2": 360.0}]
    tracks, *_ = track(boxes)
    assert tracks[tracks.role == "home"].y.median() == pytest.approx(-2.3 - FEET_ABOVE_BOTTOM * 6.2, abs=0.2)


def test_ball_goes_to_the_player_it_is_seen_on_and_only_when_sure():
    boxes = [person(f, x, 0) for f in range(60) for x in (-10, 10)]
    boxes += [ball(f, -10 if f < 30 else 10, 0, 3) for f in range(60)]
    boxes.append(ball(10, 10, 0, 3, 0.9))  # one false sighting
    tracks, table, mappings = track(boxes)
    left, right = (int(tracks.track_id[(tracks.x < 0) == side].iloc[0]) for side in (True, False))
    holder = find_holder(table, tracks, mappings, [], FPS, 0.2)
    assert set(holder[:25]) == {left} and set(holder[-25:]) == {right}
    assert find_holder(table, tracks, mappings, [], FPS, 0.95).empty
    assert find_holder(table, tracks, mappings, [(0, 0, 1280, 720)], FPS, 0.2).empty  # all on a graphic


def test_the_holder_keeps_the_ball_while_it_is_hidden_for_a_moment():
    boxes = [person(f, x, 0) for f in range(180) for x in (-10, 10)]
    boxes += [ball(f, -10, 0, 3) for f in range(180) if not 30 <= f < 75]
    tracks, table, mappings = track(boxes, 179)
    assert len(find_holder(table, tracks, mappings, [], FPS, 0.2)) == 180
    long_gap = table[~((table.cls == "ball") & table.frame.between(75, 120))]
    assert len(find_holder(long_gap, tracks, mappings, [], FPS, 0.2)) < 110


def test_someone_seen_for_under_a_second_gets_no_dot():
    for frames, dots in ((20, 1), (40, 2)):  # at 30 frames a second
        boxes = [person(f, 0, 0) for f in range(60)] + [person(f, 15, 0) for f in range(10, 10 + frames)]
        assert track(boxes)[0].track_id.nunique() == dots


def test_names_need_several_reads_in_a_row_of_someone_on_the_floor():
    on_floor = [Player("1", "Stephen Curry", "30", "home", True), Player("2", "LeBron James", "23", "away", True),
                Player("3", "Draymond Green", "23", "home", True)]

    def names(reads, role="home", last=59):
        tracks, boxes, _ = track([person(f, 0, 0, role, number=reads.get(f)) for f in range(last + 1)], last)
        tracks, found = name_tracks(tracks, boxes, on_floor, FPS)
        return {found[t].name: (rows.frame.min(), rows.frame.max()) for t, rows in tracks.groupby("track_id") if t in found}

    assert names({5: "30", 10: "30", 15: "30", 20: "3", 25: "11"}) == {"Stephen Curry": (0, 59)}
    assert names({5: "30", 10: "30"}) == {}
    assert names({5: "30", 10: "23", 15: "30", 20: "23", 25: "30"}) == {}
    assert names({5: "23", 10: "23", 15: "23"}, "away") == {"LeBron James": (0, 59)}
    assert names({90: "30", 95: "30", 100: "30"}, last=239) == {"Stephen Curry": (30, 160)}  # 2 s either side
    slipped = {f: "30" if f < 60 else "23" for f in range(30, 100, 10)}
    assert names(slipped, last=119) == {"Stephen Curry": (0, 55), "Draymond Green": (56, 119)}


def test_a_number_on_somebody_else_does_not_count():
    # A dark player on the left half and an opponent in white, with a dark number, on the right.
    crop = np.full((40, 40, 3), 0x20, np.uint8)
    crop[:, 18:], crop[10:20, 24:26] = 0xE0, 0x20
    jerseys = {"home": "#E0E0E0", "away": "#202020"}
    assert is_own_number(crop, (20, 8, 30, 22), "home", jerseys)
    assert not is_own_number(crop, (20, 8, 30, 22), "away", jerseys)
    assert not is_own_number(crop, (32, 8, 40, 22), "home", jerseys)  # at the edge of the box


def test_the_bench_is_left_out():
    # Somebody stands in front of a seated person, whose feet could pass for covered ones. Another stands on the line.
    boxes = []
    for f in range(60):
        boxes += [person(f, 0, -23, "away"), person(f, 0.5, -25.5, height=38), person(f, 10, -24.6)]
    assert set(track(boxes)[0].role) == {"away"}


def test_a_referee_behind_the_score_graphic_is_not_taken_for_a_player():
    grey = np.full((60, 30, 3), (0xA0, 0x80, 0x80), np.uint8)  # only the shirt shows
    boxes = [{**person(f, 0, 15, height=34), "picture": box_picture(grey, 0, 0, 30, 60)} for f in range(60)]
    assert "home" not in set(track(boxes)[0].role)
