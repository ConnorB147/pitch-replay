import json

import numpy as np
import pytest

from pitch_replay.stats import MPH, distances, floor_control, hull, inside, offence_heatmap, spacing, speeds, summary
from pitch_replay.synthetic import synthetic_clip
from test_tracking import clip

SQUARE = [(0, 1, "home", 10, -5), (0, 2, "home", 10, 5), (0, 3, "home", 20, -5), (0, 4, "home", 20, 5)]


def test_speed_and_distance_of_a_steady_run():
    running = clip(*((f, 1, "home", 0.4 * f, 0) for f in range(51)), n=51)  # 10 feet a second
    mph = speeds(running).mph
    np.testing.assert_allclose(mph.dropna(), 10 * MPH, rtol=1e-4)
    assert distances(running)[1] == pytest.approx(0.4 * mph.notna().sum(), rel=1e-4)


def test_no_speed_across_filled_in_positions_gaps_or_impossible_runs():
    filled = clip(*((f, 1, "home", 0.4 * f, 0, f != 10) for f in range(21)), n=21)
    gap = clip(*((f, 1, "home", 0.4 * f, 0) for f in range(21) if f != 10), n=21)
    assert speeds(filled).mph.isna().all() and speeds(gap).mph.isna().all()
    assert speeds(clip(*((f, 1, "home", 2.0 * f, 0) for f in range(21)), n=21)).mph.isna().all()


def test_spacing_needs_all_five():
    five = clip(*SQUARE, (0, 5, "home", 15, 0))
    assert spacing(five, 0)[1] == pytest.approx(100)
    assert spacing(clip(*SQUARE), 0) is None
    assert len(hull(np.array([[0, 0], [1, 1], [2, 2]]))) < 3


def test_floor_control_splits_the_floor_and_skips_what_was_out_of_view():
    people = [(0, i, "home", -20, y) for i, y in enumerate((-10, 0, 10), 1)]
    people += [(0, i, "away", 20, y) for i, y in enumerate((-10, 0, 10), 4)]
    grid, share = floor_control(clip(*people), 0)
    assert share == pytest.approx({"home": 0.5, "away": 0.5}) and grid[25, 10] == 0 and grid[25, 80] == 1
    right_half = clip(*people, polygon=[0.0, -25.0, 47.0, -25.0, 47.0, 25.0, 0.0, 25.0])
    grid, share = floor_control(right_half, 0)
    assert share["away"] == 1 and (grid[:, :47] == -1).all()
    assert floor_control(clip(*people[1:]), 0) is None


def test_inside_works_whichever_way_round_the_corners_go():
    square = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], float)
    points = np.array([[1, 1], [3, 1], [2, 1]], float)
    for corners in (square, square[::-1]):
        assert inside(corners, points).tolist() == [True, False, True]


def test_heatmap_turns_possessions_at_the_left_basket_round():
    right = clip((0, 1, "home", 40.5, 10.5))
    left = clip((0, 1, "home", -40.5, -10.5), attacks="left")
    defending = clip((0, 1, "home", 0, 0), offence="away")
    heat = offence_heatmap([right, left, defending], "home")
    assert heat[35, 87] == pytest.approx(2 / 25) and heat.sum() == pytest.approx(2 / 25)


def test_summary_is_plain_json():
    result = summary(synthetic_clip(2))
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["offence"] == "AWY" and result["median_spacing_sq_ft"] > 100 and len(result["players"]) == 10
