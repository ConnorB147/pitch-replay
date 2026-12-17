import numpy as np
import pytest

from pitch_replay.espn import Game, Play
from pitch_replay.shot_check import check_shots, shot_spot
from pitch_replay.tracking import Event
from test_tracking import clip


def play(clock_s, at=None, kind="Jump Shot"):
    return Play(1, clock_s, "home", kind, "", (), at is not None, False, at, 0, 0)


def test_spot_is_turned_to_the_basket_attacked():
    np.testing.assert_allclose(shot_spot((25, 0), "right"), [41.75, 0])
    np.testing.assert_allclose(shot_spot((35, 20), "right"), [21.75, 10])
    np.testing.assert_allclose(shot_spot((35, 20), "left"), [-21.75, -10])


def test_counts_shots_in_view_with_a_shooter_near_and_compares_with_swapped_spots():
    # 12 s from 11:40, attacking right: the home player stands at one shot's spot, then at the other's.
    first, second = (45, 10), (5, 10)
    at = [shot_spot(first, "right")] * 150 + [shot_spot(second, "right")] * 150
    # ESPN logged both plays late; the events say when they happened, 4 s and 10 s in.
    events = [Event(0, "", 0, 0), Event(100, "", 0, 0), Event(250, "", 0, 0), Event(299, "", 0, 0)]
    tracked = clip(*((f, 1, "home", *xy) for f, xy in enumerate(at)), n=300, events=events)
    lost = "Bad Pass Turnover"
    plays = [play(693, first), play(687, second), play(685, kind=lost), play(600, (25, 5)), play(590, kind=lost)]
    result = check_shots([tracked], Game({}, {}, plays))
    assert result.total == 3 and len(result.shots) == 2  # the last one's possession has no file
    assert result.share == 1 and result.swapped_share == 0
    assert result.shots[0][1] == pytest.approx(0, abs=1e-4)
