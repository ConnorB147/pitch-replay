from types import SimpleNamespace

import numpy as np
import pandas as pd

from pitch_replay.espn import Game, Play, Player, Possession
from pitch_replay.extract.pipeline import _can_hold, _events, _segments, attacked_side, possession_frames


def play(clock_s, text="", score=0):
    return Play(1, clock_s, "home", "Jump Shot", text, ("1",), True, True, None, score, 0, frozenset({"1", "2"}))


def possession(number, start_s, end_s, *plays):
    return Possession(number, 1, start_s, end_s, "home", plays)


def test_every_live_frame_goes_to_one_possession_and_a_skipped_one_gets_none():
    # One frame a second. 11:40 is shown twice: the clock stopped there and the broadcast came back later.
    seconds = [703.5, 702.5, 701.5, 700.5, 700.2, 699.5, 698.5, 650.5, 649.5]
    frames = [0, 1, 2, 3, 50, 51, 52, 90, 91]
    clock = pd.DataFrame({"frame": frames, "period": 1, "clock_s": seconds, "live": True})
    clock.loc[len(clock)] = [200, 1, 640.5, False]
    plays = [possession(1, 720, 700), possession(2, 700, 690), possession(3, 690, 660), possession(4, 660, 640)]
    result = possession_frames(clock, plays, 2)
    assert result[1].tolist() == [0, 1, 2, 3]  # up to the stoppage on the second it ended
    assert result[2].tolist() == [50, 51, 52] and result[3].tolist() == []
    assert result[4].tolist() == [90, 91]


def test_a_possession_ends_before_its_logged_time_unless_the_clock_stopped():
    # 10 frames a second from 11:42. The clock stops at 11:30 and the last frames are the second after that.
    seconds = np.r_[702 - np.arange(1, 121) / 10, [690.0] * 10]
    clock = pd.DataFrame({"frame": range(130), "period": 1, "clock_s": seconds, "live": True})
    result = possession_frames(clock, [possession(1, 702, 696), possession(2, 696, 690)], 25)
    assert result[1].max() == 60 - 1 - 25 and result[2].tolist() == list(range(35, 130))


def test_events_start_with_the_old_score_and_come_before_their_logged_time():
    game = Game({}, {"1": Player("1", "B", "1", "home", True), "2": Player("2", "A", "2", "away", True)}, [])
    seconds = 702 - np.arange(1, 181) / 30
    plays = play(698, "shot", 2), play(696, "foul", 2), play(690, "after the file", 2)
    events = _events(possession(1, 702, 690, *plays), game, play(702), seconds, np.zeros(180, int), 75)
    assert [(e.text, e.home_score) for e in events] == [("", 0), ("shot", 2), ("foul", 2), ("after the file", 2)]
    assert events[1].frame == 120 - 75  # 11:38 ended with frame 119, and the clock ran on
    assert events[2].frame == 150 and events[3].frame == 179  # the clock stopped at 11:36; the last frame
    assert events[0].home_five == ("B",) and events[0].away_five == ("A",)


def test_segments_bridge_short_gaps():
    assert _segments(np.array([1, 2, 5, 30, 31]), 10) == [(1, 5), (30, 31)]


def test_teams_change_ends_at_half_time():
    calibration = SimpleNamespace(attacks_left_first="home")
    sides = [attacked_side(calibration, "home", period) for period in (1, 2, 3, 4, 5)]
    assert sides == ["left", "left", "right", "right", "right"]
    assert attacked_side(calibration, "away", 1) == "right"


def test_the_defence_can_only_have_the_ball_in_the_last_two_seconds():
    # Ten frames a second with a gap: the last two seconds of live frames start at frame 110.
    frames = np.r_[0:50, 100:130]
    players = pd.DataFrame([(f, r) for f in (40, 109, 110, 129) for r in ("home", "away")], columns=["frame", "role"])
    held = _can_hold(players, "home", frames, 10.0)
    assert held.to_numpy().tolist() == [
        [40, "home"], [109, "home"], [110, "home"], [110, "away"], [129, "home"], [129, "away"],
    ]
