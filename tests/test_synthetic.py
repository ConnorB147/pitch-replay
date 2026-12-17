import pandas as pd

from pitch_replay.synthetic import synthetic_clip


def test_same_every_time_with_ten_players_and_a_hidden_spell():
    a, b = synthetic_clip(), synthetic_clip()
    pd.testing.assert_frame_equal(a.frames, b.frames)
    assert a.at(0).role.value_counts().to_dict() == {"home": 5, "away": 5, "referee": 1, "ball": 1}
    assert not a.frames.observed.all()
