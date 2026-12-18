import cv2
import numpy as np
import pandas as pd
import pytest

from pitch_replay.cli import main
from pitch_replay.extract.homography import project
from pitch_replay.extract.marks import Marks, load_marks, mark_frames, save_marks, score_balls, score_marks
from pitch_replay.extract.video import straighten_points
from pitch_replay.tracking import FRAME_COLUMNS, Clip, ClipMeta, Event, TeamMeta, save_clip

SIZE = (640, 480)
# 10 pixels per foot, with the middle of the floor in the middle of the picture: 64 by 48 feet are in view.
COURT = [10.0, 0, 320, 0, 10, 240, 0, 0, 1]


def clip(*dots, video="game.avi", lens_k=0.0):
    """Video frames 100 to 103 of a game, all showing the court, with (frame, track_id, role, x, y) dots."""
    meta = ClipMeta(25.0, TeamMeta("HOM", "#E63946"), TeamMeta("AWY", "#2A6FDB"), "test", 1, 1, "home", "right",
                    [Event(0, "", 0, 0)], source_video=video, lens_k=lens_k)
    timeline = pd.DataFrame({"frame": range(4), "video_frame": range(100, 104), "clock_s": 699.5,
                             "polygon": None, "court_to_image": [COURT] * 4})
    return Clip(meta, pd.DataFrame([(*d, True, 1.0) for d in dots], columns=list(FRAME_COLUMNS)), timeline)


def marks(frames, video="game.avi", balls=None):
    return Marks(video, SIZE, frames, balls or {})


def test_players_are_found_missed_or_wrong():
    tracked = clip(
        (1, 1, "home", 1, 0), (1, 2, "away", 10, 12), (1, 3, "away", -20, 0), (1, 4, "referee", 5, 5),
        (1, 5, "home", 40, 0),  # out of the picture, where nobody can be marked
        (2, 1, "home", 0, 0),
    )
    clicks = [("home", 320, 240), ("home", 420, 360), ("away", 430, 360)]  # (0, 0), (10, 12) and (11, 12) feet
    table, scored = score_marks([tracked], marks({101: clicks, 102: [], 900: clicks}))
    assert scored == 1  # 102 was skipped and 900 isn't in the folder
    assert table[["role", "result"]].to_numpy().tolist() == [
        ["home", "found"], ["home", "missed"], ["away", "found"], ["away", "wrong"],
    ]
    np.testing.assert_allclose(table[["x", "y"]], [[0, 0], [10, 12], [11, 12], [-20, 0]], atol=1e-6)
    np.testing.assert_allclose(table.feet, [1, np.nan, 1, np.nan], atol=1e-6)
    assert set(table.number) == {1} and set(table.period) == {1}


def test_one_dot_counts_for_one_player_only():
    tracked = clip((0, 1, "home", 1, 0))
    table, _ = score_marks([tracked], marks({100: [("home", 320, 240), ("home", 340, 240)]}))
    assert sorted(table.result) == ["found", "missed"]


def test_clicks_are_straightened_like_the_video_was():
    pixel = (600, 420)
    feet = project(np.linalg.inv(np.reshape(COURT, (3, 3))), straighten_points([pixel], *SIZE, 0.05))[0]
    assert np.linalg.norm(feet - [28, 18]) > 0.5  # the curve matters here
    table, _ = score_marks([clip((0, 1, "home", *feet), lens_k=0.05)], marks({100: [("home", *pixel)]}))
    assert table.result.tolist() == ["found"] and table.feet[0] < 1e-3


def test_marks_of_another_video_are_refused():
    with pytest.raises(ValueError, match="other.avi"):
        score_marks([clip()], marks({100: [("home", 1, 1)]}, "other.avi"))


def test_marks_survive_saving(tmp_path):
    path = tmp_path / "new" / "marks.json"
    saved = marks({7: [("away", 1.0, 2.0)], 3: []}, balls={7: (5.0, 6.0), 3: None})
    save_marks(saved, path)
    assert load_marks(path) == saved and list(load_marks(path).frames) == [7, 3]
    assert [p.name for p in path.parent.iterdir()] == ["marks.json"]


@pytest.mark.parametrize("text", ["", "[]", "{}", '{"video": "a", "size": [1, 2], "frames": {"1": [["coach", 1, 2]]}}'])
def test_a_file_that_is_not_marks_is_refused_and_left_alone(tmp_path, text):
    path = tmp_path / "marks.json"
    path.write_text(text)
    with pytest.raises(ValueError, match="marks.json"):
        mark_frames([clip()], path, 3)
    assert path.read_text() == text


def test_marking_no_frames_is_refused(tmp_path):
    with pytest.raises(ValueError, match="at least one"):
        mark_frames([clip()], tmp_path / "marks.json", 0)


@pytest.fixture
def window(tmp_path, monkeypatch):
    """Runs mark_frames on a real little video with scripted clicks and keys."""
    import pygame

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    video = tmp_path / "game.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"FFV1"), 10, SIZE)
    for _ in range(104):
        writer.write(np.zeros((*SIZE[::-1], 3), np.uint8))
    writer.release()
    out = tmp_path / "marks.json"

    def run(*actions, count=3):
        events = iter([
            pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=a[0], pos=a[1:]) if isinstance(a, tuple)
            else pygame.event.Event(pygame.KEYDOWN, key=getattr(pygame, f"K_{a}"))
            for a in actions
        ])
        monkeypatch.setattr(pygame.event, "wait", lambda: next(events))
        mark_frames([clip(video=str(video))], out, count)
        assert next(events, None) is None and not pygame.display.get_init()
        return list(load_marks(out).frames.items()) if out.exists() else []

    return run


def test_clicks_are_saved_frame_by_frame(window):
    assert window((1, 10, 20), "ESCAPE") == []  # not finished with the frame
    saved = window((1, 10, 20), (3, 30, 40), (1, 5, 5), "BACKSPACE", "RETURN", "RETURN", (1, 9, 9), "ESCAPE")
    assert [points for _, points in saved] == [[("home", 10, 20), ("away", 30, 40)], []]
    assert all(100 <= frame < 104 for frame, _ in saved)
    # Carries on with the next frame, and closes after the last one.
    again = window((3, 7, 8), "RETURN")
    assert again[:2] == saved and again[2][1] == [("away", 7, 8)] and len(dict(again)) == 3


def test_backspace_goes_back_to_fix_an_earlier_frame(window):
    first, second = window((1, 1, 1), "RETURN", (1, 2, 2), "RETURN", "ESCAPE")
    fixed = window("BACKSPACE", "BACKSPACE", "BACKSPACE", "BACKSPACE", (3, 3, 3), "RETURN", "ESCAPE")
    assert fixed == [(first[0], [("away", 3, 3)]), second]
    # A finished file opens on its last frame, so that one can be fixed too.
    assert window("BACKSPACE", (1, 4, 4), "RETURN", count=1)[1] == (second[0], [("home", 4, 4)])


def test_the_ball_is_marked_with_a_middle_click_or_b(tmp_path, window, monkeypatch):
    import pygame

    monkeypatch.setattr(pygame.mouse, "get_pos", lambda: (50, 60))
    # A second ball replaces the first, Backspace takes it away like any mark, and Enter without one means not seen.
    saved = window((2, 10, 20), (2, 30, 40), (1, 1, 1), "RETURN", "b", "BACKSPACE", "RETURN", "b", "RETURN")
    assert [points for _, points in saved] == [[("home", 1, 1)], [], []]
    assert list(load_marks(tmp_path / "marks.json").balls.values()) == [(30, 40), None, (50, 60)]


def test_marks_from_before_balls_open_on_their_first_frame(tmp_path, window):
    path = tmp_path / "marks.json"
    path.write_text('{"video": "game.avi", "size": [640, 480], "frames": {"101": [["home", 1, 2]]}}')
    assert load_marks(path).balls == {}
    assert window((2, 7, 8), "RETURN", count=1) == [(101, [("home", 1, 2)])]
    assert load_marks(path).balls == {101: (7, 8)}


def test_balls_are_found_wrong_missed_or_in_the_air():
    # Players stand at (0, 0) and (20, 0) feet, pixels (320, 240) and (520, 240). The ball is drawn on the first, twice.
    tracked = clip(*[(f, t, "home", x, 0) for f in range(4) for t, x in ((1, 0), (2, 20))],
                   *[(f, 0, "ball", 0, 0) for f in (0, 1)])
    balls = {100: (322, 225), 101: (515, 225), 102: (518, 220), 103: (420, 225), 900: (1, 1)}
    assert score_balls([tracked], marks({}, balls=balls)).result.tolist() == ["found", "wrong", "missed", "in the air"]
    assert score_balls([tracked], marks({}, balls={100: None})).empty  # not seen: nothing to score


def test_score_prints_mistakes_and_a_total_per_team(tmp_path, capsys):
    save_clip(clip((1, 1, "home", 1, 0), (1, 2, "away", -20, 0)), tmp_path / "game" / "001")
    save_marks(marks({101: [("home", 320, 240), ("home", 420, 360)], 900: [("home", 1, 1)]}), tmp_path / "marks.json")
    assert main(["score", str(tmp_path / "game"), "--marks", str(tmp_path / "marks.json")]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "possession   1  period 1 11:39  missed HOM (10, 12)  wrong AWY (-20, 0)"
    assert lines[1] == "scored 1 of 2 marked frames"
    assert lines[2] == "HOM: found 1 of 2 players (50%), typically 1.0 ft off; 0 of 1 dots were wrong (0%)"
    assert lines[3] == "AWY: no players marked; 1 of 1 dots were wrong (100%)"


def test_tables_have_their_columns_even_when_nothing_was_scored():
    table, scored = score_marks([clip()], marks({900: [("home", 1, 1)]}))
    assert scored == 0 and isinstance(table, pd.DataFrame) and "result" in table
