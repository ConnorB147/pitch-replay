import os
import time

import numpy as np
import pytest

from pitch_replay import stats
from pitch_replay.colours import contrast, delta_e, display_colours
from pitch_replay.renderer import LABELS, Renderer, RenderOptions, clock_text
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import Event, PlayerName
from test_tracking import clip


def capture_text(renderer, monkeypatch):
    texts, original = [], renderer._text

    def record(canvas, text, *args, **kwargs):
        texts.append(text)
        return original(canvas, text, *args, **kwargs)

    monkeypatch.setattr(renderer, "_text", record)
    return texts


def test_court_fits_at_any_size():
    for size in ((1920, 1080), (640, 360), (500, 900)):
        renderer, opts = Renderer(clip()), RenderOptions(*size)
        assert renderer.frame_image(0, opts).shape == (size[1], size[0], 3)
        for x, y in ((-47, -25), (47, 25)):
            column, row = renderer.court_to_px(x, y, opts)
            assert 0 < column < size[0] and 0 < row < size[1]


def solid(renderer, frame, role, x, y):
    """Whether a dot in the team's colour covers a spot on the floor."""
    opts = RenderOptions()
    column, row = map(round, renderer.court_to_px(x, y, opts))
    colour = [int(renderer.colours[role][i : i + 2], 16) for i in (1, 3, 5)]
    return np.abs(renderer.frame_image(frame, opts)[row, column].astype(int) - colour).max() < 12


def test_dots_go_hollow_only_in_gaps_of_a_second_or_more():
    for gap, expected in ((20, True), (25, False)):  # at 25 frames a second
        seen = [(f, 1, "home", 10, 10, not 5 <= f < 5 + gap) for f in range(40)]
        renderer = Renderer(clip(*seen, n=40))
        assert solid(renderer, 0, "home", 10, 10) and solid(renderer, 35, "home", 10, 10)
        assert solid(renderer, 6, "home", 10, 10) == expected


def test_referees_are_not_drawn_and_the_holder_is_marked():
    people = (0, 1, "home", 10, 10), (0, 2, "away", -10, 10), (0, 3, "referee", 0, -10)
    with_ball = Renderer(clip(*people, (0, 0, "ball", 10, 10)))
    assert with_ball.people(0).set_index("track_id").has_ball.to_dict() == {1: True, 2: False}
    without = Renderer(clip(*people[:2]))
    assert not without.people(0).has_ball.any()
    opts = RenderOptions()
    changed = np.any(with_ball.frame_image(0, opts) != without.frame_image(0, opts), axis=2)
    x, _ = with_ball.court_to_px(0, 0, opts)
    assert changed[:, round(x) + 50 :].any() and not changed[:, : round(x) + 50].any()


def test_click_selects_the_player_under_it():
    renderer, opts = Renderer(clip((0, 1, "home", 0, 0), (0, 0, "ball", 1, 0))), RenderOptions()
    assert renderer.track_at_px(0, *renderer.court_to_px(0, 0, opts), opts) == 1
    assert renderer.track_at_px(0, 0, 0, opts) is None


def test_scoreboard_shows_clock_play_floor_and_readable_names(monkeypatch):
    events = [Event(0, "", 10, 8, ("Stephen Curry",), ("LeBron James",)), Event(5, "Curry misses", 10, 8)]
    renderer = Renderer(clip((0, 1, "home", 0, 0), (0, 2, "home", 9, 9), names={1: PlayerName("30", "Stephen Curry")},
                             events=events, period=2))
    texts = capture_text(renderer, monkeypatch)
    renderer.frame_image(0, RenderOptions())
    assert {"2nd  11:40", "10", "8", "Stephen Curry", "LeBron James", "30", "Curry"} <= set(texts)
    texts.clear()
    renderer.frame_image(6, RenderOptions())
    assert "Curry misses" in texts


def test_clock_text_rounds_down_like_the_broadcast():
    assert [clock_text(s) for s in (705.9, 60, 59.99, 27.8, 0)] == ["11:45", "1:00", "59.9", "27.8", "0.0"]


def test_every_option_draws_with_and_without_a_court_in_view():
    for shown in (synthetic_clip(1), clip((0, 1, "home", 0, 0), polygon=None)):
        renderer = Renderer(shown, {role: stats.offence_heatmap([shown], role) for role in stats.TEAMS})
        for labels, heat in zip(LABELS, (None, "home", "away")):
            opts = RenderOptions(640, 360, labels, True, 3.0, heat, True, True, 1)
            assert renderer.frame_image(5, opts).any()


def test_dark_kits_are_readable_and_similar_teams_distinct():
    for home, away in (("#1E2850", "#22264C"), ("#FEFEFE", "#FFFFFF"), ("#FDB927", "#C8385A")):
        colours = display_colours({"home": home, "away": away})
        assert all(contrast(colours[role], court) >= 4.5 for role in stats.TEAMS for court in ("#1B2730", "#24343F"))
        assert delta_e(colours["home"], colours["away"]) >= 25


@pytest.mark.slow
def test_fast_enough_to_play():
    renderer, opts = Renderer(synthetic_clip()), RenderOptions(1600, 900, trails=True, control=True, spacing=True)
    renderer.frame_image(0, opts)
    start = time.perf_counter()
    for frame in range(100, 120):
        renderer.frame_image(frame, opts)
    assert (time.perf_counter() - start) / 20 < 0.06 * (3 if os.environ.get("CI") else 1)
