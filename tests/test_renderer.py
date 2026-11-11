import os
import time

import numpy as np
import pytest

from pitch_replay.renderer import Renderer, RenderOptions
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import Clip, Segment
from test_tracking import meta, rows


def single(observed=True):
    return Clip(meta(), rows([(0, 0, 1, "home", 0, 0, observed, float(observed))]))


def test_shape_and_dtype():
    image = Renderer(synthetic_clip(1)).frame_image(0, RenderOptions(width=640, height=360))
    assert image.shape == (360, 640, 3) and image.dtype == np.uint8
    assert image.flags.c_contiguous


def test_pitch_to_px_centre_and_corners():
    r, opts = Renderer(single()), RenderOptions(width=640, height=360, hud=False)
    assert r.pitch_to_px(0, 0, opts) == pytest.approx((320, 180))
    for x in [-52.5, 52.5]:
        for y in [-34, 34]:
            px, py = r.pitch_to_px(x, y, opts)
            assert 0 < px < 640 and 0 < py < 360
    opts.hud = True
    assert r.pitch_to_px(0, 0, opts)[0] < 320


def test_player_pixel_has_team_colour():
    r, opts = Renderer(single()), RenderOptions(hud=False, labels=False)
    x, y = map(round, r.pitch_to_px(0, 0, opts))
    np.testing.assert_allclose(r.frame_image(0, opts)[y, x].astype(int), [230, 57, 70], atol=12)


def test_unobserved_player_is_fainter():
    r, opts = Renderer(single(False)), RenderOptions(hud=False)
    x, y = map(round, r.pitch_to_px(0, 0, opts))
    assert np.max(np.abs(r.frame_image(0, opts)[y, x].astype(int) - [230, 57, 70])) > 12


def test_empty_frame_renders_pitch_only():
    opts = RenderOptions(width=640, height=360, hud=False)
    np.testing.assert_array_equal(Renderer(single()).frame_image(5, opts),
                                  Renderer(Clip(meta(), rows([]))).frame_image(5, opts))


def test_empty_clip_renders():
    r = Renderer(Clip(meta(), rows([])))
    assert r.frame_image(0, RenderOptions()).shape == (1080, 1920, 3)


def test_no_ball_hud_renders():
    assert Renderer(single()).frame_image(0, RenderOptions()).size > 0


def test_track_at_px_hit_and_miss():
    r, opts = Renderer(single()), RenderOptions()
    assert r.track_at_px(0, *r.pitch_to_px(0, 0, opts), opts) == 1
    assert r.track_at_px(0, 0, 0, opts) is None
    assert r.track_at_px(9, *r.pitch_to_px(0, 0, opts), opts) is None


@pytest.mark.parametrize("role", ["home", "away"])
def test_options_do_not_crash(role):
    c = Clip(meta(segments=[Segment(0, 0, False)]), rows([
        (0, 0, 1, "home", 0, 0, True, 1), (0, 0, 2, "home", 2, 2, True, 1)]))
    r = Renderer(c)
    opts = RenderOptions(labels=True, trails=True, heatmap=role, shape=True,
                         selected_track=1, playback_speed=2)
    assert r.frame_image(0, opts).shape == (1080, 1920, 3)
    assert r.frame_image(1, opts).shape == (1080, 1920, 3)


@pytest.mark.slow
def test_frame_time_budget():
    r, opts = Renderer(synthetic_clip()), RenderOptions()
    r.frame_image(0, opts)
    start = time.perf_counter()
    for f in range(20):
        r.frame_image(f, opts)
    assert (time.perf_counter() - start) / 20 < .025 * (3 if os.environ.get("CI") else 1)
