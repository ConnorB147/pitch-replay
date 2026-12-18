import json

import cv2
import numpy as np
import pytest
from pitch_replay.court_model import court_lines, landmarks
from pitch_replay.extract.court_mapping import (
    CourtMapper,
    is_wide_view,
    load_calibration,
    snap_to_lines,
    to_image,
)
from pitch_replay.extract.homography import CalibrationError
from pitch_replay.extract.video import VideoReader, straighten_points

WIDTH, HEIGHT = 1280, 720
CLICKS = ["left_corner_far", "left_lane_baseline_far", "left_lane_baseline_near", "left_lane_free_throw_far",
          "left_lane_free_throw_near", "left_coach_mark_far", "halfway_far"]


def camera(aim_x, zoom=1300.0):
    """Court feet -> pixels for a camera 90 ft behind the near sideline and 40 ft up, aimed along the floor."""
    eye, target = np.array([0, 115.0, 40.0]), np.array([aim_x, 0, 0.0])
    ahead = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross([0, 0, 1.0], ahead)  # court axes are left-handed: y points at the camera, z up
    right /= np.linalg.norm(right)
    view = np.vstack((right, np.cross(right, ahead), ahead))
    K = np.array([[zoom, 0, WIDTH / 2], [0, zoom, HEIGHT / 2], [0, 0, 1]])
    P = K @ np.column_stack((view[:, 0], view[:, 1], -view @ eye))
    return P / P[2, 2]


def picture(P):
    """A light floor with random paint blotches for features, and dark court lines."""
    rng = np.random.default_rng(0)
    image = np.full((HEIGHT, WIDTH, 3), 190, np.uint8)
    for x, y, shade in zip(rng.uniform(-60, 60, 900), rng.uniform(-60, 35, 900), rng.integers(150, 235, 900)):
        corners = np.array([(x, y), (x + 2, y), (x + 2.5, y + 2), (x - 0.5, y + 1.5)])
        cv2.fillConvexPoly(image, to_image(P, corners)[0].round().astype(int), [int(shade)] * 3, cv2.LINE_AA)
    for line in court_lines():
        cv2.polylines(image, [to_image(P, line)[0].round().astype(int)], False, (40, 20, 20), 3, cv2.LINE_AA)
    return image


def worst_visible_error_ft(P, truth):
    court = np.array([(x, y) for x in range(-45, 46, 5) for y in range(-25, 26, 5)], float)
    pixels, _ = to_image(truth, court)
    seen = (pixels > 0).all(axis=1) & (pixels < [WIDTH, HEIGHT]).all(axis=1)
    return np.linalg.norm(to_image(np.linalg.inv(P), pixels[seen])[0] - court[seen], axis=1).max()


def test_snap_to_lines_fixes_a_shifted_mapping():
    truth = camera(-25)
    shifted = np.array([[1, 0, 6], [0, 1, -5], [0, 0, 1.0]]) @ truth
    assert worst_visible_error_ft(shifted, truth) > 0.5
    P, share = snap_to_lines(picture(truth), shifted)
    assert share > 0.9
    assert worst_visible_error_ft(P, truth) < 0.25


def test_snap_to_lines_finds_lines_lighter_than_the_floor():
    truth = camera(-25)
    shifted = np.array([[1, 0, 6], [0, 1, -5], [0, 0, 1.0]]) @ truth
    P, share = snap_to_lines(255 - picture(truth), shifted, light=True)
    assert share > 0.9
    assert worst_visible_error_ft(P, truth) < 0.25


def test_snap_to_lines_gives_up_when_the_court_is_out_of_view():
    off_screen = np.array([[1, 0, 9000], [0, 1, 0], [0, 0, 1.0]]) @ camera(-25)
    assert snap_to_lines(picture(camera(-25)), off_screen)[1] == 0


def test_is_wide_view_accepts_real_cameras_and_rejects_squashed_courts():
    for aim_x, zoom in ((-25, 1300), (0, 1000), (30, 1800)):
        assert is_wide_view(camera(aim_x, zoom), WIDTH, HEIGHT)
    squash = np.array([[0.02, 0, 600], [0, 1, 0], [0, 0, 1.0]])
    mirror = np.array([[-1, 0, WIDTH], [0, 1, 0], [0, 0, 1.0]])
    assert not is_wide_view(squash @ camera(0), WIDTH, HEIGHT)
    assert not is_wide_view(mirror @ camera(0), WIDTH, HEIGHT)


def test_straighten_points_inverts_the_frame_straightening(tmp_path):
    path = tmp_path / "dot.avi"
    source = (1100.0, 150.0)
    image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    cv2.circle(image, (1100, 150), 6, (255, 255, 255), -1)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (WIDTH, HEIGHT))
    writer.write(image)
    writer.release()
    with VideoReader(path, lens_k=0.042) as reader:
        ys, xs = np.nonzero(reader.read(0)[:, :, 0] > 128)
    np.testing.assert_allclose(straighten_points([source], WIDTH, HEIGHT, 0.042)[0], (xs.mean(), ys.mean()), atol=0.5)


@pytest.fixture
def broadcast(tmp_path):
    """Left end (clicked), a midcourt view (derived), a new view to locate, and a close-up with no court."""
    views = [camera(-25), camera(-8), camera(-14, 1500)]
    path = tmp_path / "game.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (WIDTH, HEIGHT))
    for P in views:
        writer.write(picture(P))
    writer.write(np.random.default_rng(1).integers(0, 255, (HEIGHT, WIDTH, 3), np.uint8))
    writer.release()
    table = landmarks()
    clicked = {"0": {n: to_image(views[0], [table[n]])[0][0].tolist() for n in CLICKS}}
    calibration = {"n_frames": 4, "lens_k": 0, "graphics": [], "clicked": clicked, "derived": [1],
                   "clock": {"period_box": [0, 0, 1, 1], "time_box": [0, 0, 1, 1], "samples": {}},
                   "uniforms": {role: ["#FFFFFF", "#000000"] for role in ("home", "away", "referee")},
                   "colours": {"home": "#FFFFFF", "away": "#000000"}, "espn_event": "1", "attacks_left_first": "home"}
    return path, views, calibration


def load(tmp_path, data):
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(data))
    return load_calibration(path)


def test_mapper_locates_an_unclicked_view_and_rejects_a_close_up(broadcast, tmp_path):
    path, views, data = broadcast
    mapper = CourtMapper(path, load(tmp_path, data))
    with VideoReader(path) as reader:
        assert worst_visible_error_ft(mapper.locate(reader.read(2)), views[2]) < 0.4
        assert mapper.locate(reader.read(3)) is None


def test_calibration_for_another_video_or_with_bad_landmarks_is_refused(broadcast, tmp_path):
    path, _, data = broadcast
    with pytest.raises(CalibrationError, match="4 frames|99 frames"):
        CourtMapper(path, load(tmp_path, {**data, "n_frames": 99}))
    assert load(tmp_path, {**data, "lines": "light"}).light_lines and not load(tmp_path, data).light_lines
    with pytest.raises(CalibrationError, match="bright"):
        load(tmp_path, {**data, "lines": "bright"})
    with pytest.raises(CalibrationError, match="penalty_spot"):
        load(tmp_path, {**data, "clicked": {"0": {"penalty_spot": [1, 2]}}})
