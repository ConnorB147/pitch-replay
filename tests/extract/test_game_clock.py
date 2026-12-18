"""The clock graphic is drawn here with OpenCV's own font, so no broadcast images are needed."""

import cv2
import numpy as np
import pandas as pd
import pytest

from pitch_replay.extract.game_clock import ClockReader, ClockSettings, game_clock
from pitch_replay.extract.homography import CalibrationError

FPS = 30.0
BOXES = {"period_box": (20, 20, 60, 45), "time_box": (70, 20, 170, 45)}


def clock_frame(shown=None, shot_clock=False, pitch=15, thickness=1, box_right=200):
    """A dark picture with a white clock box showing e.g. "2 11:45"."""
    image = np.full((80, 240, 3), 40, np.uint8)
    if shown:
        period, clock = shown.split()
        cv2.rectangle(image, (15, 15), (box_right, 50), (255, 255, 255), -1)
        cv2.putText(image, period, (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        for i, character in enumerate(clock):
            cv2.putText(image, character, (72 + pitch * i, 40), cv2.FONT_HERSHEY_PLAIN, 1.2, (0, 0, 0), thickness)
    if shot_clock:
        cv2.rectangle(image, (150, 15), (200, 50), (0, 0, 220), -1)
    return image


def make_reader(tmp_path, **drawing):
    shown = ["1 12:34", "1 56.7", "2 8:90"]
    path = tmp_path / "clock.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), FPS, (240, 80))
    for text in shown:
        writer.write(clock_frame(text, **drawing))
    writer.release()
    return ClockReader(path, ClockSettings(**BOXES, samples=dict(enumerate(shown))))


@pytest.fixture
def reader(tmp_path):
    return make_reader(tmp_path)


def test_reads_times_it_was_not_shown(reader):
    assert reader.read(clock_frame("2 10:29")) == (2, 629)
    assert reader.read(clock_frame("1 4.8")) == (1, 4.8)


def test_red_shot_clock_is_not_read_as_digits(reader):
    assert reader.read(clock_frame("2 10:29", shot_clock=True)) == (2, 629)


def test_shot_clock_in_white_on_black_beside_the_box_is_not_read(reader):
    image = clock_frame("2 10:29", box_right=150)  # the box grows over it when the shot clock is off
    cv2.putText(image, ":12", (152, 40), cv2.FONT_HERSHEY_PLAIN, 1.2, (255, 255, 255), 1)
    assert reader.read(image) == (2, 629)


def test_touching_digits_are_parted(tmp_path):
    tight = {"pitch": 12, "thickness": 2}  # draws the 3 and 4 of the samples' 12:34 touching
    reader = make_reader(tmp_path, **tight)
    assert reader.read(clock_frame("2 3:48", **tight)) == (2, 228)
    assert reader.read(clock_frame("1 9:34", **tight)) == (1, 574)


def test_no_reading_without_the_graphic(reader):
    assert reader.read(clock_frame()) is None


def test_samples_must_show_every_digit(tmp_path):
    path = tmp_path / "clock.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), FPS, (240, 80))
    writer.write(clock_frame("1 12:34"))
    writer.release()
    with pytest.raises(CalibrationError, match="don't show"):
        ClockReader(path, ClockSettings(**BOXES, samples={0: "1 12:34"}))


def test_live_while_running_and_one_second_after():
    # Stopped at 10:00 for 2 s, runs to 9:57, then stops for 4 s.
    shown = [600] * 60 + [599] * 30 + [598] * 30 + [597] * 120
    readings = pd.DataFrame({"frame": range(240), "period": 2, "shown_s": shown})
    table = game_clock(readings, 0, 240, FPS)
    live = table.frame[table.live]
    assert live.min() == 30  # the second that ended when 9:59 appeared
    assert live.max() == 120 + 60 - 1  # 9:57 lasts up to a second, plus one second after
    assert table.live[30:180].all()
    assert table.clock_s[75] == pytest.approx(599.5)


def test_one_misread_does_not_move_the_clock():
    shown = [600] * 30 + [599] * 30 + [598] * 30 + [597] * 30
    shown[45] = 559
    readings = pd.DataFrame({"frame": range(120), "period": 2, "shown_s": shown})
    assert game_clock(readings, 0, 120, FPS).clock_s.min() >= 596.9
