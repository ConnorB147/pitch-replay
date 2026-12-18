"""Read the period and game clock off the score graphic, and work out when the clock is running.

The digits are learned from a few labelled frames of the same video (see the calibration file), so no
broadcast images are needed in the project.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ..espn import parse_clock
from .homography import CalibrationError

DARK = 120  # brightness below which a pixel belongs to a digit on the white clock box
DIGIT_WIDTH = 0.72  # widest a digit can be, as a share of the time box's height; every digit is padded to this
MAX_DIFFERENCE = 0.35  # share of a digit's pixels that may disagree with the closest learned one


@dataclass(frozen=True)
class ClockSettings:
    period_box: tuple[int, int, int, int]  # left, top, right, bottom around "2ND", in source pixels
    time_box: tuple[int, int, int, int]  # the same around "11:45", wide enough for five characters
    samples: dict[int, str]  # frame -> what it shows, e.g. "2 11:45"; together they need every digit


def _brightness(image, box):
    """Brightness of the box, blanked from the red shot clock rightwards when that is showing."""
    left, top, right, bottom = box
    crop = image[top:bottom, left:right].astype(int)
    red = crop[:, :, 2] - crop[:, :, :2].max(axis=2) > 50
    brightness = crop.max(axis=2)
    if red.sum(axis=0).max() > 5:
        brightness[:, max(0, np.argmax(red.sum(axis=0) > 5) - 4) :] = 255  # 4 px: its edge is blurred
    return brightness


def _glyphs(brightness):
    """Each character, left to right, as a fixed-size 0-1 picture of its ink; none if the box isn't white.

    Columns whose top row is dark are left out: they are beside the white box, which grows when the shot clock is off.
    """
    beside = np.convolve(brightness[0] < DARK, np.ones(7), "same") > 0  # 3 px more: the box's edge is blurred
    brightness = np.where(beside, 255, brightness)
    if np.percentile(brightness, 60) < 190:
        return []
    ink = np.clip((DARK + 60 - brightness.astype(float)) / 120, 0, 1)
    columns = (ink > 0.5).any(axis=0)
    edges = np.flatnonzero(np.diff(np.r_[0, columns, 0]))
    widest = round(len(ink) * DIGIT_WIDTH)
    spans = []
    for a, b in zip(edges[::2], edges[1::2]):
        if widest < b - a <= 2 * widest:  # two characters touching, as in a tight font: part them at the faintest column
            margin = (b - a) // 4
            cut = a + margin + int(np.argmin(ink[:, a + margin : b - margin].sum(axis=0)))
            spans += [(a, cut), (cut, b)]
        else:
            spans.append((a, b))
    result = []
    for a, b in spans:
        if b - a > widest:
            return []
        glyph = np.zeros((len(ink), widest))
        x = (widest - (b - a)) // 2
        glyph[:, x : x + b - a] = ink[:, a:b]
        result.append(glyph)
    return result


def _shifted(glyph):
    """The glyph and its eight one-pixel shifts, flattened."""
    return [np.roll(glyph, (dy, dx), axis=(0, 1)).ravel() for dy in (-1, 0, 1) for dx in (-1, 0, 1)]


class ClockReader:
    def __init__(self, video: Path, settings: ClockSettings):
        self.settings = settings
        digits, self._periods = [], []
        capture = cv2.VideoCapture(str(video))
        try:
            for frame, shown in settings.samples.items():
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
                ok, image = capture.read()
                period, _, clock = shown.partition(" ")
                glyphs = _glyphs(_brightness(image, settings.time_box)) if ok else []
                if len(glyphs) != len(clock):
                    raise CalibrationError(f"clock sample {frame}: found {len(glyphs)} characters, expected {clock!r}")
                digits += zip(clock, glyphs)
                self._periods.append((int(period), _brightness(image, settings.period_box).astype(float)))
        finally:
            capture.release()
        missing = set("0123456789:.") - {c for c, _ in digits}
        if missing:
            raise CalibrationError(f"clock samples don't show {' '.join(sorted(missing))}")
        self._known = np.array([shifted for _, glyph in digits for shifted in _shifted(glyph)], np.float32)
        self._known_ink = self._known.sum(axis=1)
        self._known_characters = [c for c, _ in digits for _ in range(9)]

    def read(self, image: np.ndarray) -> tuple[int, float] | None:
        """(period, seconds left) from an unstraightened frame, or None when the clock isn't showing."""
        text = ""
        for glyph in _glyphs(_brightness(image, self.settings.time_box)):
            glyph = glyph.ravel().astype(np.float32)
            difference = np.abs(self._known - glyph).sum(axis=1) / (self._known_ink + glyph.sum())
            closest = int(difference.argmin())
            if difference[closest] > MAX_DIFFERENCE:
                return None
            text += self._known_characters[closest]
        try:
            seconds = parse_clock(text)
        except ValueError:
            return None
        period_picture = _brightness(image, self.settings.period_box).astype(float)
        gap, period = min((np.abs(period_picture - known).mean(), p) for p, known in self._periods)
        return (period, seconds) if gap < 40 and seconds <= 720 else None


def scan_clock(video: Path, reader: ClockReader, first: int, stop: int, every: int = 3) -> pd.DataFrame:
    """Readings for frames first..stop, every few frames: frame, period, shown_s. Skips frames with no clock."""
    capture = cv2.VideoCapture(str(video))
    rows = []
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, first)
        for frame in range(first, stop):
            if not capture.grab():
                break
            if (frame - first) % every:
                continue
            reading = reader.read(capture.retrieve()[1])
            if reading is not None:
                rows.append((frame, *reading))
    finally:
        capture.release()
    return pd.DataFrame(rows, columns=["frame", "period", "shown_s"])


def game_clock(readings: pd.DataFrame, first: int, stop: int, fps: float, after_stop_s: float = 1.0) -> pd.DataFrame:
    """One row per frame first..stop: period, clock_s and live.

    clock_s counts smoothly between the seconds shown. live is True while the clock runs and for after_stop_s
    after it stops, so and-ones and buzzer shots are kept.
    """
    frames = np.arange(first, stop)
    period = np.zeros(len(frames), int)
    clock = np.full(len(frames), np.nan)
    live = np.zeros(len(frames), bool)
    ticks = []  # (frame the display changed, period, new value)
    for a, b in zip(readings.itertuples(), readings.iloc[1:].itertuples()):
        elapsed = (b.frame - a.frame) / fps
        # A real tick drops by no more than the time that passed, plus the second the display rounds away.
        if a.period == b.period and 0 < a.shown_s - b.shown_s <= elapsed + 1.1 and elapsed < 3:
            ticks.append((b.frame, b.period, b.shown_s))
    for row in readings.itertuples():
        period[row.frame - first], clock[row.frame - first] = row.period, row.shown_s
    for i, (frame, p, shown) in enumerate(ticks):
        step = 1.0 if shown >= 60 else 0.1
        following = ticks[i + 1][0] if i + 1 < len(ticks) and ticks[i + 1][1] == p else stop
        a, b = frame - first, min(following, frame + round(fps * (step + after_stop_s))) - first
        # The display rounds down, so the clock stood at shown + step when it changed.
        clock[a:b] = np.maximum(shown, shown + step - np.arange(b - a) / fps)
        period[a:b] = p
        live[max(0, a - round(fps * step)) : b] = True
    table = pd.DataFrame({"frame": frames, "period": period, "clock_s": clock, "live": live})
    known = table.clock_s.notna()
    table["clock_s"] = table.clock_s.ffill()
    table.loc[~known, "period"] = np.nan
    table["period"] = table.period.ffill().fillna(0).astype(int)
    return table
