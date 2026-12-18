"""Find the court in any wide frame by matching it to a few reference frames.

A broadcast's main camera stays in one place, so every wide shot of a game shows the same scene from a
different angle and zoom. A person clicks landmarks on one frame of each end. The other references are worked
out from those, and every other frame is matched to a reference and snapped onto the painted lines.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from ..court_model import court_lines, landmarks
from .game_clock import ClockSettings
from .homography import CalibrationError, fit_homography
from .video import VideoReader, straighten_points

MIN_MATCHES = 20  # features agreeing on one camera move; close-ups and replays fall below this
MIN_LINE_SHARE = 0.3  # share of the visible court lines that must sit on a dark painted line
LINE_DARKNESS = 22  # how much darker than the floor (0-255) a painted line is
FOLLOW_FRAMES = 15  # frames to follow the camera before matching a reference again, which is ten times slower


@dataclass(frozen=True)
class GameCalibration:
    n_frames: int  # of the video the frame numbers refer to
    lens_k: float  # lens curvature, see VideoReader
    graphics: list[tuple[int, int, int, int]]  # score graphic, network logo: (left, top, right, bottom) to ignore
    clicked: dict[int, dict[str, tuple[float, float]]]  # frame -> landmark -> source pixel
    derived: list[int]  # frames worked out from earlier references, in this order
    clock: ClockSettings
    uniforms: dict[str, tuple[str, str]]  # "home", "away", "referee" -> jersey and shorts colour in this video
    colours: dict[str, str]  # "home", "away" -> colour to draw the team in
    espn_event: str  # ESPN's id for the game
    attacks_left_first: str  # team shooting at the left-hand basket in the first half, "home" or "away"
    light_lines: bool = False  # painted lines lighter than the floor, e.g. white on a gold floor
    # ESPN types in a play this long after it happened, unless the play stopped the clock. Measured on the 2nd quarter
    # of the 2016 Finals' Game 7: from then on the ball was with the other team.
    log_delay_s: float = 2.5


def load_calibration(path: Path) -> GameCalibration:
    """Read a game's calibration file, rejecting unknown landmarks."""
    try:
        data = json.loads(Path(path).read_text())
        clicked = {int(f): {n: tuple(map(float, p)) for n, p in pts.items()} for f, pts in data["clicked"].items()}
        calibration = GameCalibration(
            int(data["n_frames"]), float(data["lens_k"]), [tuple(map(int, box)) for box in data["graphics"]], clicked,
            [int(f) for f in data["derived"]],
            ClockSettings(
                tuple(map(int, data["clock"]["period_box"])), tuple(map(int, data["clock"]["time_box"])),
                {int(f): str(shown) for f, shown in data["clock"]["samples"].items()},
            ),
            {role: tuple(data["uniforms"][role]) for role in ("home", "away", "referee")},
            {side: str(data["colours"][side]) for side in ("home", "away")},
            str(int(data["espn_event"])), {"home": "home", "away": "away"}[data["attacks_left_first"]],
            {"dark": False, "light": True}[data.get("lines", "dark")],
            float(data.get("log_delay_s", GameCalibration.log_delay_s)),
        )
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise CalibrationError(f"Invalid calibration {path}: {exc!r}") from exc
    unknown = {name for points in clicked.values() for name in points} - landmarks().keys()
    if unknown or not clicked:
        raise CalibrationError(f"Invalid calibration {path}: unknown landmarks {sorted(unknown)}")
    return calibration


def _line_samples(spacing=0.5):
    """Points every half foot along each painted line, and a second point just past each for its direction."""
    points, ahead = [], []
    for line in court_lines():
        for a, b in zip(line, line[1:]):
            length = np.linalg.norm(b - a)
            t = np.arange(0, length, spacing)[:, None] / length
            points.append(a + (b - a) * t)
            ahead.append(points[-1] + (b - a) / length * 0.1)
    return np.vstack(points), np.vstack(ahead)


_SAMPLES, _AHEAD = _line_samples()


def to_image(court_to_image, court_pts):
    """Court feet -> pixels, and depth (negative means behind the camera)."""
    q = np.column_stack((court_pts, np.ones(len(court_pts)))) @ court_to_image.T
    return q[:, :2] / q[:, 2:], q[:, 2]


def snap_to_lines(image, court_to_image, reach=(12, 8, 6, 5, 5), ignore=None, light=False):
    """Nudge a nearly right mapping onto the painted lines.

    Returns the mapping and the share of visible line samples that found a painted line within the last reach (px).
    """
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # How much darker (or, for light lines, lighter) each pixel is than the floor around it.
    style = cv2.MORPH_TOPHAT if light else cv2.MORPH_BLACKHAT
    dark = cv2.morphologyEx(grey, style, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    if ignore is not None:
        dark[ignore == 0] = 0
    dark = cv2.GaussianBlur(dark, (0, 0), 1).astype(np.float32)
    height, width = dark.shape
    P = court_to_image / court_to_image[2, 2]
    share = 0.0
    for r in reach:
        xy, depth = to_image(P, _SAMPLES)
        direction = to_image(P, _AHEAD)[0] - xy
        length = np.linalg.norm(direction, axis=1)
        seen = (depth > 0) & (length > 1e-6) & (xy > r).all(axis=1) & (xy < [width - r - 1, height - r - 1]).all(axis=1)
        if ignore is not None:
            seen[seen] = ignore[xy[seen, 1].astype(int), xy[seen, 0].astype(int)] > 0
        if seen.sum() < 60:
            return P, 0.0
        normal = np.column_stack((-direction[seen, 1], direction[seen, 0])) / length[seen, None]
        offsets = np.arange(-r, r + 1, dtype=np.float32)
        across = xy[seen][:, None] + normal[:, None] * offsets[:, None]
        profile = cv2.remap(dark, across.astype(np.float32), None, cv2.INTER_LINEAR)
        found = profile.max(axis=1) > LINE_DARKNESS
        if found.sum() < 60:  # 30 ft of line
            return P, 0.0
        share = float(found.mean())
        gap = offsets[profile.argmax(axis=1)][found]
        n, at, z = normal[found], xy[seen][found], depth[seen][found, None]
        court = np.column_stack((_SAMPLES[seen][found], np.ones(found.sum())))
        # One weighted least-squares step on the 8 free entries of P, moving each sample along its normal.
        J = np.hstack((n[:, :1] * court / z, n[:, 1:] * court / z, -(n * at).sum(1, keepdims=True) * court[:, :2] / z))
        size = np.linalg.norm(J, axis=0) + 1e-12
        J /= size
        weighted = J / (1 + (gap / max(2, r / 4)) ** 2)[:, None]
        step = np.linalg.solve(weighted.T @ J + 1e-4 * np.eye(8), weighted.T @ gap) / size
        P = P + np.append(step, 0).reshape(3, 3)
    return P, share


def is_wide_view(court_to_image, width: int, height: int) -> bool:
    """Whether a real main camera could produce this mapping. Chance matches squash the court into a sliver."""
    x, y = np.meshgrid(np.arange(-45, 46, 5.0), np.arange(-25, 26, 5.0))
    floor = np.column_stack((x.ravel(), y.ravel()))
    at, depth = to_image(court_to_image, floor)
    seen = (depth > 0) & (at > 0).all(axis=1) & (at < [width, height]).all(axis=1)
    if seen.sum() < 20:  # 500 square feet of floor
        return False
    right = (to_image(court_to_image, floor + [0.1, 0])[0] - at)[seen] * 10  # pixels per foot
    near = (to_image(court_to_image, floor + [0, 0.1])[0] - at)[seen] * 10
    # The camera sits beside the court, so +x is always rightwards and +y downwards in the picture.
    per_foot = width / 1280
    return bool(
        (right[:, 0] > 0).all() and (near[:, 1] > 0).all()
        and 8 < np.median(right[:, 0]) / per_foot < 60 and 2 < np.median(near[:, 1]) / per_foot < 30
    )


class CourtMapper:
    def __init__(self, video: Path, calibration: GameCalibration):
        self.calibration = calibration
        self._sift = cv2.SIFT_create(6000)
        self._references = {}  # frame -> (keypoint pixels, descriptors, court_to_image)
        self._latest = None
        self._previous = None  # (small grey frame, court_to_image, frames since a full match)
        with VideoReader(video, lens_k=calibration.lens_k) as reader:
            info = reader.info
            if info.n_frames != calibration.n_frames:
                raise CalibrationError(
                    f"calibration is for a video with {calibration.n_frames} frames, this one has {info.n_frames}"
                )
            self._mask = self._feature_mask(info.width, info.height)
            table = landmarks()
            for frame, points in calibration.clicked.items():
                pixels = straighten_points(list(points.values()), info.width, info.height, calibration.lens_k)
                H = fit_homography(pixels, [table[n] for n in points]).H
                image = reader.read(frame)
                P, share = snap_to_lines(image, np.linalg.inv(H), (6, 5, 5, 5), self._mask, calibration.light_lines)
                if share < MIN_LINE_SHARE:
                    raise CalibrationError(f"frame {frame}: the clicked points don't line up with the court lines")
                self._references[frame] = (*self._features(image), P)
            for frame in calibration.derived:
                image = reader.read(frame)
                features = self._features(image)
                P = self._match(image, features, (16, 10, 8, 6, 5, 5, 5))
                if P is None:
                    raise CalibrationError(f"frame {frame}: can't be matched to an earlier reference")
                self._references[frame] = (*features, P)

    def _feature_mask(self, width, height):
        """Everywhere except the empty edge that straightening leaves and on-screen graphics.

        Graphics never move, so left in they match perfectly between any two shots, even a close-up.
        """
        white = np.full((height, width), 255, np.uint8)
        for left, top, right, bottom in self.calibration.graphics:
            white[top:bottom, left:right] = 0
        margin = round(width / 2 * max(0, self.calibration.lens_k)) + 12
        white[:margin], white[-margin:], white[:, :margin], white[:, -margin:] = 0, 0, 0, 0
        return white

    def _features(self, image):
        keypoints, descriptors = self._sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), self._mask)
        return np.float32([k.pt for k in keypoints]).reshape(-1, 2), descriptors

    def _camera_move(self, reference, features):
        """Reference pixels -> these pixels, and how many features agree."""
        (points, descriptors, _), (new_points, new_descriptors) = reference, features
        if new_descriptors is None or len(new_descriptors) < 2:
            return None, 0
        pairs = cv2.BFMatcher().knnMatch(descriptors, new_descriptors, k=2)
        good = [a for a, b in pairs if a.distance < 0.75 * b.distance]
        if len(good) < MIN_MATCHES:
            return None, 0
        source = points[[m.queryIdx for m in good]]
        target = new_points[[m.trainIdx for m in good]]
        move, inliers = cv2.findHomography(source, target, cv2.USAC_MAGSAC, 3)
        return move, 0 if move is None else int(inliers.sum())

    def _match(self, image, features, reach):
        # The camera rarely jumps, so the last reference that worked nearly always works again.
        order = sorted(self._references, key=lambda f: f != self._latest)
        best, best_count = None, MIN_MATCHES - 1
        for frame in order:
            move, count = self._camera_move(self._references[frame], features)
            if count > best_count:
                best, best_count, self._latest = move @ self._references[frame][2], count, frame
            if frame == order[0] and best_count >= 3 * MIN_MATCHES:
                break
        if best is None:
            return None
        P, share = snap_to_lines(image, best, reach, self._mask, self.calibration.light_lines)
        height, width = image.shape[:2]
        return P if share >= MIN_LINE_SHARE and is_wide_view(P, width, height) else None

    def _follow(self, small):
        """The previous frame's mapping moved by the camera motion since, or None after a cut."""
        previous, P, _ = self._previous
        points = cv2.goodFeaturesToTrack(previous, 400, 0.01, 8, mask=cv2.resize(self._mask, previous.shape[::-1]))
        if points is None or len(points) < MIN_MATCHES:
            return None
        moved, ok, _ = cv2.calcOpticalFlowPyrLK(previous, small, points, None, winSize=(21, 21), maxLevel=3)
        ok = ok.ravel() > 0
        if ok.sum() < MIN_MATCHES:
            return None
        move, inliers = cv2.findHomography(points[ok] * 2, moved[ok] * 2, cv2.USAC_MAGSAC, 3)
        # Players move on their own, but after a cut hardly any points agree.
        return move @ P if move is not None and inliers.sum() > len(points) / 2 else None

    def locate(self, image: np.ndarray) -> np.ndarray | None:
        """Court feet -> pixels for a straightened frame, or None if it isn't a wide shot of the court.

        Fastest on consecutive frames, where it only has to follow the camera.
        """
        height, width = image.shape[:2]
        small = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (width // 2, height // 2), interpolation=cv2.INTER_AREA)
        P, since_match = None, 0
        if self._previous is not None and self._previous[2] < FOLLOW_FRAMES:
            followed = self._follow(small)
            if followed is not None:
                snapped, share = snap_to_lines(image, followed, (5, 4, 4), self._mask, self.calibration.light_lines)
                if share >= MIN_LINE_SHARE and is_wide_view(snapped, width, height):
                    P, since_match = snapped, self._previous[2] + 1
        if P is None:
            P = self._match(image, self._features(image), (12, 8, 6, 5, 5))
        self._previous = None if P is None else (small, P, since_match)
        return P


def draw_court(image: np.ndarray, court_to_image: np.ndarray) -> np.ndarray:
    """A copy of the frame with every court line drawn where the mapping puts it."""
    image = image.copy()
    for line in court_lines():
        dense = np.vstack([np.linspace(a, b, 20) for a, b in zip(line, line[1:])])
        xy, depth = to_image(court_to_image, dense)
        # Keep far-off points inside OpenCV's integer range.
        visible = (depth > 0) & (np.abs(xy) < 10_000).all(axis=1)
        for i in np.flatnonzero(visible[:-1] & visible[1:]):
            a, b = (np.round(xy[[i, i + 1]] * 8)).astype(int).tolist()
            cv2.line(image, a, b, (255, 0, 255), 1, cv2.LINE_AA, 3)
    return image


def render_court_check(video: Path, calibration: GameCalibration, out: Path, start_s: float, end_s: float | None):
    """Save the clip with the court drawn over it. Returns (frames matched, frames)."""
    mapper = CourtMapper(video, calibration)
    matched = 0
    with VideoReader(video, start_s, end_s, calibration.lens_k) as reader:
        info = reader.info
        if not info.n_frames:
            raise ValueError("nothing to render")
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        writer = imageio_ffmpeg.write_frames(
            str(out), (info.width, info.height), pix_fmt_in="bgr24", fps=info.fps, macro_block_size=8
        )
        writer.send(None)
        try:
            for _, image in reader:
                P = mapper.locate(image)
                matched += P is not None
                if P is None:
                    cv2.putText(image, "no court match", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                writer.send(image if P is None else draw_court(image, P))
        finally:
            writer.close()
    return matched, info.n_frames
