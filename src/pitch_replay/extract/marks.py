"""Mark where the players and the ball really are in some frames, and score the tracking against that.

Clicks are kept as pixels of the original video, like a calibration's, so the same marks can score every later
extraction of it.
"""

from dataclasses import dataclass, field
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from ..renderer import BALL_COLOUR
from ..shot_check import NEAR_FT
from ..tracking import Clip
from .ball import REACH_FT, reach
from .court_mapping import to_image
from .homography import project
from .video import VideoReader, straighten_points

SCORE_COLUMNS = ["number", "period", "clock_s", "role", "x", "y", "feet", "result"]
BALL_COLUMNS = ["number", "period", "clock_s", "result"]


@dataclass(frozen=True)
class Marks:
    video: str  # file name; frame numbers mean nothing in another video
    size: tuple[int, int]  # width and height of its picture
    frames: dict[int, list[tuple[str, float, float]]]  # video frame -> ("home" or "away", pixel); empty if skipped
    # video frame -> the ball's middle in pixels, or None where it couldn't be seen. Frames marked before balls were
    # are missing.
    balls: dict[int, tuple[float, float] | None] = field(default_factory=dict)


def load_marks(path: Path) -> Marks:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        width, height = map(int, data["size"])
        sides = {"home": "home", "away": "away"}
        frames = {int(f): [(sides[side], float(x), float(y)) for side, x, y in points] for f, points in data["frames"].items()}
        balls = {int(f): None if xy is None else tuple(map(float, xy)) for f, xy in data.get("balls", {}).items()}
        return Marks(str(data["video"]), (width, height), frames, balls)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"Invalid marks file {path}: {exc!r}") from exc


def save_marks(marks: Marks, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Replace the file in one go: it holds an hour of somebody's clicking.
    temporary = path.with_name(path.name + ".partial")
    text = json.dumps({"video": marks.video, "size": marks.size, "frames": marks.frames, "balls": marks.balls})
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _check_video(marks, clip):
    name = Path(clip.meta.source_video or "").name
    if marks.video != name:
        raise ValueError(f"these marks are for the video {marks.video!r}, and the possessions came from {name!r}")


def mark_frames(clips: list[Clip], out: Path, count: int, video: Path | None = None) -> None:
    """Show random frames of a game to click on, until count are marked. Saves after each one, and carries on later.

    The tracking is not shown, so that it can't influence the marks.
    """
    if count < 1:
        raise ValueError("at least one frame has to be marked")
    marks = load_marks(out) if Path(out).exists() else None
    if marks:
        _check_video(marks, clips[0])
    source = video if video is not None else clips[0].meta.source_video
    if source is None or not Path(source).is_file():
        raise ValueError("marking requires the source video; use --video PATH")
    seen = np.concatenate([c.timeline.video_frame[c.timeline.court_to_image.notna()] for c in clips])
    if not len(seen):
        raise ValueError("none of these possessions show the court")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    with VideoReader(Path(source)) as reader:
        size = reader.info.width, reader.info.height
        if reader.info.n_frames <= seen.max() or (marks and marks.size != size):
            raise ValueError("this is not the video the possessions and marks came from")
        marks = marks or Marks(Path(clips[0].meta.source_video or "").name, size, {})
        # Always the same random order, so stopping early or asking for more later still covers the whole game.
        order = [f for f in np.random.default_rng(0).permutation(seen).tolist() if f not in marks.frames]
        queue = [*marks.frames, *order[: max(0, count - len(marks.frames))]]
        names = {side: getattr(clips[0].meta, side).name for side in ("home", "away")}
        colours = {side: getattr(clips[0].meta, side).colour for side in ("home", "away")}
        # Opens on the first frame without the ball, so frames marked before balls were get one too.
        at = min(next((i for i, f in enumerate(queue) if f not in marks.balls), len(queue)), len(queue) - 1)
        shown = None
        pygame.display.init()
        pygame.font.init()
        try:
            # SCALED stretches the picture with the window and still gives clicks in video pixels.
            screen = pygame.display.set_mode(size, pygame.RESIZABLE | pygame.SCALED)
            pygame.display.set_caption("pitch-replay: click every player's feet")
            font = pygame.font.Font(None, 24)
            while at < len(queue):
                if shown != at:
                    picture = pygame.image.frombuffer(reader.read(queue[at]).tobytes(), size, "BGR")
                    points, shown = list(marks.frames.get(queue[at], [])), at
                    if marks.balls.get(queue[at]):
                        points.append(("ball", *marks.balls[queue[at]]))
                screen.blit(picture, (0, 0))
                for side, x, y in points:
                    pygame.draw.circle(screen, "black", (x, y), 7)
                    pygame.draw.circle(screen, colours.get(side, BALL_COLOUR), (x, y), 5)
                    screen.blit(font.render(names.get(side, "ball"), True, "white", "black"), (x + 9, y - 8))
                home, away = (sum(p[0] == side for p in points) for side in ("home", "away"))
                ball = "yes" if any(p[0] == "ball" for p in points) else "not seen"
                screen.blit(font.render(
                    f" {at + 1} of {len(queue)}    left click {names['home']}: {home}    right click {names['away']}: {away}"
                    f"    middle click or B ball: {ball}    Backspace undo, or previous frame    Enter save and next"
                    "    Esc quit ", True, "white", "black",
                ), (0, 0))
                pygame.display.flip()
                event = pygame.event.wait()
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    break
                if event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):
                    points.append(("home" if event.button == 1 else "away", *event.pos))
                elif (event.type == pygame.MOUSEBUTTONDOWN and event.button == 2) or (
                    event.type == pygame.KEYDOWN and event.key == pygame.K_b  # for touchpads without a middle button
                ):
                    where = event.pos if event.type == pygame.MOUSEBUTTONDOWN else pygame.mouse.get_pos()
                    points = [p for p in points if p[0] != "ball"] + [("ball", *where)]
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_BACKSPACE:
                    if points:
                        points.pop()
                    else:
                        at = max(0, at - 1)
                elif event.type == pygame.KEYDOWN and event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    marks.frames[queue[at]] = [p for p in points if p[0] != "ball"]
                    marks.balls[queue[at]] = next((tuple(p[1:]) for p in points if p[0] == "ball"), None)
                    save_marks(marks, out)
                    at += 1
        finally:
            pygame.quit()


def score_marks(clips: list[Clip], marks: Marks) -> tuple[pd.DataFrame, int]:
    """Compare the dots with the marks. Returns a table and the number of frames that could be scored.

    The table has a row for every marked player, "found" if a dot of their team is within NEAR_FT and else "missed",
    and for every dot without a player, "wrong". Feet is how far off the dot is. Dots outside the picture are left out,
    as are skipped frames, frames in no clip, and frames whose court wasn't found.
    """
    _check_video(marks, clips[0])
    rows, scored = [], 0
    for clip in clips:
        video_frames = clip.timeline.video_frame
        for frame in video_frames.index[video_frames.isin(marks.frames.keys())]:
            points, court = marks.frames[video_frames[frame]], clip.timeline.court_to_image[frame]
            if not points or court is None:
                continue
            scored += 1
            court = np.reshape(court, (3, 3))
            sides, pixels = np.array([p[0] for p in points]), [p[1:] for p in points]
            marked = project(np.linalg.inv(court), straighten_points(pixels, *marks.size, clip.meta.lens_k))
            now = clip.at(frame)
            for side in ("home", "away"):
                real, dots = marked[sides == side], now.loc[now.role.eq(side), ["x", "y"]].to_numpy(float)
                feet = np.linalg.norm(real[:, None] - dots[None], axis=2)
                pairs = {i: j for i, j in zip(*linear_sum_assignment(np.where(feet <= NEAR_FT, feet, 1000)))
                         if feet[i, j] <= NEAR_FT}
                spot = clip.meta.number, clip.meta.period, clip.timeline.clock_s[frame], side
                for i, xy in enumerate(real):
                    found = (feet[i, pairs[i]], "found") if i in pairs else (np.nan, "missed")
                    rows.append((*spot, *xy, *found))
                at, depth = to_image(court, dots)
                in_picture = (depth > 0) & (at >= 0).all(axis=1) & (at < marks.size).all(axis=1)
                for j in set(np.flatnonzero(in_picture)) - set(pairs.values()):
                    rows.append((*spot, *dots[j], np.nan, "wrong"))
    return pd.DataFrame(rows, columns=SCORE_COLUMNS), scored


def score_balls(clips: list[Clip], marks: Marks) -> pd.DataFrame:
    """Compare the drawn ball with the marked one, in frames where it could be seen.

    The ball is drawn at its holder's feet, so it counts as "found" when the marked ball is within that player's reach,
    and "wrong" when it isn't. Without a drawn ball it is "missed" when the marked ball is within reach of a player of
    either team, and "in the air" otherwise, where leaving it out is right.
    """
    _check_video(marks, clips[0])
    rows = []
    for clip in clips:
        video_frames = clip.timeline.video_frame
        for frame in video_frames.index[video_frames.isin(marks.balls.keys())]:
            pixel, court = marks.balls[video_frames[frame]], clip.timeline.court_to_image[frame]
            if pixel is None or court is None:
                continue
            ball = straighten_points([pixel], *marks.size, clip.meta.lens_k)
            now = clip.at(frame)
            drawn = now.loc[now.role.eq("ball"), ["x", "y"]].to_numpy(float)
            people = now.loc[now.role.isin(["home", "away"]), ["x", "y"]].to_numpy(float)
            near = drawn if len(drawn) else people
            held = len(near) and reach(np.reshape(court, (3, 3)), near, ball)[0].min() < REACH_FT
            result = ("found" if held else "wrong") if len(drawn) else ("missed" if held else "in the air")
            rows.append((clip.meta.number, clip.meta.period, clip.timeline.clock_s[frame], result))
    return pd.DataFrame(rows, columns=BALL_COLUMNS)
