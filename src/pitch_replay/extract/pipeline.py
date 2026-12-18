"""Turn a broadcast video into one clip folder per possession."""

from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..court_model import LENGTH, WIDTH
from ..espn import Game, Possession, get_game, possessions
from ..tracking import Clip, ClipMeta, Event, TeamMeta, save_clip
from .ball import find_holder
from .court_mapping import GameCalibration
from .detect import RFDetrDetector
from .game_clock import ClockReader, game_clock, scan_clock
from .homography import visible_polygon
from .observe import observe
from .players import track_players
from .uniforms import name_tracks
from .video import VideoReader

MIN_VIEW_S = 1.0  # a possession needs this much of the wide camera to be worth a file
BRIDGE_S = 0.5  # tracks carry on across losing the court for up to this long, e.g. a blurred fast break
BALL_TRACK = 0  # track_id of the ball; people count from 1
# The defence only gets the ball this close to the end, by a steal or a rebound. In the Game 7 test, three quarters of
# the balls drawn on the defence were earlier: a ball against a close defender's body.
DEFENCE_BALL_S = 2.0


@dataclass(frozen=True)
class ExtractSettings:
    cache: Path
    periods: tuple[int, ...] = ()  # empty means the whole game
    until_s: float = 0.0  # stop each period once this much is left on the clock
    ball_confidence: float = 0.06  # see ball.find_holder; best of 0.12, 0.08 and 0.06 against the Game 7 ball marks
    device: str = "auto"


def _shown(seconds):
    """What the clock graphic reads: whole seconds, then tenths in the last minute. It always rounds down."""
    seconds = np.asarray(seconds, float)
    return np.where(seconds >= 60, np.floor(seconds), np.floor(seconds * 10 + 1e-3) / 10)


def _stretches(frames):
    """A number for each frame that goes up wherever the footage or the clock was interrupted."""
    return np.cumsum(np.r_[0, np.diff(frames) > 1]) if len(frames) else np.empty(0, int)


def _moment(seconds, stretch, clock_s, late):
    """Rows between which a play logged at clock_s happened: the first, and one past the last."""
    during = np.flatnonzero(_shown(seconds) == _shown(clock_s))  # ESPN logs what the graphic reads
    if not len(during):
        passed = int((seconds > clock_s).sum())
        return passed, passed
    end = int(during[stretch[during] == stretch[during[0]]][-1]) + 1
    if end < len(seconds) and stretch[end] == stretch[end - 1]:  # the clock kept running
        end = max(end - late, int(np.searchsorted(stretch, stretch[end - 1])))
        return end, end
    return int(during[0]), end


def possession_frames(clock: pd.DataFrame, plays: list[Possession], late: int) -> dict[int, np.ndarray]:
    """Video frames of each possession, by its number. A possession the broadcast skipped gets none.

    Every live frame goes to the possession under way at that moment. When the clock stops on the second a
    possession ended, the frames after the stoppage belong to the next one. late is ESPN's delay in frames.
    """
    result = {}
    live = clock[clock.live]
    for period in {p.period for p in plays}:
        rows = live[live.period == period]
        frames, seconds = rows.frame.to_numpy(), rows.clock_s.to_numpy()
        stretch = _stretches(frames)
        start = 0
        for possession in (p for p in plays if p.period == period):
            stop = start + _moment(seconds[start:], stretch[start:], possession.end_s, late)[1]
            result[possession.number] = frames[start:stop]
            start = stop
    return result


def _segments(frames, gap):
    """(first, last) of each run of frame numbers with no jump longer than gap."""
    breaks = np.flatnonzero(np.diff(frames) > gap)
    return list(zip(frames[np.r_[0, breaks + 1]].tolist(), frames[np.r_[breaks, len(frames) - 1]].tolist()))


def _events(possession, game, before, seconds, stretch, late):
    """The score and floor at the start, then each play at the frame it happened, given ESPN's delay in frames."""

    def event(frame, play, text):
        fives = [
            tuple(sorted(game.players[i].name for i in play.on_floor if game.players[i].side == side))
            for side in ("home", "away")
        ]
        return Event(frame, text, play.home_score, play.away_score, *fives)

    events = [event(0, before, "")]
    for play in possession.plays:
        frame = min(_moment(seconds, stretch, play.clock_s, late)[0], len(seconds) - 1)
        events.append(event(max(frame, events[-1].frame), play, play.text))
    return events


def _can_hold(players, offence, frames, fps):
    """The rows of players who could have the ball: the offence's, and everyone's in the possession's last seconds."""
    end = frames[-min(len(frames), round(DEFENCE_BALL_S * fps))]
    return players[players.role.eq(offence) | players.frame.ge(end)]


def _ball_rows(holder, players):
    """The ball, at the spot of the player who has it."""
    held = players.merge(holder.rename("track_id").rename_axis("frame").reset_index(), on=["frame", "track_id"])
    return held.assign(track_id=BALL_TRACK, role="ball", observed=True)


def attacked_side(calibration: GameCalibration, offence: str, period: int) -> str:
    """The side of the picture a team shoots at. Teams change ends at half time and stay there in overtime."""
    first_half = period <= 2
    return "left" if (offence == calibration.attacks_left_first) == first_half else "right"


def extract(
    video: Path, calibration: GameCalibration, out: Path, settings: ExtractSettings,
    progress: Callable[[str, int, int], None] = lambda stage, done, total: None,
) -> tuple[list[Path], list[Possession]]:
    """Save every possession the wide camera showed. Returns their folders, and the possessions it missed."""
    settings.cache.mkdir(parents=True, exist_ok=True)
    game = get_game(calibration.espn_event, settings.cache)
    with VideoReader(video) as reader:
        info = reader.info
    clock = _cached_clock(video, calibration, info.fps, settings.cache)
    every = possessions(game)
    chosen = [
        p for p in every
        if (not settings.periods or p.period in settings.periods) and p.start_s > settings.until_s
    ]
    late = round(calibration.log_delay_s * info.fps)
    frames = {n: f for n, f in possession_frames(clock, every, late).items() if n in {p.number for p in chosen}}
    live = np.sort(np.concatenate([*frames.values(), np.empty(0, int)])).astype(int)
    if not len(live):
        raise ValueError("the game clock was never seen running in that part of the video")
    mappings, boxes = observe(
        video, calibration, live, RFDetrDetector(device=settings.device), settings.cache,
        lambda done, total: progress("video", done, total),
    )
    seconds = clock.set_index("frame").clock_s
    teams = {side: TeamMeta(game.teams[side], calibration.colours[side]) for side in ("home", "away")}
    boxes_by_possession = _split(boxes, frames)
    folders, missed, plays = [], [], game.plays
    for i, possession in enumerate(chosen):
        mine = frames[possession.number]
        seen = np.array([f for f in mine if f in mappings], int)
        if len(seen) < MIN_VIEW_S * info.fps:
            missed.append(possession)
            continue
        own_boxes = boxes_by_possession[possession.number]
        players = track_players(
            own_boxes, mappings, _segments(seen, BRIDGE_S * info.fps), info.fps, calibration.uniforms, info.height
        )
        on_floor = [game.players[i] for i in set().union(*(play.on_floor for play in possession.plays))]
        players, names = name_tracks(players, own_boxes, on_floor, info.fps)
        attacks = attacked_side(calibration, possession.offence, possession.period)
        holder = find_holder(
            own_boxes, _can_hold(players, possession.offence, mine, info.fps), mappings, calibration.graphics, info.fps,
            settings.ball_confidence,
        )
        rows = pd.concat([players, _ball_rows(holder, players)])
        # Frames without a court in between two sightings have positions too, but only live frames are kept.
        rows = rows[rows.frame.isin(mine)].copy()
        rows["frame"] = np.searchsorted(mine, rows.frame)
        polygons = [
            visible_polygon(np.linalg.inv(mappings[f]), info.width, info.height, LENGTH, WIDTH) if f in mappings else None
            for f in mine
        ]
        timeline = pd.DataFrame({
            "frame": np.arange(len(mine)), "video_frame": mine, "clock_s": seconds.reindex(mine).to_numpy(),
            "polygon": [None if p is None else p.ravel().tolist() for p in polygons],
            "court_to_image": [mappings[f].ravel().tolist() if f in mappings else None for f in mine],
        })
        first = plays.index(possession.plays[0])
        events = _events(
            possession, game, plays[max(0, first - 1)], timeline.clock_s.to_numpy(), _stretches(mine), late
        )
        meta = ClipMeta(
            info.fps, teams["home"], teams["away"], f"ESPN game {calibration.espn_event}", possession.number,
            possession.period, possession.offence, attacks, events, names, str(Path(video).resolve()), calibration.lens_k,
        )
        start = int(possession.start_s)
        folder = Path(out) / (
            f"{possession.number:03d}_q{possession.period}_{start // 60:02d}{start % 60:02d}_"
            f"{game.teams[possession.offence].lower()}"
        )
        save_clip(Clip(meta, rows, timeline), folder)
        folders.append(folder)
        progress("possessions", i + 1, len(chosen))
    return folders, missed


def _split(boxes, frames):
    """Boxes of each possession, found without scanning the whole table every time."""
    owner = pd.Series({f: number for number, mine in frames.items() for f in mine.tolist()})
    parts = dict(tuple(boxes.groupby(boxes.frame.map(owner))))
    return {number: parts.get(number, boxes.iloc[:0]) for number in frames}


def _cached_clock(video, calibration, fps, cache):
    settings = json.dumps([calibration.n_frames, calibration.clock.period_box, calibration.clock.time_box,
                           calibration.clock.samples])
    path = cache / f"clock_{sha256(settings.encode()).hexdigest()[:12]}.parquet"
    if not path.exists():
        scan_clock(video, ClockReader(video, calibration.clock), 0, calibration.n_frames).to_parquet(path)
    return game_clock(pd.read_parquet(path), 0, calibration.n_frames, fps)
