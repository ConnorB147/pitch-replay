"""Grade the tracking against ESPN's shot locations, which nothing else in the project uses.

For every shot the wide camera showed, was a player of the shooting team tracked near ESPN's spot just before? Players are often near the basket anyway, so the same question is asked with the shots' locations
swapped among themselves: good tracking has to beat that by a wide margin.
"""

from dataclasses import dataclass

import numpy as np

from .court_model import BASKET_X
from .espn import Game, Play, possessions
from .tracking import Clip

NEAR_FT = 4.0
WINDOW_S = 3.0  # up to the moment of the shot's event, which is when it lands or misses
MIN_VIEW_S = 1.0


@dataclass(frozen=True)
class ShotCheck:
    shots: list[tuple[Play, float]]  # each shot in view and how close the nearest teammate got, in feet
    total: int  # shots with a location in the periods covered
    swapped_share: float  # share that still had a player near after swapping locations

    @property
    def share(self) -> float:
        """Share of the shots in view with a player of the shooting team near ESPN's spot."""
        return float(np.mean([feet <= NEAR_FT for _, feet in self.shots])) if self.shots else 0.0


def shot_spot(shot_xy: tuple[float, float], attacks: str) -> np.ndarray:
    """ESPN's location (feet across, feet out from the basket) as a point on the court, for the basket attacked."""
    across, out = shot_xy
    sign = 1 if attacks == "right" else -1
    return np.array([sign * (BASKET_X - out), sign * (across - 25)])


def check_shots(clips: list[Clip], game: Game) -> ShotCheck:
    """Compare every located shot in the clips' periods with the tracked positions."""
    tracked = {}  # (period, side) -> seconds left and position of every tracked player
    viewed = {}  # period -> seconds left in each frame that showed the court
    attacks, moments = {}, {}  # moments: id of a play -> seconds left when it happened
    plays = {possession.number: possession.plays for possession in possessions(game)}
    for clip in clips:
        period, clock = clip.meta.period, clip.timeline.clock_s.to_numpy()
        moments |= {id(p): clock[e.frame] for p, e in zip(plays[clip.meta.number], clip.meta.events[1:], strict=True)}
        in_view = np.array([clip.visible_polygon(f) is not None for f in range(clip.n_frames)], bool)
        viewed.setdefault(period, []).append(clock[in_view])
        other = {"home": "away", "away": "home"}[clip.meta.offence]
        attacks[period, clip.meta.offence] = clip.meta.attacks
        attacks[period, other] = {"left": "right", "right": "left"}[clip.meta.attacks]
        for side in ("home", "away"):
            rows = clip.frames[clip.frames.role.eq(side)]
            tracked.setdefault((period, side), []).append(
                np.column_stack((clock[rows.frame], rows[["x", "y"]].to_numpy(float)))
            )
    viewed = {period: np.concatenate(parts) for period, parts in viewed.items()}
    tracked = {key: np.vstack(parts) for key, parts in tracked.items()}
    fps = clips[0].meta.fps
    located = [p for p in game.plays if p.shot_xy and p.period in viewed]
    shots, near = [], []
    for play in located:
        clock, moment = viewed[play.period], moments.get(id(play), np.inf)
        if ((clock >= moment) & (clock <= moment + WINDOW_S)).sum() < MIN_VIEW_S * fps:
            continue
        rows = tracked[play.period, play.side]
        shots.append(play)
        near.append(rows[(rows[:, 0] >= moment) & (rows[:, 0] <= moment + WINDOW_S), 1:])
    feet = np.full((len(shots), len(shots)), np.inf)  # shot (row) measured to every shot's spot (column)
    for i, (play, points) in enumerate(zip(shots, near)):
        if len(points):
            spots = np.array([shot_spot(other.shot_xy, attacks[play.period, play.side]) for other in shots])
            feet[i] = np.linalg.norm(points[:, None] - spots[None], axis=2).min(axis=0)
    swapped = feet[~np.eye(len(shots), dtype=bool)]
    return ShotCheck(
        list(zip(shots, np.diag(feet).tolist())), len(located),
        float((swapped <= NEAR_FT).mean()) if len(swapped) else 0.0,
    )
