"""Work out who has the ball, and draw it only then.

A ball in the air is nowhere in particular on the floor, and the detector often mistakes heads and logos for it.
So the ball is placed at a player's feet when it is seen on that player for long enough, and left out otherwise.
"""

import numpy as np
import pandas as pd

from .court_mapping import to_image
from .observe import PLAYER_HEIGHT

BALL_FT = (0.6, 1.2)  # width of its box; a ball is 0.8 ft across. Most mistaken sightings are smaller
MOST_OBLONG = 1.3  # longer side of the box over the shorter one
WINDOW_S = 0.5  # sightings this close together are added up
STEADY_S = 0.5  # shortest spell with the ball worth showing
KEEP_SHARE = 0.5  # once a player has the ball, this share of the confidence is enough to keep it
SAME_HOLDER_S = 2.0  # a player who had the ball before and after a gap this short had it throughout
SWITCH_GAIN = 1.5  # another player needs this many times the holder's sightings to take over
REACH_FT = 3.0  # arms out to the side


def reach(mapping: np.ndarray, players: np.ndarray, balls: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Feet sideways from each ball (rows of pixels) to each player (rows of court feet), and pixels in a foot at each
    player's feet. Infinite where the ball is below the player's feet or above their reach."""
    feet = to_image(mapping, players)[0]
    foot = np.linalg.norm(to_image(mapping, players + [1, 0])[0] - feet, axis=1)
    across = np.abs(balls[:, None, 0] - feet[:, 0]) / foot
    up = (feet[:, 1] - balls[:, None, 1]) / foot
    return np.where((up > -0.5) & (up < PLAYER_HEIGHT * 1.15), across, np.inf), foot


def _on_players(balls, players, mappings):
    """(frame, track_id, confidence) for every sighting of something ball-shaped on a player's body."""
    rows = []
    shape = (balls.x2 - balls.x1) / (balls.y2 - balls.y1)
    balls = balls[shape.between(1 / MOST_OBLONG, MOST_OBLONG)]
    by_frame = dict(tuple(players.groupby("frame")))
    for frame, seen in balls.groupby("frame"):
        near = by_frame.get(frame)
        if near is None:
            continue
        centres = np.c_[(seen.x1 + seen.x2) / 2, (seen.y1 + seen.y2) / 2]
        far, foot = reach(mappings[frame], near[["x", "y"]].to_numpy(float), centres)
        for ball, row in zip(seen.itertuples(), far):
            i = row.argmin()
            if row[i] < REACH_FT and BALL_FT[0] <= (ball.x2 - ball.x1) / foot[i] <= BALL_FT[1]:
                rows.append((frame, int(near.track_id.iloc[i]), ball.confidence))
    return pd.DataFrame(rows, columns=["frame", "track_id", "confidence"])


def find_holder(
    boxes: pd.DataFrame, players: pd.DataFrame, mappings: dict[int, np.ndarray],
    graphics: list[tuple[int, int, int, int]], fps: float, confidence: float,
) -> pd.Series:
    """frame -> track_id of the player holding the ball, only for frames where that is clear.

    confidence is the average needed over half a second, counting frames without a sighting as 0. Raising it
    shows the ball less often but more reliably.
    """
    balls = boxes[boxes.cls.eq("ball")]
    middle_x, middle_y = (balls.x1 + balls.x2) / 2, (balls.y1 + balls.y2) / 2
    for left, top, right, bottom in graphics:  # the Warriors' logo on the score graphic looks like a ball
        balls = balls[~(middle_x.between(left, right) & middle_y.between(top, bottom)).loc[balls.index]]
    sightings = _on_players(balls, players[players.role.isin(["home", "away"])], mappings)
    if sightings.empty:
        return pd.Series(dtype=int)
    table = sightings.pivot_table(index="frame", columns="track_id", values="confidence", aggfunc="max", fill_value=0)
    table = table.reindex(range(table.index.min(), table.index.max() + 1), fill_value=0)
    window = round(WINDOW_S * fps) | 1
    average = table.rolling(window, center=True, min_periods=1).sum() / window
    present = players.pivot_table(index="frame", columns="track_id", values="x", aggfunc="size")
    average = average.where(present.reindex(index=average.index, columns=average.columns).notna(), 0)
    values, names = average.to_numpy(), average.columns.to_numpy()
    holder, current = np.full(len(values), -1), -1
    for i, row in enumerate(values):
        best = int(row.argmax())
        if current >= 0 and row[current] < KEEP_SHARE * confidence:
            current = -1
        if row[best] >= confidence and (current < 0 or row[best] > SWITCH_GAIN * row[current]):
            current = best
        holder[i] = current
    sure = np.flatnonzero(holder >= 0)
    for before, after in zip(sure, sure[1:]):
        if holder[before] == holder[after] and after - before <= SAME_HOLDER_S * fps:
            holder[before:after] = holder[before]
    spell = np.cumsum(np.r_[0, np.diff(holder) != 0])
    clear = (holder >= 0) & (np.bincount(spell)[spell] >= STEADY_S * fps)
    return pd.Series(names[holder[clear]], index=average.index[clear])
