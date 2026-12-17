"""A small made-up possession, for the demo and the tests. No video or download needed."""

import numpy as np
import pandas as pd

from .tracking import Clip, ClipMeta, Event, PlayerName, TeamMeta

# Half-court spots, attacking the right-hand basket: five on offence, then their defenders.
OFFENCE = [(22, 0), (28, -17), (28, 17), (40, -21), (36, 6)]


def synthetic_clip(seconds: float = 8.0, fps: float = 30.0, seed: int = 0) -> Clip:
    """Five attackers drifting around a half-court set, five defenders between them and the basket, a referee."""
    n = round(seconds * fps)
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 2 * np.pi, (11, 2))
    t = np.arange(n) / fps
    rows = []
    for i in range(11):
        if i < 5:
            base, role = np.array(OFFENCE[i], float), "away"
        elif i < 10:
            base, role = np.array(OFFENCE[i - 5], float) * 0.75 + np.array([41.75, 0]) * 0.25, "home"
        else:
            base, role = np.array([12.0, 20.0]), "referee"
        x = base[0] + 2.5 * np.sin(1.1 * t + phase[i, 0])
        y = base[1] + 2.5 * np.cos(0.9 * t + phase[i, 1])
        # One attacker is hidden for a while in the middle.
        hidden = (i == 3) & (t > seconds / 3) & (t < seconds / 2)
        rows.append(pd.DataFrame({
            "frame": np.arange(n), "track_id": i + 1, "role": role, "x": x, "y": y, "observed": ~hidden,
            "confidence": np.where(hidden, 0.0, 1.0),
        }))
    holder = rows[0]
    rows.append(holder.assign(track_id=0, role="ball", x=holder.x + 1.3))
    home_five = ("Home One", "Home Two", "Home Three", "Home Four", "Home Five")
    away_five = ("Away One", "Away Two", "Away Three", "Away Four", "Away Five")
    events = [Event(0, "", 10, 8, home_five, away_five)]
    if n > 1:
        events.append(Event(n - 1, "Away One makes 24-foot three point jumper", 10, 11, home_five, away_five))
    meta = ClipMeta(
        fps, TeamMeta("HOM", "#2A6FDB"), TeamMeta("AWY", "#E63946"), f"made-up possession (seed {seed})", 1, 1,
        "away", "right", events, {1: PlayerName("1", "Away One")},
    )
    floor = [-47.0, -25.0, 47.0, -25.0, 47.0, 25.0, -47.0, 25.0]
    timeline = pd.DataFrame({
        "frame": np.arange(n), "video_frame": np.arange(n), "clock_s": 700 - t, "polygon": [floor] * n,
        "court_to_image": [None] * n,
    })
    return Clip(meta, pd.concat(rows), timeline)
