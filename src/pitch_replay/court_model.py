"""NBA court markings in feet, shared by calibration, the video overlay and the renderer.

The origin is the centre of the floor. +x runs to the right-hand basket and +y towards the main camera,
so "far" is negative y. Left/right are sides of the picture, never teams.
For a college court, change THREE_RADIUS, THREE_CORNER_Y and LANE_WIDTH.
"""

import math

import numpy as np

LENGTH, WIDTH = 94.0, 50.0
LANE_WIDTH, INNER_LANE_WIDTH = 16.0, 12.0  # many NBA floors also paint the 12 ft lane
FREE_THROW_X = 28.0  # 19 ft from the baseline
BASKET_X = 41.75  # 5.25 ft from the baseline
BACKBOARD_X = 43.0
THREE_RADIUS, THREE_CORNER_Y = 23.75, 22.0
CIRCLE_RADIUS, RESTRICTED_RADIUS = 6.0, 4.0
COACH_X = 19.0  # the short mark on each sideline, 28 ft from the baseline


def landmarks() -> dict[str, tuple[float, float]]:
    """Points that can be clicked exactly because two lines meet there."""
    points = {"halfway_far": (0.0, -WIDTH / 2), "halfway_near": (0.0, WIDTH / 2)}
    for side, sx in (("left", -1), ("right", 1)):
        for depth, sy in (("far", -1), ("near", 1)):
            for name, x, y in (
                ("corner", LENGTH / 2, WIDTH / 2),
                ("three_baseline", LENGTH / 2, THREE_CORNER_Y),
                ("lane_baseline", LENGTH / 2, LANE_WIDTH / 2),
                ("inner_baseline", LENGTH / 2, INNER_LANE_WIDTH / 2),
                ("lane_free_throw", FREE_THROW_X, LANE_WIDTH / 2),
                ("inner_free_throw", FREE_THROW_X, INNER_LANE_WIDTH / 2),
                ("coach_mark", COACH_X, WIDTH / 2),
            ):
                points[f"{side}_{name}_{depth}"] = (sx * x, sy * y)
    return points


def _arc(cx, cy, radius, start, stop):
    angle = np.linspace(start, stop, 49)
    return np.column_stack((cx + radius * np.cos(angle), cy + radius * np.sin(angle)))


def court_lines() -> list[np.ndarray]:
    """Every painted line as an (n, 2) polyline."""
    half, side = LENGTH / 2, WIDTH / 2
    lines = [
        np.array([(-half, -side), (half, -side), (half, side), (-half, side), (-half, -side)]),
        np.array([(0.0, -side), (0.0, side)]),
        _arc(0, 0, CIRCLE_RADIUS, 0, 2 * math.pi),
    ]
    bend = math.asin(THREE_CORNER_Y / THREE_RADIUS)
    for sx in (-1, 1):
        mirror = np.array([sx, 1.0])
        restricted = _arc(BASKET_X, 0, RESTRICTED_RADIUS, math.pi / 2, 3 * math.pi / 2)
        three = _arc(BASKET_X, 0, THREE_RADIUS, math.pi - bend, math.pi + bend)
        lines += [
            mirror * np.vstack(([half, THREE_CORNER_Y], three, [half, -THREE_CORNER_Y])),
            mirror * _arc(FREE_THROW_X, 0, CIRCLE_RADIUS, 0, 2 * math.pi),
            mirror * np.vstack(([BACKBOARD_X, RESTRICTED_RADIUS], restricted, [BACKBOARD_X, -RESTRICTED_RADIUS])),
        ]
        for width in (LANE_WIDTH, INNER_LANE_WIDTH):
            y = width / 2
            lines.append(mirror * np.array([(half, -y), (FREE_THROW_X, -y), (FREE_THROW_X, y), (half, y)]))
        for sy in (-1, 1):
            lines.append(mirror * np.array([(COACH_X, sy * side), (COACH_X, sy * (side - 3))]))
    return lines
