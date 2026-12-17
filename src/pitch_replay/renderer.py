"""Draws one frame of a possession. The window and the MP4 exporter share it."""

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
import skia

from . import stats
from .colours import COURT_COLOURS, control_tints, display_colours
from .court_model import LENGTH, WIDTH, court_lines
from .tracking import Clip

LABELS = ("names", "speed", "off")
ORDINALS = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}
TEXT, QUIET, BACKGROUND, EDGE = "#E9F0F2", "#8FA5B0", "#0C151C", "#0A1720"
CONTROL_STRENGTH = 0.28  # how strongly the nearest team's colour covers the floor
HOLLOW_SECONDS = 1.0  # a dot stays solid through shorter gaps between sightings, or dots blink all the time
BALL_COLOUR, SPACING_COLOUR = "#F07F2D", "#F5F1D6"


@dataclass
class RenderOptions:
    width: int = 1920
    height: int = 1080
    labels: str = "names"
    trails: bool = False
    trail_seconds: float = 3.0
    heatmap: str | None = None  # "home" or "away"
    spacing: bool = False
    control: bool = False
    selected_track: int | None = None
    hint: str = ""  # bottom line of text, e.g. the viewer's keys

    def __post_init__(self):
        if self.labels not in LABELS:
            raise ValueError("labels must be names, speed or off")
        if self.width < 1 or self.height < 1:
            raise ValueError("image dimensions must be positive")


def _colour(hex_colour, alpha=1.0):
    return skia.ColorSetARGB(round(255 * alpha), *_rgb(hex_colour))


def _rgb(hex_colour):
    return [int(hex_colour[i : i + 2], 16) for i in (1, 3, 5)]


def _paint(colour, width=0.0):
    paint = skia.Paint(Color=colour, AntiAlias=True)
    if width:
        paint.setStyle(skia.Paint.kStroke_Style)
        paint.setStrokeWidth(width)
    return paint


def _typeface():
    for family in ("Helvetica Neue", "Arial", "DejaVu Sans", "Liberation Sans"):
        face = skia.Typeface.MakeFromName(family, skia.FontStyle())
        if face is not None:
            return face
    return skia.Typeface.MakeFromName(None, skia.FontStyle())


def clock_text(seconds: float) -> str:
    """The clock as the broadcast shows it: "11:45", or "27.8" in the last minute."""
    if seconds < 60:
        return f"{math.floor(seconds * 10 + 1e-3) / 10:.1f}"
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


class Renderer:
    def __init__(self, clip: Clip, heat: dict[str, np.ndarray] | None = None):
        """heat: what stats.offence_heatmap returned for each team, to show with the heatmap option."""
        self.clip = clip
        self.heat = heat or {}
        self.colours = display_colours({"home": clip.meta.home.colour, "away": clip.meta.away.colour})
        self.tints = control_tints(self.colours)
        self._typeface = _typeface()
        self._mph = {(r.frame, r.track_id): r.mph for r in stats.speeds(clip).itertuples(index=False)}
        seen = clip.frames[clip.frames.role.isin(stats.TEAMS) & clip.frames.observed]
        # Arrays, because filtering a table for every track in every picture is too slow to play.
        self._sightings = {
            track: (rows.role.iloc[0], rows.frame.to_numpy(), rows[["x", "y"]].to_numpy(float))
            for track, rows in seen.groupby("track_id")
        }
        players = self._players(clip)
        self._people, self._nobody = dict(tuple(players.groupby("frame"))), players.iloc[:0]
        self._court = None  # (options it depends on, RGBA pixels of the empty court)

    @staticmethod
    def _players(clip):
        """The clip's table without referees and the ball, with two more columns: hollow and has_ball."""
        rows = clip.frames.sort_values(["track_id", "frame"])
        gap = (rows.observed | rows.track_id.ne(rows.track_id.shift())).cumsum()
        length = (~rows.observed).groupby(gap).transform("sum")
        rows = rows.assign(hollow=~rows.observed & (length >= HOLLOW_SECONDS * clip.meta.fps))
        players, ball = rows[rows.role.isin(stats.TEAMS)].copy(), rows[rows.role.eq("ball")].set_index("frame")
        # The ball's position is its holder's. Without a ball the distance is missing, which equals nothing.
        distance = np.hypot(players.x - players.frame.map(ball.x), players.y - players.frame.map(ball.y))
        players["has_ball"] = distance.eq(distance.groupby(players.frame).transform("min"))
        return players.sort_values("has_ball", kind="stable")  # the holder last, to be drawn on top

    def people(self, frame: int) -> pd.DataFrame:
        """The players to draw at a frame: their rows of the clip's table, plus hollow and has_ball."""
        return self._people.get(frame, self._nobody)

    def _geometry(self, opts):
        """Centre of the court in pixels, pixels per foot, and the size unit for text and dots."""
        unit = min(opts.width / 1920, opts.height / 1080)
        top, bottom, sides = 105 * unit, 200 * unit, 540 * unit
        scale = min((opts.width - sides) / (LENGTH + 4), (opts.height - top - bottom) / (WIDTH + 4))
        return opts.width / 2, top + (opts.height - top - bottom) / 2, max(scale, 0.1), unit

    def court_to_px(self, x: float, y: float, opts: RenderOptions) -> tuple[float, float]:
        cx, cy, scale, _ = self._geometry(opts)
        return cx + x * scale, cy + y * scale

    def track_at_px(self, frame: int, px: float, py: float, opts: RenderOptions) -> int | None:
        """The player under a click, if any."""
        _, _, scale, _ = self._geometry(opts)
        closest, best = None, 2 * scale
        for row in self.clip.at(frame).itertuples(index=False):
            x, y = self.court_to_px(row.x, row.y, opts)
            distance = math.hypot(px - x, py - y)
            if row.role in stats.TEAMS and distance <= best:
                closest, best = int(row.track_id), distance
        return closest

    def _text(self, canvas, text, x, y, size, colour=TEXT, align="left"):
        font = skia.Font(self._typeface, size)
        x -= {"left": 0, "centre": 0.5, "right": 1}[align] * font.measureText(text)
        canvas.drawString(text, x, y, font, _paint(_colour(colour)))

    def _court_picture(self, opts):
        key = opts.width, opts.height, opts.heatmap, opts.control
        if self._court is None or self._court[0] != key:
            pixels = np.empty((opts.height, opts.width, 4), np.uint8)
            canvas = skia.Surface(pixels, colorType=skia.ColorType.kRGBA_8888_ColorType).getCanvas()
            canvas.clear(_colour(BACKGROUND))
            cx, cy, scale, unit = self._geometry(opts)
            canvas.translate(cx, cy)
            canvas.scale(scale, scale)
            canvas.drawRect(skia.Rect.MakeLTRB(-LENGTH / 2, -WIDTH / 2, LENGTH / 2, WIDTH / 2),
                            _paint(_colour(COURT_COLOURS[0])))
            for side in (-1, 1):
                x0, x1 = sorted((side * LENGTH / 2, side * 28))
                canvas.drawRect(skia.Rect.MakeLTRB(x0, -8, x1, 8), _paint(_colour(COURT_COLOURS[1])))
            line = _paint(_colour("#B9C7CC", 0.75), 2 * unit / scale)
            for points in court_lines():
                path = skia.Path()
                path.addPoly([tuple(map(float, p)) for p in points], False)
                canvas.drawPath(path, line)
            for side in (-1, 1):
                canvas.drawCircle(side * 41.75, 0, 0.75, _paint(_colour(BALL_COLOUR), 2 * unit / scale))
                canvas.drawLine(side * 43, -3, side * 43, 3, _paint(_colour(TEXT), 3 * unit / scale))
            floor, rows, columns = self._floor_pixels(pixels, opts)
            if opts.heatmap in self.heat:
                meta = self.clip.meta
                attacks_right = (meta.attacks == "right") == (meta.offence == opts.heatmap)
                heat = self.heat[opts.heatmap] if attacks_right else self.heat[opts.heatmap][::-1, ::-1]
                share = (np.sqrt(heat / max(heat.max(), 1e-9)) * 0.75)[rows][:, columns, None]
                floor[:] = floor * (1 - share) + np.array(_rgb(self.colours[opts.heatmap])) * share
            if opts.control:
                floor[:] = floor * (1 - CONTROL_STRENGTH)  # room for the colour frame_image adds
            self._court = key, pixels
        return self._court[1]

    def frame_image(self, frame: int, opts: RenderOptions) -> np.ndarray:
        """An RGB picture of the court, dots and scoreboard at a frame."""
        # Copying an array and drawing straight into it is ten times faster than having Skia copy the court.
        pixels = self._court_picture(opts).copy()
        cx, cy, scale, unit = self._geometry(opts)
        control = stats.floor_control(self.clip, frame) if opts.control else None
        if control:
            colours = np.zeros((3, 3), np.uint8)  # the last row is for -1, floor out of view
            colours[:2] = [np.array(_rgb(self.tints[role])) * CONTROL_STRENGTH for role in stats.TEAMS]
            floor, rows, columns = self._floor_pixels(pixels, opts)
            floor += colours[control[0]][rows][:, columns]
        canvas = skia.Surface(pixels, colorType=skia.ColorType.kRGBA_8888_ColorType).getCanvas()
        floor = skia.Rect.MakeLTRB(cx - LENGTH / 2 * scale, cy - WIDTH / 2 * scale,
                                   cx + LENGTH / 2 * scale, cy + WIDTH / 2 * scale)
        self._draw_view(canvas, frame, opts, floor)
        spacing = stats.spacing(self.clip, frame)
        if opts.spacing and spacing:
            path = skia.Path()
            path.addPoly([self.court_to_px(*p, opts) for p in spacing[0]], True)
            canvas.drawPath(path, _paint(_colour(SPACING_COLOUR, 0.12)))
            canvas.drawPath(path, _paint(_colour(SPACING_COLOUR, 0.7), 2 * unit))
        if opts.trails:
            self._draw_trails(canvas, frame, opts)
        self._draw_people(canvas, frame, opts)
        self._draw_scoreboard(canvas, frame, opts, spacing, control)
        return np.ascontiguousarray(pixels[:, :, :3])

    def _floor_pixels(self, pixels, opts):
        """The court's part of a picture, and which square foot each of its rows and columns shows."""
        cx, cy, scale, _ = self._geometry(opts)
        left, top = max(0, math.ceil(cx - LENGTH / 2 * scale)), max(0, math.ceil(cy - WIDTH / 2 * scale))
        columns = ((np.arange(left, min(opts.width, int(cx + LENGTH / 2 * scale))) - cx) / scale + LENGTH / 2).astype(int)
        rows = ((np.arange(top, min(opts.height, int(cy + WIDTH / 2 * scale))) - cy) / scale + WIDTH / 2).astype(int)
        return pixels[top : top + len(rows), left : left + len(columns), :3], rows, columns

    def _draw_view(self, canvas, frame, opts, floor):
        """Darken the part of the floor the camera didn't show."""
        polygon = self.clip.visible_polygon(frame)
        canvas.save()
        canvas.clipRect(floor)
        if polygon is not None:
            path = skia.Path()
            path.addPoly([self.court_to_px(*p, opts) for p in polygon], True)
            canvas.clipPath(path, skia.ClipOp.kDifference, True)
        canvas.drawRect(floor, _paint(_colour("#050B10", 0.45)))
        canvas.restore()
        if polygon is None:
            cx, cy, _, unit = self._geometry(opts)
            self._text(canvas, "camera was elsewhere", cx, cy + 12 * unit, 34 * unit, QUIET, "centre")

    def _draw_trails(self, canvas, frame, opts):
        first = frame - opts.trail_seconds * self.clip.meta.fps
        unit = self._geometry(opts)[3]
        for role, frames, points in self._sightings.values():
            start, stop = np.searchsorted(frames, (first, frame + 1))
            if stop - start < 2:
                continue
            path = skia.Path()
            for run in np.split(points[start:stop], np.flatnonzero(np.diff(frames[start:stop]) > 3) + 1):
                path.addPoly([self.court_to_px(x, y, opts) for x, y in run], False)
            canvas.drawPath(path, _paint(_colour(self.colours[role], 0.45), 3 * unit))

    def _draw_people(self, canvas, frame, opts):
        unit = self._geometry(opts)[3]
        rows = list(self.people(frame).itertuples(index=False))
        radius = 16 * unit
        for row in rows:
            x, y = self.court_to_px(row.x, row.y, opts)
            colour = self.colours[row.role]
            if row.hollow:
                canvas.drawCircle(x, y, radius, _paint(_colour(colour, 0.6), 2.5 * unit))
            else:
                canvas.drawCircle(x, y, radius + 2 * unit, _paint(_colour(EDGE)))
                canvas.drawCircle(x, y, radius, _paint(_colour(colour)))
            if row.has_ball:
                canvas.drawCircle(x, y, radius + 8 * unit, _paint(_colour(BALL_COLOUR, 0.35), 12 * unit))
                canvas.drawCircle(x, y, radius + 6 * unit, _paint(_colour(BALL_COLOUR), 5 * unit))
                ball = x + 20 * unit, y - 20 * unit
                canvas.drawCircle(*ball, 11 * unit, _paint(_colour(EDGE)))
                canvas.drawCircle(*ball, 9 * unit, _paint(_colour(BALL_COLOUR)))
            if row.track_id == opts.selected_track:
                canvas.drawCircle(x, y, radius + 13 * unit, _paint(_colour(SPACING_COLOUR), 2 * unit))
        for row in rows:
            x, y = self.court_to_px(row.x, row.y, opts)
            name = self.clip.meta.names.get(int(row.track_id))
            if name and opts.labels != "off" and not row.hollow:
                self._text(canvas, name.number, x, y + 6 * unit, 17 * unit, EDGE, "centre")
            if opts.labels == "names" and name:
                self._text(canvas, name.name.split(" ", 1)[-1], x, y + 40 * unit, 15 * unit, TEXT, "centre")
            mph = self._mph.get((frame, row.track_id), math.nan)
            if opts.labels == "speed" and math.isfinite(mph):
                self._text(canvas, f"{mph:.0f} mph", x, y + 40 * unit, 15 * unit, TEXT, "centre")

    def _draw_scoreboard(self, canvas, frame, opts, spacing, control):
        meta, event = self.clip.meta, self.clip.event(frame)
        cx, cy, scale, u = self._geometry(opts)
        clock = self.clip.timeline.clock_s.iloc[min(max(frame, 0), self.clip.n_frames - 1)]
        period = ORDINALS.get(meta.period, f"OT{meta.period - 4}")
        self._text(canvas, f"{period}  {clock_text(clock)}", cx, 68 * u, 44 * u, TEXT, "centre")
        sides = ("away", -1, "right", event.away_score, event.away_five), ("home", 1, "left", event.home_score, event.home_five)
        for role, side, align, score, five in sides:
            team = getattr(meta, role)
            x = cx + side * 170 * u
            self._text(canvas, f"{score}", x, 72 * u, 56 * u, self.colours[role], align)
            self._text(canvas, team.name, x + side * 110 * u, 70 * u, 36 * u, TEXT, align)
            if role == meta.offence:
                canvas.drawCircle(x + side * 215 * u, 57 * u, 8 * u, _paint(_colour(BALL_COLOUR)))
            left = 24 * u if side < 0 else cx + (LENGTH / 2 + 2) * scale + 14 * u
            self._text(canvas, f"{team.name} on the floor", left, cy - 150 * u, 19 * u, QUIET)
            for i, player in enumerate(five):
                self._text(canvas, player, left, cy + (i * 40 - 108) * u, 22 * u, self.colours[role])
        bottom = opts.height - 160 * u
        if event.text:
            self._text(canvas, event.text, cx, bottom, 28 * u, TEXT, "centre")
        facts = [f"Possession {meta.number}", f"spacing {spacing[1]:.0f} sq ft" if spacing else "spacing –"]
        if control:
            facts.append("nearest to the floor in view: " + " / ".join(
                f"{getattr(meta, role).name} {control[1][role]:.0%}" for role in ("away", "home")))
        if opts.selected_track in self._sightings:
            mph = self._mph.get((frame, opts.selected_track), math.nan)
            facts.append(f"selected player {mph:.1f} mph" if math.isfinite(mph) else "selected player – mph")
        self._text(canvas, "   ·   ".join(facts), cx, bottom + 48 * u, 22 * u, QUIET, "centre")
        self._text(canvas, "orange ring = has the ball   ·   hollow dot = not seen for a second or more, position estimated", cx, bottom + 88 * u, 17 * u, QUIET, "centre")
        self._text(canvas, opts.hint, cx, bottom + 122 * u, 17 * u, QUIET, "centre")
