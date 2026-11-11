"""One anti-aliased raster renderer shared by the window and MP4 exporter."""
from dataclasses import dataclass
import math

import numpy as np
import skia

from . import stats
from .tracking import Clip


@dataclass
class RenderOptions:
    width: int = 1920
    height: int = 1080
    labels: bool = True
    trails: bool = False
    trail_seconds: float = 3.0
    heatmap: str | None = None
    shape: bool = False
    hud: bool = True
    selected_track: int | None = None
    playback_speed: float = 1.0


def _colour(hex_colour, alpha=1.0):
    return skia.ColorSetARGB(round(255 * alpha), *[int(hex_colour[i:i + 2], 16) for i in (1, 3, 5)])


def _paint(colour, width=0):
    p = skia.Paint(Color=colour, AntiAlias=True)
    if width:
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(width)
    return p


class Renderer:
    def __init__(self, clip: Clip):
        self.clip = clip
        self.colours = {"home": clip.meta.home.colour, "away": clip.meta.away.colour,
                        "referee": "#F7C948", "unknown": "#9AA7B2", "ball": "#FFFFFF"}
        self._font = skia.Typeface.MakeFromName("Helvetica Neue", skia.FontStyle())
        self._mono = skia.Typeface.MakeFromName("Menlo", skia.FontStyle())
        self._static = {}
        self._heats = {r: stats.heatmap(clip, r) for r in ("home", "away")}
        self._heat_images = {}
        self._summary = stats.summary(clip)
        self._kin = {(r.frame, r.track_id): (r.speed_mps, r.cum_distance_m)
                     for r in stats.track_kinematics(clip).itertuples(index=False)}
        self._trails = {track: g for track, g in clip.frames.groupby("track_id")}
        self._pitch_layer(RenderOptions())

    def _geometry(self, opts):
        if opts.width <= 0 or opts.height <= 0:
            raise ValueError("image dimensions must be positive")
        available = opts.width * (.74 if opts.hud else 1)
        margin = min(available * .055, opts.height * .10)
        scale = min((available - 2 * margin) / self.clip.meta.pitch_length,
                    (opts.height - 2 * margin) / self.clip.meta.pitch_width)
        return available / 2, opts.height / 2, scale, available

    def pitch_to_px(self, x: float, y: float, opts: RenderOptions) -> tuple[float, float]:
        cx, cy, scale, _ = self._geometry(opts)
        return cx + x * scale, cy + y * scale

    def _text(self, canvas, text, x, y, size, colour="#E9F0F2", mono=False):
        canvas.drawString(str(text), x, y, skia.Font(self._mono if mono else self._font, size),
                          _paint(_colour(colour)))

    def _pitch_layer(self, opts):
        key = (opts.width, opts.height, opts.hud)
        if key in self._static:
            return self._static[key]
        surface = skia.Surface(opts.width, opts.height)
        canvas = surface.getCanvas()
        canvas.clear(_colour("#0C151C"))
        cx, cy, scale, _ = self._geometry(opts)
        length, width = self.clip.meta.pitch_length, self.clip.meta.pitch_width
        canvas.save()
        canvas.translate(cx, cy)
        canvas.scale(scale, scale)
        rect = skia.Rect.MakeLTRB(-length / 2, -width / 2, length / 2, width / 2)
        canvas.drawRect(rect, _paint(_colour("#183D35")))
        for i in range(10):
            if i % 2 == 0:
                canvas.drawRect(skia.Rect.MakeXYWH(-length / 2 + i * length / 10,
                                                  -width / 2, length / 10, width),
                                _paint(_colour("#1C443B")))
        line = _paint(_colour("#A2BFB2", .85), max(.13, 1.2 / scale))
        canvas.drawRect(rect, line)
        canvas.drawLine(0, -width / 2, 0, width / 2, line)
        canvas.drawCircle(0, 0, 9.15, line)
        canvas.drawCircle(0, 0, .22, _paint(_colour("#D2E1D8")))
        for sign in (-1, 1):
            goal_x = sign * length / 2
            for depth, box_width in [(16.5, 40.32), (5.5, 18.32)]:
                x0, x1 = sorted((goal_x, goal_x - sign * depth))
                canvas.drawRect(skia.Rect.MakeLTRB(x0, -box_width / 2, x1, box_width / 2), line)
            spot_x = goal_x - sign * 11
            canvas.drawCircle(spot_x, 0, .22, _paint(_colour("#D2E1D8")))
            arc = skia.Rect.MakeLTRB(spot_x - 9.15, -9.15, spot_x + 9.15, 9.15)
            angle = math.degrees(math.acos(5.5 / 9.15))
            canvas.drawArc(arc, -angle if sign < 0 else 180 - angle, 2 * angle, False, line)
            x0, x1 = sorted((goal_x, goal_x + sign * 2))
            canvas.drawRect(skia.Rect.MakeLTRB(x0, -3.66, x1, 3.66), line)
            for sy in (-1, 1):
                corner_y = sy * width / 2
                oval = skia.Rect.MakeLTRB(goal_x - 1, corner_y - 1, goal_x + 1, corner_y + 1)
                start = 0 if sign < 0 and sy < 0 else 90 if sign > 0 and sy < 0 else 180 if sign > 0 else 270
                canvas.drawArc(oval, start, 90, False, line)
        canvas.restore()
        # Only retain the current geometry, avoiding growth while resizing.
        self._static = {key: surface.makeImageSnapshot()}
        return self._static[key]

    def _heat_layer(self, role):
        if role not in self._heat_images:
            h = self._heats[role]
            rgba = np.zeros((*h.shape, 4), dtype=np.uint8)
            rgba[:, :, :3] = [int(self.colours[role][i:i + 2], 16) for i in (1, 3, 5)]
            rgba[:, :, 3] = (np.sqrt(h / max(1, h.max())) * 130).astype("uint8")
            self._heat_images[role] = skia.Image.fromarray(rgba, colorType=skia.ColorType.kRGBA_8888_ColorType)
        return self._heat_images[role]

    def frame_image(self, frame: int, opts: RenderOptions) -> np.ndarray:
        surface = skia.Surface(opts.width, opts.height)
        canvas = surface.getCanvas()
        canvas.drawImage(self._pitch_layer(opts), 0, 0)
        cx, cy, scale, available = self._geometry(opts)
        unit = min(opts.width / 1920, opts.height / 1080)
        radius = max(3, 8 * unit)
        pitch_rect = skia.Rect.MakeLTRB(*self.pitch_to_px(-self.clip.meta.pitch_length / 2,
                                                       -self.clip.meta.pitch_width / 2, opts),
                                       *self.pitch_to_px(self.clip.meta.pitch_length / 2,
                                                        self.clip.meta.pitch_width / 2, opts))
        if opts.heatmap in ("home", "away"):
            canvas.drawImageRect(self._heat_layer(opts.heatmap), pitch_rect,
                                 skia.SamplingOptions(skia.FilterMode.kLinear))
        if opts.shape:
            for role in ("home", "away"):
                points = stats.team_hull(self.clip, frame, role)
                if len(points):
                    path = skia.Path()
                    path.moveTo(*self.pitch_to_px(*points[0], opts))
                    for p in points[1:]:
                        path.lineTo(*self.pitch_to_px(*p, opts))
                    path.close()
                    canvas.drawPath(path, _paint(_colour(self.colours[role], .16)))
                    canvas.drawPath(path, _paint(_colour(self.colours[role], .65), max(1, unit * 2)))
        if opts.trails:
            start = frame - max(0, opts.trail_seconds) * self.clip.meta.fps
            for track, data in self._trails.items():
                window = data.loc[data.frame.between(start, frame)]
                path, previous = skia.Path(), None
                for row in window.itertuples(index=False):
                    if not row.observed or not self.clip.usable(row.frame):
                        previous = None
                        continue
                    xy = self.pitch_to_px(row.x, row.y, opts)
                    if previous is None or row.frame != previous + 1:
                        path.moveTo(*xy)
                    else:
                        path.lineTo(*xy)
                    previous = row.frame
                if len(window):
                    canvas.drawPath(path, _paint(_colour(self.colours[window.role.iloc[0]], .30), max(1, unit * 2)))
        data = self.clip.at(frame)
        # Ball last, even if its numeric track id precedes the players.
        for row in sorted(data.itertuples(index=False), key=lambda r: r.role == "ball"):
            x, y = self.pitch_to_px(row.x, row.y, opts)
            r = radius * (.60 if row.role == "ball" else 1)
            colour = self.colours[row.role]
            if row.observed:
                canvas.drawCircle(x, y, r + max(1, unit * 2), _paint(_colour("#0A1720")))
                canvas.drawCircle(x, y, r, _paint(_colour(colour)))
                if opts.labels and row.role != "ball":
                    self._text(canvas, row.track_id, x + r + 4 * unit, y + 4 * unit, max(8, 15 * unit))
            else:
                canvas.drawCircle(x, y, r, _paint(_colour(colour, .35), max(1, 2 * unit)))
            if row.track_id == opts.selected_track:
                canvas.drawCircle(x, y, r + 6 * unit, _paint(_colour("#F5F1D6", .85), max(1, unit * 2)))
        if not self.clip.usable(frame):
            canvas.drawRect(skia.Rect.MakeXYWH(0, 0, available, opts.height), _paint(_colour("#050B10", .60)))
        if opts.hud:
            self._draw_hud(canvas, frame, opts, available)
        rgba = surface.makeImageSnapshot().toarray(colorType=skia.ColorType.kRGBA_8888_ColorType)
        return np.ascontiguousarray(rgba[:, :, :3])

    def _draw_hud(self, canvas, frame, opts, left):
        u = min(opts.width / 1920, opts.height / 1080)
        x, y = left + 35 * u, 86 * u
        width = opts.width - x - 35 * u
        canvas.drawLine(left, 45 * u, left, opts.height - 45 * u,
                        _paint(_colour("#2A3C44"), max(1, u)))
        self._text(canvas, "PITCH REPLAY", x, y, 22 * u, "#9DB4BF")
        t = max(0, min(frame, max(0, self.clip.meta.n_frames - 1))) / self.clip.meta.fps
        clock = f"{int(t // 60):02d}:{t % 60:04.1f}"
        self._text(canvas, clock, x, y + 85 * u, 54 * u, mono=True)
        self._text(canvas, f"{opts.playback_speed:g}x  /  {'camera away' if not self.clip.usable(frame) else 'tracking replay'}",
                   x, y + 124 * u, 19 * u, "#9DB4BF")
        for i, (role, team) in enumerate((("home", self.clip.meta.home), ("away", self.clip.meta.away))):
            ty = y + (206 + i * 48) * u
            canvas.drawCircle(x + 6 * u, ty - 6 * u, 6 * u, _paint(_colour(team.colour)))
            self._text(canvas, team.name, x + 26 * u, ty, 25 * u)
        self._text(canvas, "POSSESSION", x, y + 336 * u, 18 * u, "#9DB4BF")
        share = self._summary["possession_share"]
        if sum(share.values()):
            self._text(canvas, f"{share['home']:.0%}   /   {share['away']:.0%}", x, y + 382 * u, 30 * u, mono=True)
            canvas.drawRect(skia.Rect.MakeXYWH(x, y + 403 * u, width, 7 * u), _paint(_colour(self.colours["away"])))
            canvas.drawRect(skia.Rect.MakeXYWH(x, y + 403 * u, width * share["home"], 7 * u), _paint(_colour(self.colours["home"])))
        else:
            self._text(canvas, "—", x, y + 382 * u, 30 * u)
        passes = self._summary["pass_count"]
        self._text(canvas, "PASSES", x, y + 471 * u, 18 * u, "#9DB4BF")
        self._text(canvas, f"{passes['home']}   /   {passes['away']}", x, y + 515 * u, 30 * u, mono=True)
        if opts.selected_track is not None:
            track = self._summary["tracks"].get(str(opts.selected_track))
            if track is not None:
                speed, distance = self._kin.get((frame, opts.selected_track), (float("nan"), None))
                if distance is None:
                    # The selected object may be absent this frame: retain accrued distance.
                    history = self._trails[opts.selected_track]
                    before = history.loc[history.frame <= frame]
                    distance = self._kin.get((int(before.frame.iloc[-1]), opts.selected_track), (0, 0))[1] if len(before) else 0
                speed_text = f"{speed * 3.6:.1f} km/h" if np.isfinite(speed) else "— km/h"
                self._text(canvas, f"TRACK {opts.selected_track} / {track['role']}", x, y + 608 * u, 20 * u)
                self._text(canvas, speed_text, x, y + 657 * u, 32 * u, mono=True)
                self._text(canvas, f"{distance:.1f} m", x, y + 701 * u, 27 * u, mono=True)
        self._text(canvas, "while on screen", x, opts.height - 99 * u, 20 * u, "#9DB4BF")
        self._text(canvas, "faded rings = unobserved", x, opts.height - 64 * u, 16 * u, "#728B98")

    def track_at_px(self, frame: int, px: float, py: float, opts: RenderOptions) -> int | None:
        unit = min(opts.width / 1920, opts.height / 1080)
        closest, best = None, max(8, 16 * unit)
        for row in self.clip.at(frame).itertuples(index=False):
            x, y = self.pitch_to_px(row.x, row.y, opts)
            distance = math.hypot(px - x, py - y)
            if distance <= best:
                closest, best = int(row.track_id), distance
        return closest
