"""Command-line entry point."""

import argparse
import json
from pathlib import Path
import re
import sys

from . import stats
from .espn import get_game
from .export import render_video
from .renderer import LABELS, RenderOptions
from .shot_check import NEAR_FT, check_shots
from .synthetic import synthetic_clip
from .tracking import clip_folders, load_clip, save_clip
from .viewer import run_viewer

CACHE = Path("build/cache")


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _size(value):
    if not re.fullmatch(r"[1-9]\d*x[1-9]\d*", value):
        raise ValueError("size must be WIDTHxHEIGHT with positive even dimensions")
    width, height = map(int, value.split("x"))
    if width % 2 or height % 2:
        raise ValueError("size must have even dimensions")
    return width, height


def _parser():
    parser = _Parser(prog="pitch-replay", description="Basketball replays from broadcast video")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="play a made-up possession")
    demo.add_argument("-o", type=Path, default=Path("build/demo"))
    demo.add_argument("--no-view", action="store_true")

    extract = sub.add_parser("extract", help="turn a game video into one folder per possession")
    court = sub.add_parser("court", help="draw the court lines over a clip to check a calibration")
    for p in (extract, court):
        p.add_argument("video", type=Path)
        p.add_argument("--calibration", type=Path, required=True)
        p.add_argument("-o", type=Path, required=True)
    court.add_argument("--start", type=float, default=0.0)
    court.add_argument("--end", type=float)
    extract.add_argument("--period", type=int, action="append", default=[], help="repeat for several; default all")
    extract.add_argument("--until", type=float, default=0.0, metavar="SECONDS",
                         help="stop each period with this much left on the clock")
    extract.add_argument("--ball-confidence", type=float, default=0.06,
                         help="0-1; higher draws the ball less often but more reliably")
    extract.add_argument("--cache", type=Path, default=CACHE)
    extract.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")

    check = sub.add_parser("check", help="compare the tracking with ESPN's shot locations")
    check.add_argument("folder", type=Path)
    check.add_argument("--calibration", type=Path, required=True)
    check.add_argument("--cache", type=Path, default=CACHE)

    mark = sub.add_parser("mark", help="click on the players and the ball in some frames, to score the tracking with")
    mark.add_argument("folder", type=Path)
    mark.add_argument("-o", type=Path, required=True, help="the marks file; one that exists is continued")
    mark.add_argument("--frames", type=int, default=100, help="how many to have marked in the end")
    mark.add_argument("--video", type=Path, help="where the video is now, if it has moved")
    score = sub.add_parser("score", help="compare the tracking with your marks")
    score.add_argument("folder", type=Path)
    score.add_argument("--marks", type=Path, required=True)

    view = sub.add_parser("view", help="play a possession, or a game folder's possessions")
    render = sub.add_parser("render", help="save possessions as MP4s")
    summary = sub.add_parser("stats", help="print distances, speeds and spacing")
    for p in (view, render, summary):
        p.add_argument("folder", type=Path)
    for p in (view, render):
        p.add_argument("--control", action="store_true", help="colour the floor by the nearest team")
        p.add_argument("--spacing", action="store_true", help="outline the offence's five players")
        p.add_argument("--labels", choices=LABELS, default="names")
    render.add_argument("-o", type=Path, required=True, help="an .mp4, or a folder for a whole game")
    render.add_argument("--size")
    render.add_argument("--trails", action="store_true")
    render.add_argument("--side-by-side", action="store_true", help="show the broadcast picture as well")
    render.add_argument("--video", type=Path, help="where the video is now, if it has moved")
    return parser


def _load_calibration(path):
    from .extract import require_extract

    require_extract()
    from .extract.court_mapping import load_calibration

    return load_calibration(path)


def _court(args):
    calibration = _load_calibration(args.calibration)
    from .extract.court_mapping import render_court_check

    matched, total = render_court_check(args.video, calibration, args.o, args.start, args.end)
    print(f"court found in {matched} of {total} frames; saved {args.o}")


def _extract(args):
    calibration = _load_calibration(args.calibration)
    from .extract.pipeline import ExtractSettings, extract

    settings = ExtractSettings(args.cache, tuple(args.period), args.until, args.ball_confidence, args.device)
    folders, missed = extract(
        args.video, calibration, args.o, settings,
        lambda stage, done, total: print(f"{stage}: {done}/{total}", flush=True),
    )
    print(f"saved {len(folders)} possessions in {args.o}")
    for possession in missed:
        minutes, seconds = divmod(int(possession.start_s), 60)
        print(f"  not shown by the wide camera: possession {possession.number}, "
              f"period {possession.period}, from {minutes}:{seconds:02d}")


def _check(args):
    calibration = _load_calibration(args.calibration)
    result = check_shots([load_clip(f) for f in clip_folders(args.folder)], get_game(calibration.espn_event, args.cache))
    for play, feet in result.shots:
        minutes, seconds = divmod(int(play.clock_s), 60)
        print(f"{'ok  ' if feet <= NEAR_FT else 'MISS'} {feet:5.1f} ft  period {play.period} {minutes:2d}:{seconds:02d}  {play.text}")
    print(f"{len(result.shots)} of {result.total} shots were in view")
    print(f"{result.share:.0%} had a player of the shooting team within {NEAR_FT:.0f} ft of ESPN's spot")
    print(f"{result.swapped_share:.0%} did when the shots' locations were swapped among themselves")


def _mark(args):
    from .extract import require_extract

    require_extract()
    from .extract.marks import mark_frames

    mark_frames([load_clip(f) for f in clip_folders(args.folder)], args.o, args.frames, args.video)


def _score(args):
    from .extract import require_extract

    require_extract()
    from .extract.marks import load_marks, score_balls, score_marks

    marks = load_marks(args.marks)
    clips = [load_clip(f) for f in clip_folders(args.folder)]
    names = {side: getattr(clips[0].meta, side).name for side in ("home", "away")}
    table, scored = score_marks(clips, marks)
    mistakes = table[table.result.ne("found")]
    for (number, period, clock), rows in mistakes.groupby(["number", "period", "clock_s"], sort=False):
        minutes, seconds = divmod(int(clock), 60)
        what = "".join(f"  {r.result} {names[r.role]} ({r.x:.0f}, {r.y:.0f})" for r in rows.itertuples())
        print(f"possession {number:3d}  period {period} {minutes:2d}:{seconds:02d}{what}")
    print(f"scored {scored} of {len(marks.frames)} marked frames")
    for side, name in names.items():
        rows = table[table.role.eq(side)]
        found, missed, wrong = (int(rows.result.eq(r).sum()) for r in ("found", "missed", "wrong"))
        players = (f"found {found} of {found + missed} players ({found / (found + missed):.0%})"
                   if found + missed else "no players marked")
        off = f", typically {rows.feet.median():.1f} ft off" if found else ""
        dots = f"; {wrong} of {found + wrong} dots were wrong ({wrong / (found + wrong):.0%})" if found + wrong else ""
        print(f"{name}: {players}{off}{dots}")
    balls = score_balls(clips, marks).result.value_counts()
    if balls.sum():
        counts = "  ".join(f"{r} {int(balls.get(r, 0))}" for r in ("found", "wrong", "missed", "in the air"))
        print(f"ball in {balls.sum()} frames: {counts}")


def _render(args):
    if args.side_by_side:
        from .extract import require_extract

        require_extract()
    width, height = _size(args.size or ("3840x1080" if args.side_by_side else "1920x1080"))
    folders = clip_folders(args.folder)
    whole_game = folders != [args.folder]
    for folder in folders:
        options = RenderOptions(width, height, labels=args.labels, trails=args.trails, spacing=args.spacing,
                                control=args.control)
        out = args.o / f"{folder.name}.mp4" if whole_game else args.o
        render_video(load_clip(folder), out, options, side_by_side=args.side_by_side, video=args.video)
        print(f"saved {out}", flush=True)


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
        if args.command in ("extract", "court") and not args.video.is_file():
            raise ValueError(f"Unreadable video: {args.video}")
        if args.command == "demo":
            save_clip(synthetic_clip(), args.o)
            if not args.no_view:
                run_viewer([args.o])
        elif args.command == "view":
            options = RenderOptions(1600, 900, labels=args.labels, control=args.control, spacing=args.spacing)
            run_viewer(clip_folders(args.folder), options)
        elif args.command == "stats":
            print(json.dumps([stats.summary(load_clip(f)) for f in clip_folders(args.folder)], indent=2, allow_nan=False))
        else:
            {"extract": _extract, "court": _court, "check": _check, "mark": _mark, "score": _score,
             "render": _render}[args.command](args)
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"pitch-replay: {' '.join(str(exc).split())}", file=sys.stderr)
        return 2
    except SystemExit as exc:
        return int(exc.code or 0)


if __name__ == "__main__":
    sys.exit(main())
