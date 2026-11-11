"""Command-line entry point for the viewer half of pitch-replay."""
import argparse
import json
from pathlib import Path
import re
import sys

from kloppy.exceptions import KloppyError

from .export import render_video
from .importers import import_open_data
from .renderer import RenderOptions
from .stats import summary
from .synthetic import synthetic_clip
from .tracking import load_clip, save_clip
from .viewer import run_viewer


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
    parser = _Parser(prog="pitch-replay", description="Replay football tracking data")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="download open data, or use the offline demo")
    demo.add_argument("--offline", action="store_true")
    demo.add_argument("--no-view", action="store_true")
    demo.add_argument("-o", type=Path, default=Path("build/demo"))
    importer = sub.add_parser("import", help="import open tracking data")
    importer.add_argument("provider", choices=("metrica", "skillcorner"))
    importer.add_argument("--match-id", required=True)
    importer.add_argument("--start", type=float, default=0.0)
    importer.add_argument("--end", type=float, default=60.0)
    importer.add_argument("-o", type=Path, required=True)
    for command in ("view", "stats", "render"):
        p = sub.add_parser(command)
        p.add_argument("folder", type=Path)
        if command == "render":
            p.add_argument("-o", type=Path, required=True)
            p.add_argument("--size", default="1920x1080")
            p.add_argument("--start", type=float, default=0.0)
            p.add_argument("--end", type=float)
            p.add_argument("--trails", action="store_true")
            p.add_argument("--shape", action="store_true")
            p.add_argument("--heatmap", choices=("home", "away"))
            p.add_argument("--no-hud", action="store_true")
            p.add_argument("--no-labels", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
        if args.command == "demo":
            if args.offline:
                clip = synthetic_clip()
            else:
                try:
                    clip = import_open_data("metrica", 1, end_s=10.0)
                except Exception as exc:
                    print(f"Open data unavailable ({' '.join(str(exc).split())}); using synthetic demo", file=sys.stderr)
                    clip = synthetic_clip()
            save_clip(clip, args.o)
            if not args.no_view:
                run_viewer(clip)
        elif args.command == "import":
            save_clip(import_open_data(args.provider, args.match_id, args.start, args.end), args.o)
        else:
            dimensions = _size(args.size) if args.command == "render" else None
            clip = load_clip(args.folder)
            if args.command == "view":
                run_viewer(clip)
            elif args.command == "stats":
                print(json.dumps(summary(clip), indent=2, allow_nan=False))
            else:
                opts = RenderOptions(width=dimensions[0], height=dimensions[1], trails=args.trails,
                                     shape=args.shape, heatmap=args.heatmap,
                                     hud=not args.no_hud, labels=not args.no_labels)
                render_video(clip, args.o, opts, args.start, args.end)
        return 0
    except (ValueError, OSError, RuntimeError, KloppyError) as exc:
        print(f"pitch-replay: {' '.join(str(exc).split())}", file=sys.stderr)
        return 2
    except SystemExit as exc:
        return int(exc.code or 0)


if __name__ == "__main__":
    sys.exit(main())
