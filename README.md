# pitch-replay

An interactive football replay from tracking data: moving dots on an
anti-aliased pitch, possession and pass counts, trails, heatmaps, team shape,
and speed and distance per track. The same renderer feeds the window and
1080p MP4 export. No GPU, trained model or footage is needed to see a replay.

## Five-minute quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), clone
this repository, and from its root run:

```sh
uv venv --python 3.12
uv pip install -e ".[dev]"
uv run pitch-replay demo
```

The demo fetches ten seconds of open Metrica tracking data; if unavailable,
it uses a deterministic synthetic clip. Use `demo --offline` to skip the
network entirely. The clip is saved to `build/demo`. Python 3.11+ is supported;
3.12 is the tested development environment. Downloads and converted clips are
cached in `~/.cache/pitch-replay` by default. Set `PITCH_REPLAY_CACHE` to an
absolute directory to override it. The cache works from any working directory;
no third-party data or footage is bundled. The offline demo scripts transfers
between three players on each team so possession and pass counts change.

SkillCorner's open feed includes extrapolated positions. kloppy 3.19 drops
its detection flags, so `import_open_data` restores those flags from the
file kloppy already cached before converting the clip, without a second
download. When kloppy supplies the flags, restoration is skipped. Direct `clip_from_kloppy` calls
with SkillCorner datasets must preserve player `other_data["is_detected"]`
and frame `other_data["ball_is_detected"]`; datasets without that visibility
provenance are rejected rather than treated as measured.

## Commands

```sh
uv run pitch-replay demo --offline --no-view -o build/demo
uv run pitch-replay import metrica --match-id 1 --start 0 --end 60 -o build/open
uv run pitch-replay import skillcorner --match-id 1925299 --start 0 --end 60 -o build/open
uv run pitch-replay view build/demo
uv run pitch-replay stats build/demo
uv run pitch-replay render build/demo -o build/demo.mp4 --trails --shape
uv run pitch-replay render build/demo -o build/pitch.mp4 --size 1280x720 --start 1 --end 5 --heatmap home --no-hud --no-labels
```

Video export uses the stock `imageio-ffmpeg` wheel and its bundled executable;
no encoder build is needed. `imageio_ffmpeg.get_ffmpeg_exe()` resolves it and
honours `IMAGEIO_FFMPEG_EXE` if you supply a different FFmpeg with `libx264`.
The exporter does not change the environment or gate executables by licence.
Encoding uses H.264 (`libx264`), CRF 16, preset medium, `yuv420p`, and the clip's
frame rate. Dimensions must be positive and even. Import and export windows
are start-inclusive and end-exclusive, with nonnegative finite seconds and
an end no earlier than the start; bounds beyond the clip clamp to its end.
Failed exports leave no partial video and preserve any existing destination.

The licence rule is **no imported Python dependency under GPL/AGPL**. The
BSD-licensed imageio-ffmpeg Python wrapper runs the wheel's GPL FFmpeg build
as a separate program. Redistributors must follow that executable's licence
or supply their own appropriately licensed build. See the
[dependency notes](docs/dependencies.md) and [FFmpeg licensing](https://ffmpeg.org/legal.html).

## Window controls

| Key | Action |
| --- | --- |
| Space | Pause / resume |
| Left / Right | Seek −5 / +5 seconds |
| Up / Down | Faster / slower: 0.25×, 0.5×, 1×, 2×, 4×, 8× |
| 1 / 2 / 3 / 4 | Set 0.5× / 1× / 2× / 4× |
| R | Restart |
| L | Toggle track labels |
| T | Toggle trails |
| H | Cycle heatmap off / home / away |
| S | Toggle team shape |
| I | Toggle HUD |
| Left click | Select a track; empty pitch clears selection |
| Esc | Quit |

Resize the window to change the render size. Playback clamps at the ends
and pauses at the last frame. Hollow faded rings show unobserved positions.

## How it fits together

Importers and the synthetic demo produce a `Clip`: metadata plus a typed
frames table. See [the tracking contract](docs/tracking-format.md) for the
versioned JSON/Parquet schema, centre-origin metre coordinates, visibility
semantics and shot segments. Stats consume the clip. `Renderer` draws one RGB
image; pygame displays it, and the exporter pipes it to FFmpeg. Replace an
importer or add a renderer panel without bringing video models into the viewer.

The HUD's possession share and pass counts are running totals through and
including the displayed frame, precomputed so seeking works in either
direction. Possession percentages count only frames with a known owner;
no ownership data yet is shown as a dash. Same-team ownership changes count
as passes, ignoring no-owner frames between them. `stats` / `stats.summary()`
keep reporting whole-clip totals. Heatmaps also cover the whole clip;
selected-track speed and distance reflect the displayed frame. Team hulls
and trails use observed samples in usable frames, with trails broken at gaps.
A zero-frame clip draws a normal empty pitch.

## Limits

Measurements cover tracks **while on screen**, not an entire match or a
named player's total. Carried positions draw faded and add no statistics.
Missing frames, unusable camera segments and implausible jumps add no speed
or distance. Empty frames and clips without a ball remain valid; possession
is unknown when no observed player is near an observed ball. The nearest
player heuristic and rough ownership-change pass counts are not reliable
event annotations. A team needs three noncollinear observed players for a hull.

This milestone has no footage extraction, source-video annotation or
side-by-side compositing. The video extractor is coming in the next milestone.
Its intended input is continuous wide-camera footage; close-ups and camera
changes will need explicit handling. No named identity, offside or event
recognition is implemented here.

## Development

Run the tests from the repository root:

```sh
SDL_VIDEODRIVER=dummy uv run pytest -q
uv run pytest -m network -q
```

The live download test uses a fresh temporary cache and is deselected by default; the renderer budget test
runs by default (threefold allowance under `CI`). No display is needed for
tests. Development used kloppy 3.19.1, skia-python 144.1, pygame-ce 2.5.8 and
imageio-ffmpeg 0.8.1; resolved versions are in `uv.lock`.

MIT project licence. Dependency licences and the bundled encoder details are
listed in [docs/dependencies.md](docs/dependencies.md).
