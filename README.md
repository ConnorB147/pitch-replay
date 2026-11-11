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
3.12 is the tested development environment. Data downloads stay in the ignored
`.pitch-replay-cache/`; no third-party data or footage is bundled.

SkillCorner's open feed includes extrapolated positions. kloppy 3.19 drops
its detection flags, so `import_open_data` restores those flags from the
cached raw feed before converting the clip. Direct `clip_from_kloppy` calls
with SkillCorner datasets must preserve player `other_data["is_detected"]`
and frame `other_data["ball_is_detected"]`; datasets without that visibility
provenance are rejected rather than treated as measured.

## Commands

```sh
uv run pitch-replay demo --offline --no-view -o build/demo
uv run pitch-replay import metrica --match-id 1 --start 0 --end 60 -o build/open
uv run pitch-replay import skillcorner --match-id MATCH_ID --start 0 --end 60 -o build/open
uv run pitch-replay view build/demo
uv run pitch-replay stats build/demo
uv run pitch-replay render build/demo -o build/demo.mp4 --trails --shape
uv run pitch-replay render build/demo -o build/pitch.mp4 --size 1280x720 --start 1 --end 5 --heatmap home --no-hud --no-labels
```

The first video export needs an LGPL FFmpeg with OpenH264. Build it locally
once, using a C/C++ compiler and `make` (on macOS, install the Xcode command
line tools if needed):

```sh
uv run python scripts/build_ffmpeg.py
```

The build downloads checksum-pinned source and keeps sources, licences,
logs and binaries inside `.pitch-replay-cache/ffmpeg`. It changes no system
packages. Alternatively set `IMAGEIO_FFMPEG_EXE` to an existing **LGPL** FFmpeg
built with `libopenh264`. The exporter checks the executable's licence and
encoder. Run from the repository root to find the local build automatically.
This build was verified on Apple Silicon macOS; other platforms may need
toolchain setup.

The usual imageio-ffmpeg binary wheels contain GPL FFmpeg. This project
therefore pins its BSD Python wrapper's **source archive**, which includes
no executable. H.264 export uses OpenH264 at fixed QP 16, yuv420p, and the
clip frame rate. Fixed QP is a different quality setting from x264 CRF 16;
OpenH264 has no CRF mode. Dimensions must be even. Export windows are
start-inclusive, end-exclusive, clamped to the clip. Failed exports leave
no partial video and preserve any existing destination.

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

The HUD's possession, pass counts and heatmap use whole-clip aggregates;
selected-track speed and distance reflect the displayed frame. Team hulls
and trails use the visible, usable samples only.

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

After the one-time encoder build:

```sh
SDL_VIDEODRIVER=dummy uv run pytest -q
uv run pytest -m network -q
```

The live download test is deselected by default; the renderer budget test
runs by default (threefold allowance under `CI`). No display is needed for
tests. Development used kloppy 3.19.1, skia-python 144.1, pygame-ce 2.5.8 and
imageio-ffmpeg 0.8.1; resolved versions are in `uv.lock`.

MIT project licence. Dependency licences and the encoder build details are
listed in [docs/dependencies.md](docs/dependencies.md).
