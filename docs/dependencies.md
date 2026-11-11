# Dependency licences

Checked against the installed distribution metadata and bundled licence notices on 2026-11-11.
Versions below are the tested environment; `uv.lock` captures resolution. This inventory excludes the project itself.

| Python dependency | Tested version | Licence |
| --- | --- | --- |
| aiohappyeyeballs | 2.7.1 | PSF-2.0 |
| aiohttp | 3.14.5 | Apache-2.0 AND MIT |
| aiosignal | 1.4.0 | Apache 2.0 |
| attrs | 26.1.0 | MIT |
| frozenlist | 1.8.0 | Apache-2.0 |
| fsspec | 2026.9.0 | BSD-3-Clause |
| idna | 3.20 | BSD-3-Clause |
| imageio-ffmpeg | 0.8.1 | BSD-2-Clause |
| iniconfig | 2.3.1 | MIT |
| kloppy | 3.19.1 | BSD 3-Clause License |
| lxml | 6.1.3 | BSD-3-Clause |
| multidict | 7.2.1 | Apache-2.0 |
| numpy | 2.5.4 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| packaging | 26.3 | Apache-2.0 OR BSD-2-Clause |
| pandas | 3.1.1 | BSD-3-Clause |
| pluggy | 1.7.0 | MIT |
| propcache | 0.5.4 | Apache-2.0 |
| pyarrow | 26.0.1 | Apache-2.0 |
| pybind11 | 3.1.0 | BSD-3-Clause |
| pygame-ce | 2.5.8 | LGPL v2.1 |
| Pygments | 2.21.0 | BSD-2-Clause |
| pytest | 9.2.0 | MIT |
| python-dateutil | 4.0.0 | BSD-3-Clause |
| pytz | 2026.6 | MIT |
| skia-python | 144.1 | BSD-3-Clause |
| sortedcontainers | 2.4.0 | Apache 2.0 |
| typing_extensions | 4.16.0 | PSF-2.0 |
| tzdata | 2026.6 | Apache-2.0 |
| yarl | 1.25.1 | Apache-2.0 |

Additional isolated Python build dependencies (verified in uv's build cache):

| Build dependency | Tested version | Licence |
| --- | --- | --- |
| hatchling | 1.33.0 | MIT |
| pathspec | 1.1.1 | MPL-2.0 |
| tomlkit | 0.15.2 | MIT |
| trove-classifiers | 2026.9.21.13 | Apache-2.0 |
| setuptools | 84.2.1 | MIT |

hatchling also uses packaging and pluggy, listed above. These build tools are isolated by uv.

## Native video encoder

The project rule is **no imported Python dependency under GPL/AGPL**. Normal
`imageio-ffmpeg` wheels are installed; its Python wrapper is BSD-2-Clause.
The wheel's FFmpeg is a GPL build run as a separate program over a raw RGB
pipe. Redistributors must follow the executable's licence or supply their
own appropriately licensed build via `IMAGEIO_FFMPEG_EXE`. Python wrapper
licences do not establish the licence of an external executable.

The installed imageio-ffmpeg 0.8.1 Apple Silicon wheel bundles FFmpeg 9.0;
its `ffmpeg -L` output reports GPL-2.0-or-later. Other platform wheels may
bundle different builds and notices. The exporter calls
`imageio_ffmpeg.get_ffmpeg_exe()` and honours overrides without licence
probes or environment changes. It encodes with `libx264`, CRF 16, preset
medium and `yuv420p`; there is no local FFmpeg/OpenH264 build step.

pygame-ce is LGPL-2.1-or-later; its SDL libraries carry their own permissive
or LGPL notices in the wheel. skia-python is BSD-3-Clause, including Skia
notices. numpy wheels include the additional permissive licences listed above.

Primary references: [kloppy](https://github.com/PySport/kloppy/blob/master/LICENSE),
[skia-python](https://github.com/kyamagu/skia-python/blob/main/LICENSE),
[pygame-ce](https://github.com/pygame-community/pygame-ce/blob/main/docs/LGPL.txt),
[imageio wrapper licence](https://github.com/imageio/imageio-ffmpeg/blob/main/LICENSE),
[imageio wheel installation and overrides](https://github.com/imageio/imageio-ffmpeg#installation),
[FFmpeg licensing](https://ffmpeg.org/legal.html).

Open tracking data is downloaded at run time and never committed. Check the provider terms before redistributing downloaded clips. No third-party source, data, executable or licence file is copied into the tracked project.
Raw downloads and atomically published converted clips share the cache root
`~/.cache/pitch-replay`, overridden by `PITCH_REPLAY_CACHE`; converted keys
include the package version.
