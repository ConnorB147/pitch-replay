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

## Optional extraction environment

Verified on 2026-11-11 against current installed package licence files (not
only PyPI classifiers). The tokenizers wheel omitted its licence file; its
[matching v0.23.3 upstream licence](https://github.com/huggingface/tokenizers/blob/v0.23.3/LICENSE)
was checked directly. This table includes every addition to the viewer
environment, including transitive dependencies. Torch's notices include its
permissively licensed bundled components; the base code is BSD-3-Clause.
OpenCV wrapper MIT and core Apache-2.0 are distinct licences. Existing LGPL
pygame-ce and the separate GPL FFmpeg executable remain as described above.
No imported Python dependency is GPL/AGPL; MPL is allowed by that rule.

| Added Python distribution | Tested version | Licence |
| --- | --- | --- |
| annotated-doc | 0.0.6 | MIT |
| annotated-types | 0.8.0 | MIT |
| anyio | 4.16.0 | MIT |
| certifi | 2026.10.23 | MPL-2.0 |
| charset-normalizer | 3.5.2 | MIT |
| click | 8.5.1 | BSD-3-Clause |
| cloudpickle | 3.1.2 | BSD-3-Clause |
| contourpy | 1.4.0 | BSD-3-Clause |
| cycler | 0.12.1 | BSD-3-Clause |
| defusedxml | 0.7.1 | PSF-2.0 |
| filelock | 4.2.10 | MIT |
| fonttools | 4.68.0 | MIT |
| h11 | 0.16.0 | MIT |
| hf-xet | 1.8.0 | Apache-2.0 |
| httpcore2 | 2.16.0 | BSD-3-Clause |
| httpx2 | 2.16.0 | BSD-3-Clause |
| huggingface_hub | 2.4.0 | Apache-2.0 |
| Jinja2 | 3.1.6 | BSD-3-Clause |
| joblib | 1.6.0 | BSD-3-Clause |
| kiwisolver | 1.5.1 | BSD-3-Clause |
| markdown-it-py | 4.3.0 | MIT |
| MarkupSafe | 3.0.4 | BSD-3-Clause |
| matplotlib | 3.11.2 | Matplotlib licence (PSF-based), BSD notices |
| mdurl | 0.1.2 | MIT |
| mpmath | 1.3.0 | BSD-3-Clause |
| narwhals | 2.28.0 | MIT |
| networkx | 3.7 | BSD-3-Clause |
| opencv-python | 4.14.0.94 | MIT wrapper; Apache-2.0 OpenCV |
| pillow | 13.0.0 | MIT-CMU |
| pydantic | 2.14.3 | MIT |
| pydantic_core | 2.50.4 | MIT |
| pyDeprecate | 0.7.0 | Apache-2.0 |
| pyparsing | 3.3.3 | MIT |
| PyYAML | 6.0.3 | MIT |
| regex | 2026.11.9 | Apache-2.0 AND CNRI-Python |
| requests | 2.34.2 | Apache-2.0 |
| rfdetr | 1.7.1 | Apache-2.0 |
| rich | 15.0.0 | MIT |
| safetensors | 0.8.0 | Apache-2.0 |
| scikit-learn | 1.9.1 | BSD-3-Clause |
| scipy | 1.18.1 | BSD-3-Clause; bundled permissive numerical-library notices |
| shellingham | 1.5.4 | ISC |
| supervision | 0.28.0 | MIT |
| sympy | 1.14.0 | BSD-3-Clause |
| threadpoolctl | 3.8.0 | BSD-3-Clause |
| tokenizers | 0.23.3 | Apache-2.0 |
| torch | 2.15.0 | BSD-3-Clause; bundled Apache-2.0, LLVM-exception, BSD, BSL-1.0, ISC, MIT, Zlib |
| torchvision | 0.29.2 | BSD-3-Clause |
| tqdm | 4.70.1 | MPL-2.0 AND MIT |
| transformers | 5.22.2 | Apache-2.0 |
| truststore | 0.10.5 | MIT |
| typer | 0.29.1 | MIT |
| typing-inspection | 0.4.5 | MIT |
| urllib3 | 2.8.0 | MIT |

Direct extract requirements are torch, rfdetr, opencv-python>=4.10,<5,
scikit-learn, scipy and supervision>=0.19,<0.31. Only the GUI OpenCV
distribution is declared; headless is not also requested. Supervision 0.19
introduced the ByteTrack arguments used by our wrapper; 0.31 removed ByteTrack.
The lock resolves 0.28.0: supervision 0.29/0.30 need pyDeprecate>=0.9, which
conflicts with RF-DETR 1.x's pyDeprecate<0.8. The resolved detector/tracker API
is exercised by tests. See the upstream [0.19 ByteTrack API](https://github.com/roboflow/supervision/blob/0.19.0/supervision/tracker/byte_tracker/core.py)
and [0.28 release metadata](https://pypi.org/pypi/supervision/0.28.0/json).

OpenCV 4.x and pygame both load SDL2 on the tested Mac: duplicate-class
warnings still occur. No crash was observed; the <5 bound does not prevent
these warnings. Calibration video decoding will move off OpenCV in a future
change. No training extra is requested. Weight files stay in RF-DETR's runtime
cache; only Nano, Small, Medium and Large are accepted by the adapter.

Primary licence sources: [RF-DETR](https://github.com/roboflow/rf-detr/blob/develop/LICENSE),
[supervision](https://github.com/roboflow/supervision/blob/0.27.0/LICENSE.md),
[PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE),
[OpenCV wrapper](https://github.com/opencv/opencv-python/blob/master/LICENSE.txt),
[OpenCV core](https://github.com/opencv/opencv/blob/4.x/LICENSE),
[scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING),
[SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt).

The opt-in Ultralytics adapters are disabled unless a caller deliberately
installs the AGPL-3.0 library and supplies weights. It is neither declared nor
locked nor installed by this project. Its code/weights/data are outside this
licence inventory. See [extract.md](extract.md).
