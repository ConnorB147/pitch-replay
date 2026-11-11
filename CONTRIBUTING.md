# Contributing

Use Python 3.12 and uv from the repository root:

```sh
uv venv --python 3.12
uv pip install -e ".[dev,extract]"
SDL_VIDEODRIVER=dummy uv run --extra extract pytest -q
uv run --extra extract pytest -q -m models
uv run pytest -q -m network
```

Models and network tests are opt-in; ordinary tests need no weights, footage,
network or GPU. Model tests use CPU. For the viewer-only environment install
`.[dev]`; extraction tests are not collected when OpenCV is absent. The base
package and original viewer commands must stay independent of extraction
imports. See README troubleshooting for hidden editable-install `.pth` files.

Write a failing behaviour test before changing code, then run it and the whole
suite. Keep stages small with the documented arrays/dataframe interfaces.
Test empty tables, missing balls, unusable spans and segment boundaries.
Renderer and HUD stats must retain the tracking-format visibility semantics.

Project licence: MIT. No imported Python dependency under AGPL or GPL,
including optional extras; verify current package licence files, code, weights
and training data separately. LGPL is allowed. Never declare ultralytics in
project dependencies or the lock. Explicit user-supplied adapters import it
only when requested. FFmpeg is a separate program; its bundled GPL build has
redistribution requirements described in docs/dependencies.md.

Do not commit footage, frames, model weights, trademarks or derived third-party
artifacts without clear redistribution rights. Use generated synthetic fixtures
and put local experiments in ignored build/. Bring your own clips. See
[extension examples](docs/extending.md) and [tracking contract](docs/tracking-format.md).
