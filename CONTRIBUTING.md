# Contributing

```sh
pip install -e ".[dev,extract]"
SDL_VIDEODRIVER=dummy pytest -q
pytest -q -m models     # downloads detector weights
```

Extraction tests are skipped when OpenCV is missing. The viewer must keep working without the `extract` extra.

Write a failing test before changing behaviour, then run the whole suite. Tests draw what they need; they never use
broadcast pictures.

Never commit footage, frames, rendered clips, model weights or downloaded play-by-play. Put local experiments in
`build/`, which git ignores.

No imported Python dependency may be GPL or AGPL, including optional ones. LGPL is fine. FFmpeg runs as a separate
program; see [docs/dependencies.md](docs/dependencies.md).
