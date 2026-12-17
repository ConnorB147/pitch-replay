import json

import imageio_ffmpeg
import pytest

from pitch_replay.cli import main
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import load_clip, save_clip


@pytest.fixture
def game(tmp_path):
    for name in ("001_q1", "002_q1"):
        save_clip(synthetic_clip(0.2), tmp_path / "game" / name)
    return tmp_path / "game"


def test_demo_saves_a_possession(tmp_path):
    assert main(["demo", "--no-view", "-o", str(tmp_path)]) == 0
    assert load_clip(tmp_path).n_frames == 240


def test_stats_prints_json_for_every_possession(game, capsys):
    assert main(["stats", str(game)]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 2


def test_render_writes_one_video_per_possession(game, tmp_path):
    options = ["--size", "320x180", "--trails", "--spacing", "--control", "--labels", "speed"]
    assert main(["render", str(game), "-o", str(tmp_path / "videos"), *options]) == 0
    assert sorted(p.name for p in (tmp_path / "videos").iterdir()) == ["001_q1.mp4", "002_q1.mp4"]
    assert main(["render", str(game / "001_q1"), "-o", str(tmp_path / "one.mp4"), *options]) == 0
    assert imageio_ffmpeg.count_frames_and_secs(str(tmp_path / "one.mp4"))[0] == 6


@pytest.mark.parametrize("arguments", [
    ["stats", "missing"], ["render", "missing", "-o", "x.mp4"], ["render", "missing", "-o", "x.mp4", "--size", "3x3"],
    ["extract", "missing.mp4", "--calibration", "x.json", "-o", "x"], ["no-such-command"],
])
def test_mistakes_print_one_line_and_return_2(arguments, capsys):
    assert main(arguments) == 2
    error = capsys.readouterr().err
    assert len(error.splitlines()) == 1 and "Traceback" not in error
