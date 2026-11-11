from pathlib import Path
import subprocess

import imageio_ffmpeg
import pytest

from pitch_replay.export import render_video
from pitch_replay.renderer import RenderOptions
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import Clip
from test_tracking import meta, rows


def opts(**kwargs):
    return RenderOptions(width=320, height=180, **kwargs)


def test_writes_expected_frame_count(tmp_path):
    out = render_video(synthetic_clip(2), tmp_path / "out.mp4", opts())
    assert out.exists()
    assert imageio_ffmpeg.count_frames_and_secs(str(out))[0] == 50


def test_window_subset(tmp_path):
    out = render_video(synthetic_clip(2), tmp_path / "out.mp4", opts(), .4, 1.2)
    assert imageio_ffmpeg.count_frames_and_secs(str(out))[0] == 20


def test_odd_size_raises(tmp_path):
    with pytest.raises(ValueError, match="even"):
        render_video(synthetic_clip(1), tmp_path / "out.mp4", RenderOptions(width=321, height=180))


def test_empty_window_raises(tmp_path):
    with pytest.raises(ValueError, match="nothing to render"):
        render_video(synthetic_clip(1), tmp_path / "out.mp4", opts(), 1, 1)


def test_empty_clip_with_frames_renders(tmp_path):
    out = render_video(Clip(meta(), rows([])), tmp_path / "out.mp4", opts())
    assert imageio_ffmpeg.count_frames_and_secs(str(out))[0] == 10


def test_progress_called(tmp_path):
    calls = []
    render_video(synthetic_clip(.2), tmp_path / "out.mp4", opts(), progress=lambda i, n: calls.append((i, n)))
    assert calls == [(i, 5) for i in range(1, 6)]


def test_ffmpeg_failure_has_stderr_and_no_partial_file(tmp_path, monkeypatch):
    executable = tmp_path / "fake-ffmpeg"
    executable.write_text('#!/bin/sh\ncase "$1" in -L) echo "GNU Lesser General Public License"; exit 0;; -encoders) echo "libopenh264"; exit 0;; esac\necho "encoder exploded" >&2\nexit 1\n')
    executable.chmod(0o755)
    monkeypatch.setenv("IMAGEIO_FFMPEG_EXE", str(executable))
    out = tmp_path / "out.mp4"
    with pytest.raises(RuntimeError, match="encoder exploded"):
        render_video(synthetic_clip(1), out, opts())
    assert not out.exists()
    assert not list(tmp_path.glob("*.partial*"))


def test_encoder_licence_is_lgpl(tmp_path):
    render_video(synthetic_clip(.08), tmp_path / "out.mp4", opts())
    result = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-L"], capture_output=True, text=True, check=True)
    assert "GNU Lesser General Public License" in " ".join(result.stdout.split())
    assert "--enable-gpl" not in result.stderr


def test_failed_export_preserves_existing_destination(tmp_path, monkeypatch):
    out = tmp_path / "out.mp4"
    out.write_bytes(b"existing video")
    def fail(*args):
        raise RuntimeError("renderer failed")
    monkeypatch.setattr("pitch_replay.export.Renderer.frame_image", fail)
    with pytest.raises(RuntimeError, match="renderer failed"):
        render_video(synthetic_clip(.08), out, opts())
    assert out.read_bytes() == b"existing video"
