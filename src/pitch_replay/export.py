"""Raw RGB pipe to an LGPL FFmpeg executable; publish output atomically."""
from collections.abc import Callable
from functools import lru_cache
import math
import os
from pathlib import Path
import subprocess
import tempfile

import imageio_ffmpeg

from .renderer import Renderer, RenderOptions
from .tracking import Clip


@lru_cache(maxsize=8)
def _check_ffmpeg(executable: str, modified: int) -> None:
    result = subprocess.run([executable, "-L"], capture_output=True, text=True, check=True)
    text = " ".join((result.stdout + result.stderr).split())
    if ("GNU Lesser General Public License" not in text or "--enable-gpl" in text
            or "--enable-nonfree" in text):
        raise RuntimeError("FFmpeg must be an LGPL build; run uv run python scripts/build_ffmpeg.py")
    result = subprocess.run([executable, "-encoders"], capture_output=True, text=True, check=True)
    if "libopenh264" not in result.stdout:
        raise RuntimeError("FFmpeg needs libopenh264; run uv run python scripts/build_ffmpeg.py")


def _ffmpeg_executable() -> str:
    cached = Path(".pitch-replay-cache/ffmpeg/bin/ffmpeg").resolve()
    if not os.environ.get("IMAGEIO_FFMPEG_EXE") and cached.is_file():
        os.environ["IMAGEIO_FFMPEG_EXE"] = str(cached)
    try:
        executable = imageio_ffmpeg.get_ffmpeg_exe()
        _check_ffmpeg(executable, Path(executable).stat().st_mtime_ns)
        return executable
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("Cannot run FFmpeg; run uv run python scripts/build_ffmpeg.py") from exc


def render_video(clip: Clip, out_path: Path, opts: RenderOptions | None = None,
                 start_s: float = 0.0, end_s: float | None = None,
                 progress: Callable[[int, int], None] | None = None) -> Path:
    opts = opts if opts is not None else RenderOptions()
    if opts.width <= 0 or opts.height <= 0 or opts.width % 2 or opts.height % 2:
        raise ValueError("video dimensions must be positive and even")
    if not math.isfinite(start_s) or (end_s is not None and not math.isfinite(end_s)):
        raise ValueError("time window must be finite")
    first = max(0, math.ceil(start_s * clip.meta.fps - 1e-7))
    stop = min(clip.meta.n_frames, math.ceil(end_s * clip.meta.fps - 1e-7)) if end_s is not None else clip.meta.n_frames
    total = stop - first
    if total <= 0:
        raise ValueError("nothing to render")
    executable = _ffmpeg_executable()
    renderer = Renderer(clip)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{out_path.stem}.", suffix=".partial.mp4", dir=out_path.parent)
    os.close(fd)
    temp_path = Path(temporary)
    # OpenH264 has no CRF mode. Fixed QP 16 is the closest non-GPL software path.
    command = [executable, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pixel_format", "rgb24", "-video_size", f"{opts.width}x{opts.height}",
               "-framerate", str(clip.meta.fps), "-i", "pipe:0", "-an", "-c:v", "libopenh264",
               "-rc_mode", "off", "-qmin", "16", "-qmax", "16", "-allow_skip_frames", "0",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4", str(temp_path)]
    process = None
    try:
        # A file avoids pipe-buffer deadlocks even if the encoder is very noisy.
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
            try:
                for i, frame in enumerate(range(first, stop), 1):
                    process.stdin.write(renderer.frame_image(frame, opts).tobytes())
                    if progress is not None:
                        progress(i, total)
                process.stdin.close()
            except BrokenPipeError:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass
            code = process.wait()
            if code:
                errors.seek(0, os.SEEK_END)
                errors.seek(max(0, errors.tell() - 4096))
                tail = errors.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"ffmpeg failed ({code}): {tail}")
        temp_path.replace(out_path)
        return out_path
    finally:
        if process is not None:
            if process.poll() is None:
                process.kill()
                process.wait()
            if process.stdin and not process.stdin.closed:
                process.stdin.close()
        temp_path.unlink(missing_ok=True)
