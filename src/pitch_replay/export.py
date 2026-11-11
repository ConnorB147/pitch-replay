"""Raw RGB pipe to an FFmpeg executable from imageio-ffmpeg; publish output atomically."""
from collections.abc import Callable
import os
from pathlib import Path
import subprocess
import tempfile

import imageio_ffmpeg

from .renderer import Renderer, RenderOptions
from .tracking import Clip, frame_range


def _ffmpeg_executable() -> str:
    # imageio-ffmpeg honours IMAGEIO_FFMPEG_EXE without modifying the environment.
    return imageio_ffmpeg.get_ffmpeg_exe()


def render_video(clip: Clip, out_path: Path, opts: RenderOptions | None = None,
                 start_s: float = 0.0, end_s: float | None = None,
                 progress: Callable[[int, int], None] | None = None) -> Path:
    opts = opts if opts is not None else RenderOptions()
    if opts.width <= 0 or opts.height <= 0 or opts.width % 2 or opts.height % 2:
        raise ValueError("video dimensions must be positive and even")
    first, stop = frame_range(clip.meta.n_frames, clip.meta.fps, start_s, end_s)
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
    command = [executable, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pixel_format", "rgb24", "-video_size", f"{opts.width}x{opts.height}",
               "-framerate", str(clip.meta.fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
               "-crf", "16", "-preset", "medium",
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
