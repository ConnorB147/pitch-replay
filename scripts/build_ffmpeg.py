"""Build a local LGPL-only FFmpeg + BSD OpenH264. Requires a C/C++ toolchain and make.

Run with uv run python scripts/build_ffmpeg.py. All sources, notices, logs and
binaries stay in the ignored .pitch-replay-cache/ffmpeg directory. No system install.
"""
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from urllib.request import urlopen

SOURCES = {
    "pkgconf-2.3.0": ("https://distfiles.dereferenced.org/pkgconf/pkgconf-2.3.0.tar.xz",
                       "3a9080ac51d03615e7c1910a0a2a8df08424892b5f13b0628a204d3fcce0ea8b"),
    "openh264-2.6.0": ("https://codeload.github.com/cisco/openh264/tar.gz/refs/tags/v2.6.0",
                        "558544ad358283a7ab2930d69a9ceddf913f4a51ee9bf1bfb9e377322af81a69"),
    "ffmpeg-9.0": ("https://ffmpeg.org/releases/ffmpeg-9.0.tar.xz",
                    "7f607a00dd0d28a729d5a4811205812eef01cf6ef6155025febb6f36a9062d52"),
}


def main():
    root = (Path.cwd() / ".pitch-replay-cache/ffmpeg").resolve()
    executable = root / "bin/ffmpeg"
    if executable.exists():
        check = subprocess.run([str(executable), "-L"], capture_output=True, text=True)
        if check.returncode == 0 and "GNU Lesser General Public License" in " ".join(check.stdout.split()) and "--enable-gpl" not in check.stderr:
            print(f"Ready: {executable} (existing LGPL build)")
            return
    sources = root / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PKG_CONFIG_PATH"] = str(root / "lib/pkgconfig")
    env["PKG_CONFIG_ALLOW_SYSTEM_CFLAGS"] = "1"
    env["PKG_CONFIG_ALLOW_SYSTEM_LIBS"] = "1"
    jobs = str(min(8, os.cpu_count() or 2))
    with (root / "build.log").open("a") as log:
        def run(command, cwd):
            print("Building:", " ".join(command), flush=True)
            try:
                subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            except subprocess.CalledProcessError as exc:
                raise SystemExit(f"Build failed; see {root / 'build.log'}") from exc

        for name, (url, digest) in SOURCES.items():
            suffix = ".tar.gz" if "openh264" in name else ".tar.xz"
            archive = sources / (name + suffix)
            if not archive.exists():
                print(f"Downloading {name}", flush=True)
                with urlopen(url, timeout=120) as response:
                    archive.write_bytes(response.read())
            if sha256(archive.read_bytes()).hexdigest() != digest:
                raise SystemExit(f"Checksum mismatch: {archive}; delete it and retry")
            directory = sources / name
            if not directory.exists():
                with tarfile.open(archive) as tar:
                    tar.extractall(sources, filter="data")
            if name.startswith("pkgconf"):
                if (root / "bin/pkgconf").exists():
                    continue
                run(["./configure", f"--prefix={root}", "--disable-shared", "--enable-static"], directory)
                run(["make", "-j" + jobs], directory)
                run(["make", "install"], directory)
            elif name.startswith("openh264"):
                (directory / "openh264-static.pc").unlink(missing_ok=True)
                linker = ["STATIC_LDFLAGS=-lc++"] if sys.platform == "darwin" else []
                run(["make", "-j" + jobs, "ENABLE_ASM=No", "BUILDTYPE=Release", f"PREFIX={root}", *linker, "install-static"], directory)
            else:
                run(["./configure", f"--prefix={root}", "--disable-gpl", "--disable-nonfree",
                     "--disable-autodetect", "--disable-doc", "--disable-debug", "--disable-everything",
                     "--disable-x86asm", "--enable-ffmpeg", "--enable-swscale", "--enable-avfilter",
                     "--enable-pthreads", "--enable-libopenh264", f"--pkg-config={root / 'bin/pkgconf'}",
                     "--pkg-config-flags=--static", "--enable-protocol=file,pipe",
                     "--enable-demuxer=mov,rawvideo", "--enable-muxer=mp4,null",
                     "--enable-decoder=h264,rawvideo", "--enable-parser=h264",
                     "--enable-encoder=libopenh264,wrapped_avframe",
                     "--enable-filter=scale,format,null,buffer,buffersink"], directory)
                run(["make", "-j" + jobs], directory)
                run(["make", "install"], directory)
    licence = subprocess.check_output([str(root / "bin/ffmpeg"), "-L"], stderr=subprocess.DEVNULL, text=True)
    if "GNU Lesser General Public License" not in " ".join(licence.split()):
        raise SystemExit("Unexpected FFmpeg licence; build rejected")
    print(f"Ready: {root / 'bin/ffmpeg'} (LGPL, OpenH264)")


if __name__ == "__main__":
    main()
