import argparse
from pathlib import Path
import tomllib

from pitch_replay.cli import _parser

ROOT = Path(__file__).resolve().parents[1]


def test_dependency_docs_explain_the_separate_ffmpeg_program():
    for name in ("README.md", "docs/dependencies.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "separate program" in text.replace("\n", " ") and "GPL" in text and "redistribut" in text.lower()


def test_only_one_opencv_is_declared():
    extract = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]["extract"]
    assert [d for d in extract if d.startswith("opencv")] == ["opencv-python>=4.10,<5"]


def test_readme_lists_every_command():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    commands = next(a for a in _parser()._actions if isinstance(a, argparse._SubParsersAction)).choices
    assert all(f"| `{command}` |" in readme for command in commands)
