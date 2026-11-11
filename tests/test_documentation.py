from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_stale_implementation_report_removed():
    assert not (ROOT / "docs/implementation-report.md").exists()


def test_dependency_docs_match_stock_ffmpeg_policy():
    for name in ("README.md", "docs/dependencies.md"):
        text = (ROOT / name).read_text()
        assert "separate program" in text and "GPL" in text
        assert "scripts/build_ffmpeg.py" not in text
        assert "redistribut" in text.lower()
