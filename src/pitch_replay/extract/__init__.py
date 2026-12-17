"""Optional video extraction. Importing this guard never imports video models."""

import importlib.util


class ExtractNotInstalled(RuntimeError):
    """An optional extraction dependency is unavailable."""


def require_extract() -> None:
    if any(importlib.util.find_spec(name) is None for name in ("cv2", "torch", "rfdetr", "scipy")):
        raise ExtractNotInstalled('Install extraction support: pip install "pitch-replay[extract]"')
