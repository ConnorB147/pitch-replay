import pytest

from pitch_replay.renderer import RenderOptions
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import save_clip
from pitch_replay.viewer import run_viewer


@pytest.fixture
def folders(tmp_path, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    result = [tmp_path / name for name in ("001", "002")]
    for seed, folder in enumerate(result):
        save_clip(synthetic_clip(1, seed=seed), folder)
    return result


def test_plays(folders):
    run_viewer(folders, max_frames=5)


def test_every_key_mouse_and_resize(folders, monkeypatch):
    import pygame

    opts = RenderOptions(width=640, height=360)
    events = [pygame.event.Event(pygame.KEYDOWN, key=getattr(pygame, f"K_{name}"))
              for name in "SPACE RIGHT LEFT UP DOWN r l c s t h n p n".split()]
    events += [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(0, 0)),
               pygame.event.Event(pygame.VIDEORESIZE, w=800, h=450)]
    monkeypatch.setattr(pygame.event, "get", lambda: events)
    titles = []
    monkeypatch.setattr(pygame.display, "set_caption", titles.append)
    run_viewer(folders, opts, max_frames=1)
    assert [title[-3:] for title in titles] == ["001", "002", "001", "002"]
    assert (opts.width, opts.height, opts.labels, opts.heatmap) == (800, 450, "speed", "home")
    assert opts.control and opts.spacing and opts.trails and not pygame.display.get_init()
