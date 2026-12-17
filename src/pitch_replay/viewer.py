"""Resizable window that plays possessions with the shared renderer."""

import os
from pathlib import Path

from . import stats
from .playback import Playback
from .renderer import LABELS, Renderer, RenderOptions
from .tracking import load_clip

KEYS = "N/P possession   space pause   arrows seek and speed   L names/speed   C control   S spacing   H heatmap   T trails"


def run_viewer(folders: list[Path], opts: RenderOptions | None = None, max_frames: int | None = None) -> None:
    """Play a list of possession folders, starting with the first. N and P move between them."""
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    opts = opts if opts is not None else RenderOptions(width=1600, height=900)
    opts.hint = KEYS
    heat = None

    def open_clip(index):
        clip = load_clip(folders[index])
        opts.selected_track = None
        pygame.display.set_caption(f"pitch-replay: {Path(folders[index]).name}")
        return Playback(clip.n_frames, clip.meta.fps), Renderer(clip, heat)

    pygame.display.init()
    try:
        screen = pygame.display.set_mode((opts.width, opts.height), pygame.RESIZABLE)
        index = 0
        playback, renderer = open_clip(index)
        clock = pygame.time.Clock()
        drawn = 0
        running = True
        while running and (max_frames is None or drawn < max_frames):
            dt = clock.tick(60) / 1000
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE:
                    screen = pygame.display.set_mode((max(1, event.w), max(1, event.h)), pygame.RESIZABLE)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    opts.selected_track = renderer.track_at_px(playback.frame, *event.pos, opts)
                elif event.type == pygame.KEYDOWN:
                    key = event.key
                    if key == pygame.K_ESCAPE:
                        running = False
                    elif key in (pygame.K_n, pygame.K_p):
                        index = (index + (1 if key == pygame.K_n else -1)) % len(folders)
                        speed = playback.speed
                        playback, renderer = open_clip(index)
                        playback.set_speed(speed)
                    elif key == pygame.K_SPACE:
                        playback.toggle_pause()
                    elif key in (pygame.K_LEFT, pygame.K_RIGHT):
                        playback.seek(-2 if key == pygame.K_LEFT else 2)
                    elif key == pygame.K_UP:
                        playback.faster()
                    elif key == pygame.K_DOWN:
                        playback.slower()
                    elif key == pygame.K_r:
                        playback.restart()
                    elif key == pygame.K_l:
                        opts.labels = LABELS[(LABELS.index(opts.labels) + 1) % len(LABELS)]
                    elif key == pygame.K_c:
                        opts.control = not opts.control
                    elif key == pygame.K_s:
                        opts.spacing = not opts.spacing
                    elif key == pygame.K_t:
                        opts.trails = not opts.trails
                    elif key == pygame.K_h:
                        if heat is None:  # reads every possession, so only when first asked for
                            clips = [load_clip(folder) for folder in folders]
                            heat = {role: stats.offence_heatmap(clips, role) for role in stats.TEAMS}
                            renderer.heat = heat
                        states = (None, "home", "away")
                        opts.heatmap = states[(states.index(opts.heatmap) + 1) % len(states)]
            if not running:
                break
            opts.width, opts.height = screen.get_size()
            rgb = renderer.frame_image(playback.frame, opts)
            screen.blit(pygame.image.frombuffer(rgb, (opts.width, opts.height), "RGB"), (0, 0))
            pygame.display.flip()
            drawn += 1
            playback.tick(dt)
    finally:
        pygame.display.quit()
