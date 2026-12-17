# pitch-replay, for basketball

Turns a basketball broadcast into a top-down replay: a dot for every player on a drawn court, one file per
possession, with the score, the clock and ESPN's play-by-play on screen.

This is the `basketball` branch of a fork of [Sujar-Henry/pitch-replay](https://github.com/Sujar-Henry/pitch-replay),
which does the same for football and is untouched on `main`. Here basketball replaces football. It has been built
and tested on one game so far: Game 7 of the 2016 NBA Finals.

No footage, frames or model weights are included. Bring your own video; its rights are your responsibility.

## Try it without a video

Python 3.11 or newer:

```sh
git clone -b basketball https://github.com/ConnorB147/pitch-replay.git
cd pitch-replay
pip install -e ".[dev]"
pitch-replay demo
```

This plays a made-up possession.

## Use it on a game

```sh
pip install -e ".[dev,extract]"
pitch-replay extract GAME.mp4 --calibration calibrations/2016_finals_game_7.json -o build/game --period 2
pitch-replay view build/game
pitch-replay render build/game/047_q2_1141_cle -o build/one.mp4 --side-by-side
pitch-replay stats build/game/047_q2_1141_cle
pitch-replay check build/game --calibration calibrations/2016_finals_game_7.json
```

| Command | What it does |
| --- | --- |
| `extract` | Saves one folder per possession, and lists possessions the wide camera never showed. `--period 2` picks a quarter (repeat it for several), `--until 600` stops each period at 10:00 |
| `view` | Plays one possession, or every possession in a game folder |
| `render` | Saves an MP4 of one possession, or of every possession in a game folder. `--side-by-side` adds the broadcast |
| `stats` | Prints each tracked player's distance, top speed and time in view, and the offence's usual spacing |
| `check` | Compares the tracking with ESPN's shot locations |
| `court` | Draws the court lines over the video, to check a new game's calibration |
| `demo` | Plays a made-up possession |

`extract` needs roughly an hour and a half for a whole game on an Nvidia graphics card. It saves its progress, so a
stopped run carries on, and later runs take minutes. [docs/extract.md](docs/extract.md) explains each step and how
to set up another game.

Jersey numbers are read with EasyOCR, which is a separate install because it brings a second copy of OpenCV:

```sh
pip install --no-deps easyocr
pip install pyyaml pillow scikit-image python-bidi shapely pyclipper ninja
```

Without it everything else works, and no dot gets a name.

## Window controls

| Key | Action |
| --- | --- |
| N / P | Next / previous possession |
| Space | Pause |
| Left / Right | Back / forward 2 seconds |
| Up / Down | Faster / slower |
| R | Restart |
| L | Labels: names, speed (mph), off |
| C | Colour the floor by the team with the nearest player |
| S | Outline the offence's five players |
| H | Heatmap of where a team plays on offence: off, home, away |
| T | Trails of the last 3 seconds |
| Click | Select a player to see their speed |
| Esc | Quit |

## What is on screen

- **Dots.** A hollow dot is a player who went unseen for a second or more, at an estimated position. Someone seen
  for less than a second gets no dot, and referees are not shown. Dark parts of the floor were out of view.
- **Names.** A dot is named only where its jersey number was read at least three times in a row and belongs to one
  of the five ESPN has on the floor. ESPN's five for each team are always listed beside the court.
- **Ball.** An orange ring marks who has it, only while that is clear. A player seen with the ball before and after
  a gap of up to 2 seconds keeps it in between. `extract --ball-confidence 0.3` shows it less often but more
  reliably. No statistic uses it.
- **Spacing.** The area inside the fence around the offence's five players, only when all five are tracked.
- **Floor control.** Each square foot goes to the team with the nearest player. Speed and direction don't count.
- **Speed.** Measured over 0.6 seconds, and only between real sightings.

A possession lasts until the other team gets the ball, so an offensive rebound continues it. A file holds only the
moments when the game clock ran, plus one second after it stopped. ESPN types plays in about 2.5 seconds late while
the clock runs, and the replay corrects for that. While the broadcast showed something other than
the wide view, the replay says "camera was elsewhere".

## How good is it?

Measured on the test game. The settings were tuned on the 2nd quarter only, so the other three are the fair test.

| | 2nd quarter | 1st, 3rd and 4th |
| --- | --- | --- |
| Live frames where the court was found | 96% | 96% |
| Possessions saved | 45 of 45 | 131 of 131 |
| Players tracked at a time, on average | 4.4 of 5 Warriors, 4.2 of 5 Cavaliers | 4.4 and 4.1 |
| ESPN shots with a shooter tracked within 4 feet | 76% of 46 | 76% of 119 (68%, 75% and 87% by quarter) |
| The same with the shots' locations swapped | 45% | 43% |
| Time the ball is shown | 37% | 44% |
| Of that, with the team on offence | 93% | 93% |
| Dots with a name | 14% | 13% |

Every name in the samples looked at was right. The
[shot check](docs/extract.md#the-shot-check) explains the fourth and fifth rows.

## Limits

- Feet hidden behind someone or under the score graphic are guessed from the player's height.
- A jumping player appears a few feet too far from the camera.
- A track can slip onto a teammate when two players cross, and players are often tracked in several pieces.
  Distances are per piece, not per player.
- Play text can be a few seconds early or late, because ESPN's delay varies from play to play.
- Only NBA courts are drawn. The measurements live in one place, `court_model.py`.

## Development

```sh
SDL_VIDEODRIVER=dummy pytest -q      # add -m models to run the detector too
```

The tests make their own small videos and need no weights, footage, network or GPU. See
[CONTRIBUTING.md](CONTRIBUTING.md), the [file format](docs/tracking-format.md) and the
[dependency licences](docs/dependencies.md).

## Licence

MIT, as the original. Video export runs FFmpeg as a separate program; the copy that comes with `imageio-ffmpeg` is
a GPL build, so anyone redistributing it must follow that licence or supply their own build.
