# pitch-replay, for basketball

Turns a basketball broadcast into a top-down replay: a dot for every player on a drawn court, one file per
possession, with the score, the clock and ESPN's play-by-play on screen.

This is the `basketball` branch of a fork of [Sujar-Henry/pitch-replay](https://github.com/Sujar-Henry/pitch-replay),
which does the same for soccer (European football) and is untouched on `main`. Here basketball replaces soccer. It was built on
Game 7 of the 2016 NBA Finals and has also been run on the 2025 NBA Cup final.

No footage, frames or model weights are included. Bring your own video; its rights are your responsibility.

![A possession of the 2025 NBA Cup final: named dots, 3-second trails and an orange ring on the player with the ball](docs/images/replay.png)

The same moment with floor control (C), the offence's spacing (S) and speeds (L):

![The same moment with the floor coloured by the nearest team, the Spurs' five outlined, and speeds in mph](docs/images/control.png)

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
| `mark` | Shows frames of the broadcast for you to click on every player's feet. See [marking players](docs/extract.md#marking-players) |
| `score` | Compares the tracking with your marks |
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
moments when the game clock ran, plus one second after it stopped. ESPN types plays in a second or two late while
the clock runs, and the replay corrects for that. While the broadcast showed something other than
the wide view, the replay says "camera was elsewhere".

## How good is it?

The first two columns are Game 7 of the 2016 Finals. Its settings were tuned on the 2nd quarter only, so the other
three are the fair test. The last column is the 2025 NBA Cup final, Spurs at Knicks, from a sharper 1080p video.

| | 2nd quarter | 1st, 3rd and 4th | 2025 Cup final |
| --- | --- | --- | --- |
| Live frames where the court was found | 96% | 96% | 90% |
| Possessions saved | 45 of 45 | 131 of 131 | 191 of 191 |
| Players tracked at a time, on average | 4.4 of 5 Warriors, 4.2 of 5 Cavaliers | 4.4 and 4.1 | 4.3 of 5 Spurs, 3.3 of 5 Knicks |
| ESPN shots with a shooter tracked within 4 feet | 70% of 46 | 78% of 119 (73%, 72% and 89% by quarter) | 68% of 204 (78% Spurs, 59% Knicks) |
| The same with the shots' locations swapped | 47% | 44% | 41% |
| Players marked by hand with a dot of their team within 4 feet | 84% of 243 | 87% of 661 | not marked |
| Dots with no marked player within 4 feet | 7% | 10% | not marked |
| Time the ball is shown | 39% | 45% | 63% |
| Of that, with the team on offence | 92% | 94% | 95% |
| Dots with a name | 14% | 13% | 42% |

The Cup final is only partly a fair test: two settings were chosen by looking at it. One is how a new track
tells the Knicks' black from the referees' grey; the other is ESPN's delay, 1.5 seconds there. The detector finds the
Knicks' black uniforms less often than the Spurs' grey ones, which is most of the gap between the two teams.

Every name in the samples looked at was right. The
[shot check](docs/extract.md#the-shot-check) explains the fourth and fifth rows, and
[marking players](docs/extract.md#marking-players) the next two. The marks are 100 frames from the whole game; they
also set where a player's feet are taken to be, so those two rows are not a fully independent test.

## Limits

- Feet hidden behind someone or under the score graphic are guessed from the player's height.
- A jumping player appears a few feet too far from the camera.
- A track can slip onto a teammate when two players cross, and players are often tracked in several pieces.
  Distances are per piece, not per player.
- Play text can be a few seconds early or late, because ESPN's delay varies from play to play.
- Only NBA courts are drawn. The measurements live in one place, `court_model.py`.

## Basketball compared with soccer

The original on `main` is for soccer (European football). Both versions work the same way: RF-DETR finds people in
the broadcast, their feet are mapped onto the playing surface, and the tracks are drawn as dots. Soccer is the easier
sport to track, mainly because its players are far apart and its ball is easy to see.

| | Basketball (this branch) | Soccer (`main`) |
| --- | --- | --- |
| Space between players | 10 players on 4,700 sq ft, about 470 each. Screens, post-ups and cuts mean players touch and cross all the time, so one box can cover two people, tracks slip between teammates and feet hide behind other players | 22 players on about 77,000 sq ft, about 3,500 each. Players are mostly far apart, so each box holds one person, their feet are in view and tracks rarely swap |
| Ball | Mostly held against a body, hidden by the defender or in the air on a shot, so it is often unseen and is drawn at its holder's feet. Passes and shots don't show as flights | A white ball on green grass, mostly on the ground and away from the players, so it is easy to see. Its place in the picture gives its place on the pitch, so its whole path can be drawn |
| Jumping | Shots, rebounds and blocks put players in the air, and a player in the air appears a few feet too far from the camera | Players are rarely off the ground for long |
| Referees | NBA referees wear grey, close to some uniforms. The Knicks' black needed a setting of its own in the Cup final | The laws make the referee wear colours unlike both teams' |
| What the camera shows | The wide camera holds the half court where play is, so most of the ten are in view: 4.3 and 3.3 of 5 on average in the Cup final | The main camera shows part of the pitch, so some of the 22 are off screen most of the time |
| Stoppages | The clock stops dozens of times a game. The replay keeps only live time and splits it into possessions with ESPN's play-by-play | Play runs for long stretches, and a clip is not split into possessions |
| Names | Ten players with large numbers, and ESPN lists the five on the floor, so a read number can be checked. 42% of dots got a name in the Cup final | No names are given |
| Checking the result | ESPN gives every shot's location, so `check` measures any game, and `mark` / `score` measure against your clicks | No event data is used to check it |
| Data without video | None. Every position comes from a broadcast | `import` reads open tracking data from Metrica and SkillCorner, so a replay needs no video at all |

In short, basketball is harder to track but easier to name and to check.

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
