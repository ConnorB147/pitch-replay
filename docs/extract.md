# From broadcast to possessions

`pitch-replay extract` goes through these steps. The first two need the pictures and are slow, so their results are
saved in `build/cache` (change it with `--cache`). Everything after them takes about ten minutes for a whole game.

1. **Read the clock** (`game_clock.py`). The digits on the score graphic are matched against examples from the same
   video. A frame is live while the clock runs, and for one second after it stops.
2. **Look at every live frame** (`observe.py`).
   - Find the court (`court_mapping.py`): match painted details with frames placed by hand, then line the drawn
     court up with the painted lines. Between full matches, every 15 frames, the camera's movement is followed. A
     frame with no match, such as a close-up, has no court.
   - Find people and the ball (`detect.py`) with RF-DETR nano, a general detector.
   - Read jersey numbers (`uniforms.py`) with EasyOCR, if it is installed, on clearly visible players. A number
     counts only near the middle of the player and on their own team's colour.
3. **Split into possessions** (`espn.py`, `pipeline.py`) by matching the clock with ESPN's play-by-play. In the test
   game ESPN logged a play about 2.5 seconds late when the clock kept running, and exactly when the play stopped the
   clock. Splits and play text are moved to match (`LOG_DELAY_S`).
4. **Track** (`players.py`). Boxes are linked from frame to frame in feet on the court, so the camera's panning
   doesn't matter. Uniform colours decide the team. No more than five per team and three referees are kept, the
   surest first. People on the bench, and anyone seen for less than a second, are dropped.
5. **Name** the stretches of track where a number was read, and find **who has the ball** (`ball.py`).

The graphics card is used when there is one; `--device cpu` forces the processor. Detector weights are downloaded
on first use.

## Setting up another game

Each video needs one calibration file, like `calibrations/2016_finals_game_7.json`. Frame numbers count from 0.

| Field | Meaning |
| --- | --- |
| `clicked` | Pixels of court landmarks in one clear frame of each end. The names are in `court_model.landmarks()` |
| `derived` | Midcourt frames it can place by itself from the clicked ones |
| `graphics` | Boxes around anything that stays still on screen, such as the score graphic and the network's logo |
| `lens_k` | Curvature of the lens |
| `clock` | Boxes around the period and the time, and frames whose reading you type in. Together they must show every digit |
| `uniforms` | Jersey and shorts colour of each team and the referees, as they look in the video |
| `colours` | Colour of each team's dots |
| `espn_event` | ESPN's game id, from the address of its game page |
| `attacks_left_first` | `home` or `away`: the team that shoots at the left basket in the first half |
| `n_frames` | Length of the video, so the file can't be used with a different one |

Check the court before extracting. The lines should sit on the painted ones:

```sh
pitch-replay court GAME.mp4 --calibration MINE.json -o build/check.mp4 --start 1225 --end 1285
```

## The shot check

`pitch-replay check` uses ESPN's shot locations, which nothing else in the project does. A shot counts as found when
a player of the shooting team was tracked within 4 feet of ESPN's spot during the 3 seconds before it landed or
missed, which is ESPN's time corrected for the delay above.
Players are often near the basket anyway, so the same question is asked with the shots' locations swapped among
themselves. Good tracking finds at least 75% of the shots and clearly beats the swapped version.
