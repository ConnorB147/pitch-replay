# File format, version 2

One folder per possession, named after its number, period, starting clock and offence, e.g. `047_q2_1141_cle`.
Version 1 was football, in metres, and is refused.

Positions are feet from the centre of the floor. x runs from -47 (left baseline) to 47, y from -25 (far sideline)
to 25 (the camera's side). Frames count from 0 and cover only the live part of the video.

## clip.json

| Field | Meaning |
| --- | --- |
| `fps` | Frames per second |
| `home`, `away` | `name` and `colour` ("#RRGGBB") of each team |
| `source` | Where the data came from |
| `number`, `period` | Possession number, counting from 1 over the game, and its period (5 is the first overtime) |
| `offence`, `attacks` | `home` or `away`, and the side it shoots at, `left` or `right` |
| `events` | In order, the first at frame 0: the latest ESPN play (`text`), the score after it, and the ten players on the floor (`home_five`, `away_five`) |
| `names` | track_id to jersey `number` and `name`, for tracks whose jersey was readable |
| `source_video`, `lens_k` | The video, and the lens curvature removed before `court_to_image` applies |
| `format_version` | 2 |

## frames.parquet

One row per person or ball and frame.

| Column | Type | Meaning |
| --- | --- | --- |
| `frame` | int32 | |
| `track_id` | int32 | Unique within the possession; 0 is the ball |
| `role` | string | `home`, `away`, `referee` or `ball` |
| `x`, `y` | float32 | Feet. The ball is where the player holding it is |
| `observed` | bool | False where the position was filled in between two sightings |
| `confidence` | float32 | 0 to 1; 0 where not observed |

## timeline.parquet

One row per frame.

| Column | Type | Meaning |
| --- | --- | --- |
| `frame`, `video_frame` | int32 | Number in this file and in the video |
| `clock_s` | float32 | Seconds left in the period |
| `polygon` | list | x, y, x, y... corners of the floor in view, or null when the court wasn't shown |
| `court_to_image` | list | 3×3 mapping from feet to straightened video pixels, row by row, or null |
