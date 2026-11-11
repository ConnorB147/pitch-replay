# Tracking format, version 1

A clip is a folder containing `match.json` and `frames.parquet`. The JSON
contains `format_version` (currently 1), `fps`, `n_frames`, `source`, `home`
and `away` (each with `name` and hexadecimal `colour`), `pitch_length` and
`pitch_width` in metres, and `segments`. A segment has `start_frame`,
`end_frame` (both inclusive), and `usable`. Empty segments mean all frames
are usable; frames inside an unusable segment are excluded from statistics.
Frames outside listed segments remain usable. Default dimensions are 105 × 68.
The duration is n_frames / fps, including frames with no objects.

The Parquet table has these columns, in order:

| Column | Type | Meaning |
| --- | --- | --- |
| frame | int32 | Zero-based frame, less than n_frames |
| t | float64 | Seconds from the start of the clip |
| track_id | int32 | Object identity within this clip |
| role | string | home, away, referee, ball or unknown |
| x | float32 | Metres along the pitch length |
| y | float32 | Metres across the pitch width |
| observed | bool | Whether the object was measured in this frame |
| confidence | float32 | Producer confidence, usually 0 to 1 |

The origin is the centre spot. Default x bounds are −52.5 to 52.5 and y
bounds are −34 to 34. No team direction is implied. Rows sort by frame and
track_id, and each pair must be unique. Coordinates must be finite. A
zero-row table retains all columns and types. Missing frames are valid.

Unobserved rows carry the last known position. They draw as faded hollow
dots, have no label, and contribute to no speed, distance, possession,
heatmap or team hull. Never interpret carried positions as measurements.
Speed and distance also exclude missing-frame gaps and unusable segments.
Statistics describe tracks **while on screen**, not full-match performance.

`observed` accepts booleans or exact numeric 0/1; strings and nulls are
rejected. Frame and track IDs must be integral, non-null, and in int32 range
before conversion, so fractional values and overflow cannot create valid IDs.

Readers reject unsupported format versions, missing columns, invalid roles,
nonfinite coordinates, duplicate keys and out-of-range frames with
`TrackingFormatError`. Producers should create a new `Clip` after changing
rows: its frame index is built once at construction. Incompatible future
schema changes will increment `format_version`; consumers must explicitly
support that version before loading it.
