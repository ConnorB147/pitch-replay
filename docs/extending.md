# Extending pitch-replay

Stages exchange BGR numpy images, dataframes and image-to-pitch homographies.
The examples below run in `tests/extract/test_extending.py`. Install the extract
extra for the first two. See [the tracking contract](tracking-format.md).

A detector accepts an iterable of `(window_relative_frame, BGR_image)` pairs.
Return one row per detection with the exact columns below; zero rows are valid.
Inject it with `ExtractConfig(detector=EmptyDetector(), mapper=...)`.

```python
import pandas as pd
from pitch_replay.extract.detect import DET_COLUMNS

class EmptyDetector:
    def detect(self, frames):
        for frame, image in frames:
            pass  # Replace with your permissively licensed detector.
        return pd.DataFrame(columns=DET_COLUMNS)
```

A mapper returns exactly one `FrameMapping` per window-relative frame. Never
return a guessed H as usable. This fixed-camera example requires a known H
mapping image pixels to pitch metres; it is unsuitable for a moving camera.
Pass `mapper=FixedMapper(H)` in `ExtractConfig`. Reset all smoothing at cuts.

```python
from pitch_replay.extract.calibration import FrameMapping

class FixedMapper:
    def __init__(self, H):
        self.H = H

    def map_frames(self, reader, segments):
        result = [FrameMapping(None, float('inf'), False)
                  for _ in range(reader.info.n_frames)]
        for sid, segment in enumerate(segments):
            if segment.usable:
                for f in range(segment.start_frame, segment.end_frame + 1):
                    result[f] = FrameMapping(self.H.copy(), 0., True, sid)
        return result
```

Stats consume a `Clip` and exclude unobserved rows and unusable frames. This
example counts visible people per frame, including zero-person frames. Call
it directly alongside `stats.summary(clip)`; it requires no models.

```python
import pandas as pd

def visible_counts(clip):
    rows = clip.frames
    measured = rows.observed & rows.frame.map(clip.usable) & rows.role.ne('ball')
    return (rows.loc[measured].groupby('frame').size()
            .reindex(range(clip.meta.n_frames), fill_value=0))
```

A renderer layer can subclass `Renderer`, call the shared drawing method,
and add pixels to its RGB result. Here is a marker at the centre spot. Use
`CentreMarker(clip).frame_image(frame, options)` in a custom display/export
loop. The stock CLI uses the stock renderer; there is no plugin registry.

```python
from pitch_replay.renderer import Renderer

class CentreMarker(Renderer):
    def frame_image(self, frame, opts):
        image = super().frame_image(frame, opts)
        x, y = map(round, self.pitch_to_px(0, 0, opts))
        image[max(0, y-2):y+3, max(0, x-2):x+3] = (255, 220, 60)
        return image
```
