# Extract a broadcast clip

Bring your own clip and check its terms. No footage, fetched-video script,
model weights or third-party frames ship in this repository. Keep private
outputs under the ignored `build/` directory. Start with one continuous
main-camera wide shot; close-ups, graphics and replays often cannot be mapped.

Install on Python 3.12:

```sh
uv pip install -e ".[dev,extract]"
uv run --extra extract pitch-replay calibrate YOUR_CLIP.mp4 -o build/calibration.json --every 4
uv run --extra extract pitch-replay extract YOUR_CLIP.mp4 -o build/tracking --calibration build/calibration.json
uv run pitch-replay view build/tracking
uv run pitch-replay stats build/tracking
uv run --extra extract pitch-replay render build/tracking -o build/side.mp4 --side-by-side
```

`uv run --extra extract` keeps the optional environment when uv synchronizes.
The install command above also supports `uv run --no-sync ...` afterwards.
If this Mac hides editable-install `.pth` files, use `uv run --no-editable
--extra extract ...`; pytest has `pythonpath = ["src"]` for the same reason.

## Calibration

Select a landmark on the right-hand diagram, then its corresponding pixel on
the video. Place at least four noncollinear points on each keyframe; use more
points spread over the visible pitch. The yellow projected template and metre
residual show the fit. Four points can fit exactly even when clicked wrongly:
check the template against several lines. Aliases share a diagram dot.

**Top = far touchline = negative y; bottom = near touchline = positive y.**
Left/right describe the diagram, not a fixture's home team or attacking direction.
The centre spot is (0, 0). `top` box corners have negative y, `bottom` positive y.
Regulation markings keep their dimensions on a resized pitch; only pitch bounds
and each goal line move. The default 32-keypoint adapter order is explicitly
listed in `extract/auto_pitch.py` as names from this same landmark table.

Keys: Tab cycles landmarks; Left/Right switches keyframes; Backspace removes
the selected point; `[`/`]` previews an arbitrary frame, `A` adds it as a
keyframe; Delete removes an uncalibratable keyframe (for example in a close-up); at least
one keyframe is retained. A click while previewing automatically adds/selects
the displayed frame before placing the point. Backspace cannot change a
different frame during preview. `S` saves; Esc saves and quits. Returning to a saved file resumes
work. Empty next keyframes receive flow-propagated clicks from the previous
fit for you to check and nudge. Incomplete sessions can be saved, but extraction
rejects incomplete, collinear or unknown-landmark keyframes with their frame
number. The tool has been smoke-tested headlessly; validate interactive
window behaviour on your display.

`calibrate --start S --end S` limits the editing window, retaining source-frame
numbers in its JSON. Existing points outside that window are preserved.
`extract --start S --end S` converts those source coordinates to its local
window. Keep at least one anchor inside each usable segment/window. Anchor
every four seconds by default, and immediately after a camera cut. No mapping
crosses a shot boundary. Optical flow uses grass features, excludes people
boxes, and blends forward/backward estimates. The default limits are 8 seconds
between anchors, 3 seconds of one-sided extrapolation, and 3 metres of mapping
disagreement. Frames failing these limits are marked camera away, not guessed.
Calibration error reports are grid disagreement between the two propagated
estimates (and keyframe fit residuals), not independent ground-truth accuracy.

## Detector, tracker and cache

The default is RF-DETR Nano COCO at 768, person confidence 0.3 and ball 0.15,
batches of four. Only Nano, Small, Medium and Large are accepted; their code
and published weights are Apache-2.0. Weights download at runtime into RF-DETR's
cache (`RF_HOME` overrides it). Current tested RF-DETR is 1.7.1; its RGB batch
API uses sparse COCO IDs 1 for person and 37 for sports ball. Fine-tuned
`RFDetrDetector(weights=..., class_map={...})` can expose referee/goalkeeper
classes directly. Class-map keys follow that model's own category convention.
The CLI supports `--detector-weights`, `--model-size` and `--resolution`.

Device selection is MPS, then CUDA, then CPU; `--device cpu` overrides it.
CPU extraction is slower than real time; exact speed varies with camera,
resolution, CPU and model. The model smoke tests explicitly use CPU.

ByteTrack is provided by **MIT supervision 0.27.0**, pinned because it exposes
`ByteTrack.update_with_detections`. Current supervision removed that API in
0.31; the Apache-2.0 `trackers` successor was checked but is not needed here.
The wrapper advances even on empty frames and allocates disjoint IDs after
every shot cut. Pitch-space stitching joins nearby same-role non-overlapping
fragments at gaps <=1.5 s and implied speed <=9 m/s. It never crosses a segment.
OpenCV Python packages are constrained below 5: supervision requires the GUI
package while our reader requests headless; the tested 5.x GUI wheel introduced
SDL libraries that collided with pygame on macOS. Both 4.x wrappers are MIT,
with Apache-2.0 OpenCV. Avoid separately upgrading one of the overlapping
`cv2` distributions. Licence details are in [dependencies.md](dependencies.md).

Detections and mappings are cached separately under `<out>/.cache`, keyed by
source identity/size/mtime, time window, stage settings, relevant code, and
mapping inputs. Detection keys include shot spans, because they determine
which frames reach the detector. Recalibration reuses detections. Changing detector settings
invalidates detection and dependent mapping caches. Cache files are published
atomically. `--no-cache` uses a disposable cache. The final line reports usable
frames, people tracks, ball frames and mean calibration error. The cache's
`report.json` also records seconds per stage. It is diagnostic, not part of the
tracking contract.

The result is `match.json`, `frames.parquet`, `boxes.parquet`. All three are
serialized in a temporary staging folder before publication; caught write or
replacement failures preserve the previous completed bundle. Do not read the
folder concurrently with extraction: replacing three files is not atomic to
concurrent readers or a process killed during publication. Source-video
metadata is a local runtime path plus the decoded source-window offset;
old viewer-only clips remain valid. Boxes contain only detections, with final
stitched IDs (ball uses 0). Side-by-side export looks them up in the tracking
folder and reads the source from metadata; `--video PATH` overrides a moved
source. It uses the stock imageio-ffmpeg executable with libx264 and a numpy
canvas, defaults to 2560×720, and accepts `--size WIDTHxHEIGHT`. Source footage
keeps playing through unusable frames; the replay shows camera away. Source
and clip frame rate/duration must match. The existing HUD keeps running totals.

## Optional automatic adapters

The fully permissive default is assisted calibration. No automatic pitch
model is bundled or claimed to have cleared weights/training data. To supply
your own keypoint model use `--pitch-weights YOUR_WEIGHTS.pt`. For a separately
installed YOLO detector use `--detector ultralytics --detector-weights YOUR_WEIGHTS.pt`.
Both adapters import `ultralytics` lazily; it is never in `pyproject.toml` or
`uv.lock`. Missing imports explain `pip install ultralytics` and the AGPL-3.0
licence. Installing it deliberately falls outside the project's no-GPL/AGPL
Python environment. Check code, weights and data rights for your chosen model.
Use `keypoint_names` or `class_map` in Python for nonstandard model orders.
These optional adapters have fake-predictor tests; no third-party AGPL model
was installed or run as part of verification.

## Honest limits

Only visible tracks are measured, never named players or off-screen totals.
Colour clustering can fail on similar kits or small samples; fewer than six
tracks or team ΔE <10 produces unknown roles. Both kit clusters must also
have at least three tracks and 20% of the colour samples; otherwise a special
referee/keeper kit could be mistaken for a second team. Home means the team whose mean x
is lower in the first usable second, not the actual home club. Referees and
keepers inferred from colour/position are heuristics. Points outside the pitch
plus two metres are discarded, including crowd and sideline staff; staff who
project inside it can still be false positives.

Ball tracking may cover only about a quarter to a half of frames on difficult
broadcasts; candidate detection rates do not establish ball accuracy. A path
maximises confidence under a speed bound, so a sustained stationary false
candidate can still win. Short ball gaps <=0.4 s are interpolated with half
confidence and explicitly count toward possession; longer gaps remain absent.
Possession/pass counts are rough heuristics. Player identities fragment, and
stitching can join the wrong same-kit person; per-track distance is not a named
player's match total. Flow drifts; verify the calibration overlay and place
more anchors rather than trusting dots on an apparently plausible pitch.

For direct `select_ball(dets, mappings, fps)` calls on non-default pitches,
set `dets.attrs["pitch_length"]` and `dets.attrs["pitch_width"]` in metres.
The pipeline supplies these bounds from calibration automatically; this keeps
the published function signature unchanged.
