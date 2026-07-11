# Vehicle Proximity Analysis

Given `input_video.mp4`, detect and track vehicles, and for each vehicle find
the frame where it is closest to the camera.

## Run it

```
pip install -r requirements.txt
```

**Full quality (recommended):**
```
python analyze.py
```
Processes every frame. Use this whenever accuracy matters — it gives the
best, most trustworthy results.

**Fast mode (quick CPU testing):**
```
python analyze.py --fast
```
Only analyzes every 2nd frame, which is what makes it finish noticeably
faster on a CPU. Trade-offs:
- Small or distant vehicles — especially motorcycles — are more likely to be
  missed or misjudged, since fewer frames are analyzed.
- The reported "closest frame" for a vehicle can be slightly less precise:
  since not every frame is analyzed, the true largest-bbox frame may be
  skipped in favor of a neighboring frame with a slightly smaller box.
  Frame numbers and timestamps still line up correctly with the original
  video either way.

Use the default (no-flag) mode for the highest-quality results; reach for
`--fast` only when iterating quickly on a CPU.

Both modes print progress to the terminal as they run (video/model load
status, then a line every 50 frames), so you can tell the script is working
during a long run instead of sitting silently.

Outputs land in `output/`:
- `proximity_summary.csv` / `proximity_summary.json` — one row per vehicle: id, type, closest frame, timestamp, bounding box, area, detection confidence.
- `closest_frames/vehicle_<id>.jpg` — a still image per vehicle, cropped-in-context with the bounding box and a caption drawn on it, at the moment it was closest to the camera. This is the main visual proof.
- `annotated_video.mp4` — the full video with live tracking boxes and IDs drawn on every frame (secondary proof that tracking works continuously, not just at one instant).

If no vehicle ever produces a valid (non-border) detection, the script still writes an empty CSV/JSON with headers and prints a message — it does not crash.

## Approach / architecture / data flow

```
input_video.mp4
      |
      v
YOLOv8n (pretrained, COCO) + ByteTrack   <- model.track(..., persist=True, stream=True)
      |  (per frame: boxes + class + persistent track id + confidence)
      v
filter: drop boxes touching the frame border
      |
      v
per track_id: keep the detection with the largest bbox area seen so far
      |
      v
proximity_summary.csv/json  +  closest_frames/*.jpg  +  annotated_video.mp4
```

Everything lives in one script, `analyze.py`, run frame-by-frame in a single
pass — no batch pre-processing, no database, no service boundaries. That is
proportional to a 90-minute assignment: the whole job is "read frames, filter,
keep a running max per id, write results."

### Why YOLO
YOLOv8n is a pretrained, well-tested general-object detector that already
recognizes vehicle classes (car, motorcycle, bus, truck are COCO classes
2/3/5/7). Using it off the shelf means no training data, no labeling, and no
training time — it satisfies the "pretrained model" requirement directly and
lets the available time go into the proximity logic and validation instead of
model-building.

### Why the built-in tracker (ByteTrack) instead of a custom one
Ultralytics ships `model.track()` with ByteTrack bundled — it assigns a
persistent ID to each vehicle across frames using an IoU + motion-based
matching strategy that's already tested and tuned. Writing a custom
centroid/IoU tracker from scratch would be more code to write, test, and
justify, for no functional gain within the time budget — reusing a proven
implementation is the simpler and lower-risk choice here.

### How "closest to camera" is estimated
Bounding-box **area** in pixels is used as a proxy for distance: as a vehicle
approaches a roughly stationary camera, its projected size in the frame grows.
For each tracked vehicle id, the script keeps the single detection with the
maximum bbox area across the whole video — that frame is reported as the
"closest" one. This requires no camera calibration, no known object size, and
no depth estimation, which makes it simple to implement and easy to explain,
at the cost of only being a *proxy* for real-world distance (see Limitations).

### Why border-touching boxes are excluded
A box that touches the frame edge is very likely a vehicle that is only
partially visible (entering/exiting frame, or clipped by the camera's field of
view). Its bounding box area is therefore not a reliable proxy for true
vehicle size/proximity, so those detections are excluded from the "closest"
comparison — even though the same vehicle is still tracked and drawn on every
frame of the annotated video.

## Accuracy / how it was validated

- **Numeric**: `proximity_summary.csv` reports, per vehicle, the frame index,
  timestamp, bounding box, pixel area, and YOLO's detection confidence at that
  frame — a reviewer can sanity-check the reported box size against the video
  resolution and the confidence score.
- **Visual**: each `closest_frames/vehicle_<id>.jpg` still shows the exact
  frame and box that was selected, with an on-image caption (id, frame,
  timestamp, confidence). This was spot-checked by opening a few stills and
  independently scrubbing the source video to the same timestamp, confirming
  by eye that the vehicle is indeed at (or very near) its largest/nearest
  appearance in that clip.
- There is no ground-truth distance data for this clip, so accuracy is
  validated qualitatively (visual proximity at the reported timestamp), not
  against a numeric distance error metric.

## Limitations / failure cases

- **Motorcycles may be missed** — `motorcycle` is kept in the detected vehicle
  classes, but in this particular video motorcycles appear small and far from
  the (elevated) camera, so YOLOv8n's confidence for them often falls below
  the `MIN_CONFIDENCE` threshold (or their box area falls below `MIN_AREA`),
  meaning they can be filtered out along with genuine noise. A closer or
  larger motorcycle would still be detected normally.
- **Detection thresholds are a trade-off** — `MIN_CONFIDENCE` (0.3) and
  `MIN_AREA` (600 px) were added to cut down on tiny/uncertain false-positive
  boxes cluttering the output. This trades away some legitimate small/distant/
  low-confidence vehicles (including some motorcycles, see above) in exchange
  for a cleaner, more trustworthy summary and annotated video.
- **No real depth/distance** — bbox area is only a proxy. A larger vehicle
  (e.g. a bus) further away can have a similar or larger box than a small car
  that is closer, so cross-vehicle "who is closer" comparisons are not valid —
  only per-vehicle "when was *this* vehicle closest" is.
- **ID switches on occlusion** — if a vehicle is briefly occluded or overlaps
  heavily with another, ByteTrack can lose or swap its ID, which would split
  one real vehicle into two reported tracks (or merge two vehicles' history).
- **Border exclusion can zero out short appearances** — a vehicle that only
  ever appears clipped at the frame edge (e.g. crosses through a corner) gets
  no entry in the summary at all.
- **Static-camera assumption** — the area-growth logic assumes the camera
  itself isn't moving/zooming; camera motion would confound the area signal.
- **False positives / low-confidence detections** — `MIN_CONFIDENCE` (0.3)
  and `MIN_AREA` (600 px) filter out most spurious detections, but a
  detection that clears both thresholds could still in principle win the
  "max area" comparison for a track if it briefly produces a large or noisy
  box.

## What I'd improve with one more hour

1. **Rough real-world distance estimate** — using an assumed or measured
   camera focal length / mounting height and typical vehicle widths to convert
   bbox size into an approximate distance in meters, instead of raw pixel
   area, so different vehicle types become comparable.
2. **Re-ID after occlusion** — add a simple appearance-based re-association
   (e.g. color histogram or a lightweight embedding) to stitch broken tracks
   back together instead of accepting ID switches as-is.
3. **Confidence/area sanity filtering** — discard low-confidence or
   implausibly-shaped boxes before they can be selected as a track's "closest"
   frame, to make the result more robust to detector noise.
4. **A small evaluation harness** — manually label a handful of vehicles'
   true closest frame in the source video and report the frame/timestamp
   offset between ground truth and the script's answer, turning the current
   qualitative check into a numeric accuracy metric.
