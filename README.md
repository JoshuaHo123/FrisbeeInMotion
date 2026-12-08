# Frisbee In Motion

CS566 project by Joshua Ho and Samatv Iyer: detecting and tracking the disc in
Ultimate Frisbee drone footage.

The current baseline uses pretrained Ultralytics YOLO11s directly. Disc tracking
and quantitative evaluation are still in progress. See the
[experiment plan](docs/experiment-plan.md) for findings and next steps.

## Setup

Install [uv](https://docs.astral.sh/uv/), then run from the repository root:

```sh
uv sync --locked --extra vision --extra training --extra dev
source .venv/bin/activate
```

The project pins Python 3.12. `uv` creates `.venv` and installs the locked
dependencies, including OpenCV, Ultralytics, PyTorch (for TrackNet training and
inference), `lap` for optional tracking, and pytest. Commit `uv.lock` with
dependency changes. Use `uv` to install packages; the environment does not
require `pip`.

## Run disc detection

The current development clip is **0:55–1:20** of `Game to 3.mp4`: approximately
25 seconds, 749 frames at 29.97 FPS. Sidelines are masked to exclude other discs.
Videos are local and are not included in Git. Obtain the prepared clip from a
teammate and place it at the source path below.

```sh
yolo predict \
  model=yolo11s.pt \
  source=data/clips/game_to_3_55_80_field.mp4 \
  classes=29 \
  imgsz=2560 \
  conf=0.25 \
  device=mps
```

`classes=29` selects the pretrained COCO frisbee class. `imgsz=2560` preserves
more detail for the small disc; boxes and labels require confidence of at least
0.25. `device=mps` uses the Apple GPU; use `device=cpu` on machines without MPS,
or `device=0` for an available CUDA GPU. Weights download on first use.

Ultralytics prints the output location, typically `runs/detect/predict*/`.
The saved video includes detection boxes, labels, and confidence scores. Each
frame is detected independently, so missed detections cause blinking. Default
ByteTrack was tested but did not reliably associate the disc; it is not the
current baseline.

Without activation, prefix the same command with
`uv run --locked --extra vision --extra dev`.

## Optional field preparation

Detection does not require our Python CLI. To recreate the mask from the
unmasked **0:55–1:20** clip, use:

```sh
frisbee mask-field \
  --source data/clips/game_to_3_55_80.mp4 \
  --config configs/field_55_80.json \
  --output data/clips/game_to_3_55_80_field.mp4
```

The config is specific to this 1920x1080, 749-frame clip, starting at source
frame 1649 (zero-based), ending before frame 2398. If extracting from the original
video, preserve its 30000/1001 FPS and select exactly those frames.

Manually selected corners are interpolated over time, including separate corners
on either side of a camera cut around 0:59. Pixels outside the polygon are blacked
out. The tool preserves frame count and frame rate, omits audio, and saves a JSON
sidecar with crop offsets. Existing outputs are not overwritten. This is a manual
region of interest; review boundaries before evaluation or adapting to new footage.

## Annotate a clip

Run this from the repo in a desktop terminal with the project environment activated.
Use the unmasked clip so labels match its original pixel coordinates.

```sh
frisbee annotate --source data/clips/game_to_3_55_80.mp4
```

- **Disc mode:** Click the disc center, or press `N` if the disc is not visible.
  Press `X` to clear the label and leave the frame unlabeled. `A`/`D` move
  between samples at 10 FPS by default. Use `--sample-fps` to choose a different rate for a new output.
- **Field mode:** Press `M` to switch modes. `A`/`D` step through individual
  video frames for precise keyframe selection. Keys `1`–`4` select the four
  outer corners. Keys `5`–`8` select the intersections of the goal lines and
  sidelines in the same order. Assign physical field ends and sidelines to A/B
  once per recording and keep those assignments as the camera moves or cuts.
  Click to place the selected landmark and press `X` to clear it. Leave off-screen
  landmarks blank. Mark at least four visible, well-spaced points on each frame
  you intend to use to fit a homography.
- **Both modes:** `S`/`W` jump roughly one second. Right-click to zoom in around
  the cursor or return to the full frame. `Q` quits.

The tool saves labels and your current frame and mode to
`data/annotations/game_to_3_55_80.json`. Run the same command to resume. Use
`--output` to specify a different JSON path. The two label sets are keyed by
zero-based clip frame. An explicitly hidden disc has `visible: false` and a
null center. The source metadata includes the original recording path and
starting frame when those are available in the clip's metadata sidecar. Keep
that sidecar with the clip when sharing it with teammates.

## Generate a top-down field preview

Mark at least four well-spaced field landmarks on one frame, then run
`preview-field` on that frame. This example uses clip frame 378. The near
goal-line/sideline intersections are visible at this frame and can be used
with the two far corners. Keep side A and side B consistent at both ends.

```sh
frisbee preview-field \
  --source data/clips/game_to_3_55_80.mp4 \
  --annotations data/annotations/game_to_3_55_80.json \
  --frame 378 \
  --output outputs/field_378.png
```

The command fits an image-to-field homography and writes one PNG. It assumes
a 110 × 40 field with 20-unit end zones. Pass `--length`, `--width`, and
`--end-zone` in the same units if you know the field dimensions. The transform
maps the ground plane. Players and an airborne disc can appear stretched.

### Preview a moving camera shot

Pass one or more labeled anchor frames and any known cuts. The command matches
features near the field lines to an anchor from the same shot. On frames with
weak matches, it keeps the original footage visible and marks the top-down
panel as unavailable. Frame indices are zero-based and the end is inclusive.

```sh
frisbee preview-field-video \
  --source data/clips/game_to_3_55_80.mp4 \
  --annotations outputs/game_to_3_video_anchors.json \
  --start 118 --end 748 --scene-cut 118 \
  --anchor 230 --anchor 378 --anchor 515 --anchor 605 --anchor 685 --anchor 718 --anchor 745 \
  --output outputs/game_to_3_top_down_shot.mp4
```

The example uses a local calibration file. Use your own annotation JSON and
anchor indices for a new recording. An anchor can use the visible end of the
field. Add anchors where alignment becomes unreliable or the view changes.

## Evaluate the disc baseline

```sh
frisbee evaluate-disc \
  --source data/clips/game_to_3_55_80_field.mp4 \
  --annotations data/annotations/game_to_3_55_80.json \
  --output outputs/game_to_3_disc_baseline.json
```

This command runs the pretrained YOLO11s configuration above on explicitly
labeled frames. Keep the mask's JSON sidecar next to the masked clip. It tells
the scorer how to convert detections back to original-frame pixels.
The scorer uses the highest-confidence box on each frame and counts it as a
successful localization if its center is within 1% of the original image
diagonal. The report includes coverage, median center error among detections,
and every candidate box. 'Not visible' frames are reported separately.

## Train and run TrackNet

Train `SmallTrackNet` on consecutive-frame temporal annotations (`--extra training` required):

```sh
OPENCV_VIDEOIO_PRIORITY_FFMPEG=0 frisbee train-tracknet \
  --manifest data/temporal_annotations/pilot_manifest.json \
  --output outputs/tracknet_pilot.pt \
  --epochs 25 \
  --device auto
```

Export per-frame TrackNet predictions (resetting windows across clip edges and any `--scene-cut` frames), then score against labels with `evaluate-disc --predictions`:

```sh
OPENCV_VIDEOIO_PRIORITY_FFMPEG=0 frisbee predict-tracknet \
  --source "data/Game to 3_P2.mp4" \
  --checkpoint outputs/tracknet_pilot.pt \
  --output outputs/game_to_3_P2_tracknet.json \
  --device auto
```

Render any saved prediction JSON (`predict-disc` or `predict-tracknet`) onto an MP4 overlay without rerunning inference:

```sh
OPENCV_VIDEOIO_PRIORITY_FFMPEG=0 frisbee render-predictions \
  --source "data/Game to 3_P2.mp4" \
  --predictions outputs/game_to_3_P2_tracknet.json \
  --annotations "data/temporal_annotations/Game to 3_P2_570_629.json" \
  --output outputs/game_to_3_P2_tracknet_overlay.mp4
```


## Track players in one camera shot

```sh
frisbee track-players \
  --source data/clips/game_to_3_55_80_field.mp4 \
  --start 118 --end 748 \
  --output outputs/game_to_3_player_tracks.mp4
```

This uses the local `yolo11s.pt` weights, COCO's person class, and the default
ByteTrack configuration. Pass `--tracker` with a tracker YAML to compare
another configuration on the same shot. For the tuned player preset, add
`--tracker configs/bytetrack_players.yaml` and use a new output name.
It keeps lost tracks available for longer, associates detections without
weighting the match by detector confidence, and requires a higher confidence
to start a new track. Some IDs can still change during overlaps.

`--device` defaults to `cpu`. Run one continuous shot per invocation. Frames
are zero-based and the end frame is inclusive. The command rejects ranges
that cross a cut listed in the input metadata.

The MP4 shows track IDs. A JSON file with the same stem records the model
settings and one entry per source frame, including frames with no confirmed
tracks. Each track has an ID, an `[x1, y1, x2, y2]` box in original clip pixels,
and its detection confidence. When using a masked clip, keep the mask's JSON
sidecar beside it so crop offsets and known cuts are available. Track IDs
are local to each run.

### Keep a fixed roster for one point

```sh
frisbee stabilize-players \
  --tracks outputs/game_to_3_player_tracks_tuned.json \
  --recovery-tracks outputs/game_to_3_player_recovery_tracks.json \
  --roster-size 14 \
  --output outputs/game_to_3_14_player_tracking.mp4
```

Use a tracking run whose first frame has one clean box for each player.
The command assigns those players roster IDs 1–14 and uses the original
clip for appearance and the overlay. It associates later boxes by motion,
shirt-region color, and continuity with the raw track. Generate the optional
recovery report by running `track-players` on the unmasked clip over the same
frame range. Recovery boxes can restore players clipped or hidden by the
mask. During overlaps, the matcher keeps each player's last clear jersey
appearance and gives less weight to the raw ByteTrack ID. Visible detections
can get a light outline while their roster ID is uncertain. The JSON records
those boxes in `unassigned`. Assigned boxes keep the raw ByteTrack ID and its source as well
as the roster ID. The roster is scoped to one continuous point and assumes
the same players remain on the field.

### Project player movement onto the field

```sh
frisbee project-player-movement \
  --tracks outputs/game_to_3_field_motion_player_tracking.json \
  --annotations outputs/game_to_3_video_anchors.json \
  --anchor 230 --anchor 378 --anchor 515 --anchor 605 --anchor 685 --anchor 718 --anchor 745 \
  --scene-cut 118 \
  --output outputs/game_to_3_player_movement.mp4
```

The command projects the bottom center of each numbered box into the field
coordinate system for that frame. The video shows the most recent second of
each path. Trails break at cuts, missing positions, and abrupt jumps.
The matching JSON includes per-frame positions in field units and short-window
velocity estimates when enough consecutive positions are available. The origin
is the intersection of end A and side A. The x-axis spans the width, and the
y-axis runs down the length. The field dimensions are assumed unless supplied.
Player identities come from the input track report.

### Use field movement to assign roster IDs

Add the field calibration to the roster command to use projected foot positions
before assigning IDs. During close overlaps, the matcher compares candidates
with each player's recent clear movement on the field. It uses image-space
matching when the field projection or a recent trajectory is unavailable.

```sh
frisbee stabilize-players \
  --tracks outputs/game_to_3_player_tracks_tuned.json \
  --recovery-tracks outputs/game_to_3_player_recovery_tracks.json \
  --field-annotations outputs/game_to_3_video_anchors.json \
  --anchor 230 --anchor 378 --anchor 515 --anchor 605 --anchor 685 --anchor 718 --anchor 745 \
  --scene-cut 118 --roster-size 14 \
  --output outputs/game_to_3_field_motion_player_tracking.mp4
```

### Generate team movement heatmaps

```sh
frisbee team-heatmap \
  --movement outputs/game_to_3_player_movement.json \
  --teams configs/game_to_3_teams.json \
  --output outputs/game_to_3_team_heatmaps.png
```

Each on-field position contributes one frame of player-time to its team's
field cell. The two panels share a color scale and each team's cells add up
to 100% of its tracked player-time. This is occupancy during the selected
shot. It depends on the estimated field geometry and roster IDs.


## Development

```sh
pytest -q
```

Tests cover field masking, annotation coordinates and resume, homography,
and disc scoring. After changing dependencies, run `uv lock` and then the
setup sync command again.

```text
src/frisbee_in_motion/   Optional field-preparation utility
configs/                Current clip's manual field corners
docs/                   Experiment plan and observations
tests/                  Field-preparation tests
data/                   Local footage, clips, and annotations (ignored)
outputs/                Local diagnostics and generated artifacts (ignored)
runs/                   Ultralytics output videos (ignored)
```

Keep original footage in `data/raw/`. Footage, annotations, outputs, downloaded
weights, and `.venv` stay out of Git; back up annotations separately.
