# Frisbee In Motion

CS566 project by Joshua Ho and Samatv Iyer: detecting and tracking the disc in
Ultimate Frisbee drone footage.

The current baseline uses pretrained Ultralytics YOLO11s directly. Disc tracking
and quantitative evaluation are still in progress. See the
[experiment plan](docs/experiment-plan.md) for findings and next steps.

## Setup

Install [uv](https://docs.astral.sh/uv/), then run from the repository root:

```sh
uv sync --locked --extra vision --extra dev
source .venv/bin/activate
```

The project pins Python 3.12. `uv` creates `.venv` and installs the locked
dependencies, including OpenCV, Ultralytics, `lap` for optional tracking, and
pytest. Commit `uv.lock` with dependency changes. Use `uv` to install packages;
the environment does not require `pip`.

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

## Development

```sh
pytest -q
```

Tests cover field-mask interpolation, camera-cut boundaries, crop coordinates,
and video export. After changing dependencies, run `uv lock` and then the setup
sync command again.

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
