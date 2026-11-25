"""Manual field masks interpolated over time; no camera calibration assumed."""
# so if you mark some corners but miss others, it guess where the other corners are, masks the field and make anything
# outside the field black

import json
from pathlib import Path

import cv2
import numpy as np


def validate_config(config, width, height, count):
    if config["source_size"] != [width, height] or config["frame_count"] != count:
        raise ValueError("Config resolution/frame count does not match the source clip")
    keys = config["keyframes"]
    indices = [key["frame"] for key in keys]
    if not keys or indices != sorted(set(indices)):
        raise ValueError("Keyframe indices must be unique and sorted")
    if indices[0] != 0 or indices[-1] != count - 1:
        raise ValueError("Keyframes must include the first and last source frames")
    for key in keys:
        points = np.asarray(key["corners"], dtype=float)
        if points.shape != (4, 2) or not np.isfinite(points).all():
            raise ValueError("Each keyframe must have four finite (x, y) corners")
        if not np.equal(key["frame"], int(key["frame"])):
            raise ValueError("Frame indices must be integers")
        if not cv2.isContourConvex(points.astype(np.float32)):
            raise ValueError("Field corners must describe a convex quadrilateral in boundary order")


def corners_at(keys, frame):
    """Interpolate matching corners; coordinates stay in source-frame pixels."""
    for left, right in zip(keys, keys[1:]):
        if left["frame"] <= frame <= right["frame"]:
            fraction = (frame - left["frame"]) / (right["frame"] - left["frame"])
            return (1 - fraction) * np.asarray(left["corners"], dtype=float) + fraction * np.asarray(right["corners"], dtype=float)
    raise ValueError("Frame falls outside the configured keyframe range")


def crop_bounds(keys, width, height):
    """Fixed union crop, padded to even dimensions for video encoding."""
    points = np.asarray([key["corners"] for key in keys], dtype=float).reshape(-1, 2)
    x0, y0 = np.maximum(0, np.floor(points.min(axis=0)).astype(int))
    x1, y1 = np.minimum([width, height], np.ceil(points.max(axis=0)).astype(int) + 1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Field does not intersect the source frame")
    if (x1 - x0) % 2:
        if x1 < width:
            x1 += 1
        else:
            x0 -= 1
    if (y1 - y0) % 2:
        if y1 < height:
            y1 += 1
        else:
            y0 -= 1
    if x0 < 0 or y0 < 0:
        raise ValueError("Cannot form an even-sized crop within source bounds")
    return int(x0), int(y0), int(x1), int(y1)


def mask_field(source, config_path, output):
    source, config_path, output = Path(source), Path(config_path), Path(output)
    sidecar = output.with_suffix(".json")
    if output.suffix.lower() != ".mp4":
        raise ValueError("Output must be an .mp4 file")
    if output.exists() or sidecar.exists():
        raise ValueError("Output or metadata already exists; choose a new output path")
    config = json.loads(config_path.read_text())
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {source}")
    writer = None
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Video has no valid frame rate")
        validate_config(config, width, height, count)
        keys = config["keyframes"]
        x0, y0, x1, y1 = crop_bounds(keys, width, height)
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (x1-x0, y1-y0))
        if not writer.isOpened():
            raise RuntimeError("Cannot open output video writer")
        for index in range(count):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Cannot read source frame {index}; output is incomplete")
            polygon = np.rint(corners_at(keys, index)).astype(np.int32)
            mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillConvexPoly(mask, polygon, 255)
            result = cv2.bitwise_and(frame, frame, mask=mask)[y0:y1, x0:x1]
            writer.write(result)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    metadata = {
        "source": str(source), "config_path": str(config_path), "field_config": config,
        "fps": fps, "frames": count, "output_size": [x1-x0, y1-y0],
        "crop_xyxy": [x0, y0, x1, y1],
        "coordinate_mapping": "source_x = output_x + crop_x0; source_y = output_y + crop_y0",
        "method": "manual field-corner keyframes, linear interpolation, black exterior mask, fixed crop",
        "audio": False,
    }
    sidecar.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {count} frames ({x1-x0}x{y1-y0}) to {output}")
