"""Render a single field keyframe from directly overhead."""
# basically like in our HW, we pair each labeled landkark in the image with a point on the field digram
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .annotation import LANDMARKS, source_metadata


def field_homography(points, length, width, end_zone):
    """Fit a transform from image pixels to coordinates on the field plane."""
    if not all(math.isfinite(value) for value in (length, width, end_zone)):
        raise ValueError('Field dimensions must be finite')
    if width <= 0 or not 0 < end_zone < length / 2:
        raise ValueError('Use a positive width and end zones shorter than half the field')
    if not isinstance(points, dict) or not points.keys() <= set(LANDMARKS):
        raise ValueError('Field annotations contain unknown landmark names')
    if len(points) < 4:
        raise ValueError('Label at least four well-spaced landmarks on the same frame')

    field = {}
    for index, name in enumerate(LANDMARKS):
        distance = (0, length, end_zone, length - end_zone)[index // 2]
        field[name] = (width if index % 2 else 0, distance)

    pixels = np.asarray(list(points.values()), dtype=np.float64)
    if pixels.shape != (len(points), 2) or not np.isfinite(pixels).all():
        raise ValueError('Each landmark needs a finite (x, y) pixel coordinate')
    targets = np.asarray([field[name] for name in points], dtype=np.float64)
    transform, _ = cv2.findHomography(pixels, targets)
    if transform is None or not np.isfinite(transform).all():
        raise ValueError('Could not fit a homography. Check that the landmarks span the field.')

    outer = np.array([[0, 0], [width, 0], [width, length], [0, length]], dtype=np.float64)
    try:
        inverse = np.linalg.inv(transform)
    except np.linalg.LinAlgError as exc:
        raise ValueError('The landmarks do not determine a usable homography') from exc
    depths = outer @ inverse[2, :2] + inverse[2, 2]
    if not (np.all(depths > 0) or np.all(depths < 0)):
        raise ValueError('The field projection crosses itself or the horizon. Check the A/B labels.')
    return transform


def preview_field(source, annotations, frame, output, length, width, end_zone):
    source, annotations, output = Path(source), Path(annotations), Path(output)
    if output.suffix.lower() != '.png':
        raise ValueError('Preview output must be a PNG')
    labels = json.loads(annotations.read_text())
    if not isinstance(labels, dict) or labels.get('version') != 1 or not isinstance(labels.get('field'), dict):
        raise ValueError('Expected version 1 annotation JSON')
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f'Cannot open video: {source}')
        metadata = source_metadata(source, capture)
        if labels.get('source') != metadata:
            raise ValueError('Annotations do not match the source clip')
        if not 0 <= frame < metadata['frame_count']:
            raise ValueError(f'Frame {frame} is outside the clip')
        points = labels['field'].get(str(frame), {})
        transform = field_homography(points, length, width, end_zone)
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, frame):
            raise RuntimeError(f'Cannot seek to frame {frame}')
        ok, image = capture.read()
        if not ok:
            raise RuntimeError(f'Cannot read frame {frame}')
    finally:
        capture.release()

    scale = 1000 / max(length, width)
    width_px, height_px = round(width * scale) + 1, round(length * scale) + 1
    to_pixels = np.diag([scale, scale, 1])
    preview = cv2.warpPerspective(image, to_pixels @ transform, (width_px, height_px))
    ok, png = cv2.imencode('.png', preview)
    if not ok:
        raise RuntimeError('Could not encode the field preview')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as file:
        file.write(png.tobytes())
