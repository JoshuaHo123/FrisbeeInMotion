"""Evaluate pretrained YOLO11s disc detections against manual frame labels."""

import json
import math
from pathlib import Path
from statistics import median

import cv2

from .annotation import source_metadata


SETTINGS = {'classes': [29], 'imgsz': 2560, 'conf': 0.25, 'rect': True}


def load_disc_samples(annotations, metadata, source):
    labels = json.loads(Path(annotations).read_text())
    if labels.get('version') != 1 or not isinstance(labels.get('disc'), dict):
        raise ValueError('Expected version 1 disc annotations')
    original = labels['source']
    offset = (0, 0)
    if original != metadata:
        path = source.with_suffix('.json')
        if not path.is_file():
            raise ValueError('Annotations do not match the clip. Masked inputs need their crop sidecar.')
        crop = json.loads(path.read_text())
        width, height = original['width'], original['height']
        x0, y0, x1, y1 = crop.get('crop_xyxy', (0, 0, 0, 0))
        if (
            Path(crop.get('source', '')).name != original['file']
            or crop.get('frames') != metadata['frame_count']
            or original['frame_count'] != metadata['frame_count']
            or not math.isclose(original['fps'], metadata['fps'], abs_tol=0.01)
            or not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height)
            or (x1 - x0, y1 - y0) != (metadata['width'], metadata['height'])
        ):
            raise ValueError('Mask sidecar and annotations do not match the input clip')
        offset = (x0, y0)

    samples = {}
    for index, label in labels['disc'].items():
        frame = int(index)
        visible, center = label['visible'], label['center']
        if not 0 <= frame < metadata['frame_count'] or type(visible) is not bool:
            raise ValueError(f'Invalid annotation for frame {index}')
        if visible:
            if not isinstance(center, list) or len(center) != 2 or not (
                0 <= center[0] < original['width'] and 0 <= center[1] < original['height']
            ):
                raise ValueError(f'Invalid disc center for frame {index}')
        elif center is not None:
            raise ValueError(f'Invisible disc has a center on frame {index}')
        samples[frame] = label
    if not any(label['visible'] for label in samples.values()):
        raise ValueError('Add at least one visible disc label before scoring')
    return original, offset, samples


def score_predictions(records, diagonal):
    visible = [record for record in records if record['label']['visible']]
    invisible = [record for record in records if not record['label']['visible']]
    errors = []
    for record in visible:
        prediction = max(record['detections'], key=lambda item: item['confidence'], default=None)
        error = None if prediction is None else math.dist(prediction['center'], record['label']['center']) / diagonal
        record['normalized_error'] = error
        if error is not None:
            errors.append(error)
    success = sum(error <= 0.01 for error in errors)
    return {
        'labeled_frames': len(records),
        'visible_frames': len(visible),
        'not_visible_frames': len(invisible),
        'visible_frames_with_prediction': len(errors),
        'visible_frames_within_1pct_diagonal': success,
        'localization_success': success / len(visible),
        'coverage': len(errors) / len(visible),
        'median_normalized_center_error': median(errors) if errors else None,
        'not_visible_frames_with_prediction': sum(bool(record['detections']) for record in invisible),
    }


def evaluate_disc(source, annotations, output, weights, device):
    from ultralytics import YOLO

    source, output, weights = Path(source), Path(output), Path(weights)
    if output.suffix.lower() != '.json':
        raise ValueError('Disc evaluation output must be a JSON file')
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    if not weights.is_file():
        raise FileNotFoundError(f'Weights not found: {weights}')

    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f'Cannot open video: {source}')
        metadata = source_metadata(source, capture)
        original, (x0, y0), labels = load_disc_samples(annotations, metadata, source)
        model = YOLO(str(weights))
        records = []
        for frame in range(max(labels) + 1):
            if not capture.grab():
                raise RuntimeError(f'Cannot read source frame {frame}')
            if frame not in labels:
                continue
            ok, image = capture.retrieve()
            if not ok:
                raise RuntimeError(f'Cannot decode source frame {frame}')
            result = model.predict(image, device=device, verbose=False, **SETTINGS)[0]
            detections = []
            for left, top, right, bottom, confidence, _class in result.boxes.data.cpu().tolist():
                detections.append({
                    'xyxy': [left + x0, top + y0, right + x0, bottom + y0],
                    'center': [(left + right) / 2 + x0, (top + bottom) / 2 + y0],
                    'confidence': confidence,
                })
            records.append({'frame': frame, 'label': labels[frame], 'detections': detections})
            if len(records) % 25 == 0:
                print(f'Scored {len(records)}/{len(labels)} labeled frames', flush=True)
    finally:
        capture.release()

    metrics = score_predictions(records, math.hypot(original['width'], original['height']))
    report = {
        'source': str(source),
        'annotations': str(annotations),
        'weights': str(weights),
        'device': device,
        'settings': SETTINGS,
        'unlabeled_frames_skipped': metadata['frame_count'] - len(labels),
        'metrics': metrics,
        'frames': records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write('\n')
    print(f'Saved {len(records)} scored frames to {output}')
