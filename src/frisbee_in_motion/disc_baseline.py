"""Evaluate pretrained YOLO11s disc detections against manual frame labels."""

import json
import math
from pathlib import Path
from statistics import median

import cv2

from .annotation import source_metadata


SETTINGS = {'classes': [29], 'imgsz': 2560, 'conf': 0.25, 'rect': True}
PREDICTION_VERSION = 1
COORDINATE_SPACE = 'original_frame_pixels'
PREDICTION_STATUSES = {'observed', 'motion_predicted', 'unavailable'}


def _is_finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def source_coordinates(source, metadata):
    sidecar_path = source.with_suffix('.json')
    if not sidecar_path.is_file():
        return (metadata['width'], metadata['height']), (0, 0)

    sidecar = json.loads(sidecar_path.read_text())
    if not isinstance(sidecar, dict):
        raise ValueError('Mask sidecar must contain a JSON object')
    if 'crop_xyxy' not in sidecar:
        if any(key in sidecar for key in ('field_config', 'output_size', 'method')):
            raise ValueError('Mask sidecar is missing crop coordinates')
        return (metadata['width'], metadata['height']), (0, 0)
    crop = sidecar.get('crop_xyxy')
    field_config = sidecar.get('field_config')
    source_size = field_config.get('source_size') if isinstance(field_config, dict) else None
    output_size = sidecar.get('output_size')
    if (
        not isinstance(crop, list) or len(crop) != 4
        or not isinstance(source_size, list) or len(source_size) != 2
        or not isinstance(output_size, list) or len(output_size) != 2
        or sidecar.get('frames') != metadata['frame_count']
        or not isinstance(sidecar.get('fps'), (int, float))
        or not math.isclose(sidecar['fps'], metadata['fps'], abs_tol=0.01)
        or output_size != [metadata['width'], metadata['height']]
    ):
        raise ValueError('Mask sidecar does not match the input clip')

    x0, y0, x1, y1 = crop
    width, height = source_size
    if (
        any(type(value) is not int for value in (*crop, *source_size))
        or not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height)
        or (x1 - x0, y1 - y0) != (metadata['width'], metadata['height'])
    ):
        raise ValueError('Mask sidecar has invalid crop coordinates')
    return (width, height), (x0, y0)


def infer_disc_frames(capture, source, metadata, weights, device, frame_indices=None):
    from ultralytics import YOLO

    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(f'Weights not found: {weights}')
    original_size, (x0, y0) = source_coordinates(source, metadata)
    model = YOLO(str(weights))
    selected = None if frame_indices is None else set(frame_indices)
    frames = []
    final_frame = metadata['frame_count'] if selected is None else max(selected, default=-1) + 1
    for frame in range(final_frame):
        if selected is None:
            ok, image = capture.read()
        else:
            ok = capture.grab()
            image = None
            if ok and frame in selected:
                ok, image = capture.retrieve()
        if not ok:
            raise RuntimeError(f'Cannot read source frame {frame}')
        if image is None:
            continue
        result = model.predict(image, device=device, verbose=False, **SETTINGS)[0]
        detections = []
        for left, top, right, bottom, confidence, _class in result.boxes.data.cpu().tolist():
            detections.append({
                'xyxy': [left + x0, top + y0, right + x0, bottom + y0],
                'center': [(left + right) / 2 + x0, (top + bottom) / 2 + y0],
                'confidence': confidence,
            })
        frames.append({'frame': frame, 'detections': detections})
        if len(frames) % 25 == 0:
            print(f'Processed {len(frames)} frames', flush=True)

    return {
        'version': PREDICTION_VERSION,
        'model': 'yolo',
        'source': str(source.resolve()),
        'source_metadata': metadata,
        'coordinate_space': COORDINATE_SPACE,
        'original_size': list(original_size),
        'crop_offset': [x0, y0],
        'weights': str(weights),
        'device': device,
        'settings': SETTINGS,
        'frames': frames,
    }


def save_disc_predictions(source, output, weights='yolo11s.pt', device='cpu'):
    source, output = Path(source), Path(output)
    if output.suffix.lower() != '.json':
        raise ValueError('Disc predictions output must be a JSON file')
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f'Cannot open video: {source}')
        metadata = source_metadata(source, capture)
        report = infer_disc_frames(capture, source, metadata, weights, device)
    finally:
        capture.release()

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write('\n')
    print(f'Saved predictions for {len(report["frames"])} frames to {output}')


def load_disc_predictions(path, source, metadata):
    predictions = json.loads(Path(path).read_text())
    if (
        not isinstance(predictions, dict)
        or predictions.get('version') != PREDICTION_VERSION
        or predictions.get('source') != str(source.resolve())
        or predictions.get('source_metadata') != metadata
        or predictions.get('coordinate_space') != COORDINATE_SPACE
    ):
        raise ValueError('Prediction file does not match the input clip or coordinate schema')
    frames = predictions.get('frames')
    if not isinstance(frames, list) or len(frames) != metadata['frame_count']:
        raise ValueError('Prediction file must contain every source frame')
    for index, record in enumerate(frames):
        if (
            not isinstance(record, dict)
            or record.get('frame') != index
            or not isinstance(record.get('detections'), list)
        ):
            raise ValueError(f'Invalid prediction record for frame {index}')
        status = record.get('status')
        if status is not None and (
            not isinstance(status, str)
            or status not in PREDICTION_STATUSES
            or (status == 'unavailable' and record['detections'])
        ):
            raise ValueError(f'Invalid prediction status for frame {index}')
        for detection in record['detections']:
            if not isinstance(detection, dict):
                raise ValueError(f'Invalid detection on frame {index}')
            box, center, confidence = (
                detection.get('xyxy'), detection.get('center'), detection.get('confidence')
            )
            box_valid = box is None or (
                isinstance(box, list) and len(box) == 4 and all(_is_finite_number(v) for v in box)
            )
            source_name = detection.get('source')
            source_valid = source_name is None or (isinstance(source_name, str) and bool(source_name))
            if (
                not box_valid
                or not source_valid
                or not isinstance(center, list) or len(center) != 2
                or not all(_is_finite_number(value) for value in (*center, confidence))
            ):
                raise ValueError(f'Invalid detection on frame {index}')
    return predictions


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

    is_temporal = labels.get('task') == 'temporal_disc'
    samples = {}
    for index, label in labels['disc'].items():
        frame = int(index)
        if not 0 <= frame < metadata['frame_count']:
            raise ValueError(f'Invalid annotation for frame {index}')
        if is_temporal:
            state = label.get('state')
            center = label.get('center')
            if state == 'uncertain':
                continue
            if state not in ('visible', 'absent'):
                raise ValueError(f'Invalid annotation for frame {index}')
            visible = state == 'visible'
        else:
            visible, center = label['visible'], label['center']
            if type(visible) is not bool:
                raise ValueError(f'Invalid annotation for frame {index}')
        if visible:
            if not isinstance(center, list) or len(center) != 2 or not (
                0 <= center[0] < original['width'] and 0 <= center[1] < original['height']
            ):
                raise ValueError(f'Invalid disc center for frame {index}')
        elif center is not None:
            raise ValueError(f'Invisible disc has a center on frame {index}')
        samples[frame] = {'visible': visible, 'center': center}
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


def evaluate_disc(source, annotations, output, weights, device, predictions=None):
    source, output, weights = Path(source), Path(output), Path(weights)
    if output.suffix.lower() != '.json':
        raise ValueError('Disc evaluation output must be a JSON file')
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')

    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f'Cannot open video: {source}')
        metadata = source_metadata(source, capture)
        original, _, labels = load_disc_samples(annotations, metadata, source)
        if predictions is None:
            inference = infer_disc_frames(
                capture, source, metadata, weights, device, frame_indices=labels
            )
        else:
            prediction_metadata = load_disc_predictions(predictions, source, metadata)
    finally:
        capture.release()

    if predictions is None:
        prediction_frames = inference['frames']
        prediction_metadata = inference
    else:
        prediction_frames = prediction_metadata['frames']
    by_frame = {record['frame']: record['detections'] for record in prediction_frames}
    records = [
        {'frame': frame, 'label': label, 'detections': by_frame[frame]}
        for frame, label in labels.items()
    ]
    metrics = score_predictions(records, math.hypot(original['width'], original['height']))
    report = {
        'source': str(source),
        'annotations': str(annotations),
        'model': prediction_metadata.get('model', 'yolo'),
        'weights': prediction_metadata.get('weights') or prediction_metadata.get('checkpoint'),
        'device': prediction_metadata.get('device'),
        'settings': prediction_metadata.get('settings'),
        'unlabeled_frames_skipped': metadata['frame_count'] - len(labels),
        'metrics': metrics,
        'frames': records,
    }
    if predictions is not None:
        report['prediction_file'] = str(predictions)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write('\n')
    print(f'Saved {len(records)} scored frames to {output}')
