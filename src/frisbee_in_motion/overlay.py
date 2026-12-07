"""Render saved disc prediction JSON files as annotated MP4 overlays."""

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from .annotation import source_metadata
from .disc_baseline import load_disc_predictions, load_disc_samples


SOURCE_COLORS = {
    'yolo': (0, 220, 255),
    'tracknet': (60, 230, 80),
    'hybrid': (255, 100, 220),
    'kalman': (0, 140, 255),
}
DEFAULT_COLOR = (0, 220, 255)


def _detection_color(detection, model_name, frame_status, is_top):
    if frame_status == 'motion_predicted':
        return SOURCE_COLORS['kalman']
    source_name = detection.get('source') or model_name
    base = SOURCE_COLORS.get(source_name, DEFAULT_COLOR)
    if is_top:
        return base
    return tuple(max(40, int(channel * 0.65)) for channel in base)


def draw_prediction_frame(
    image,
    record,
    model_name='yolo',
    crop_offset=(0, 0),
    gt_label=None,
    top_only=False,
):
    """Return a copy of image with prediction markers, GT overlay, and HUD drawn."""
    canvas = image.copy()
    x_off, y_off = crop_offset
    frame_idx = record['frame']
    status = record.get('status', 'observed')
    detections = record['detections']
    if top_only and detections:
        detections = [max(detections, key=lambda item: item['confidence'])]

    if gt_label is not None and gt_label['visible']:
        gx, gy = gt_label['center']
        pt = (int(round(gx - x_off)), int(round(gy - y_off)))
        cv2.circle(canvas, pt, 16, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.drawMarker(canvas, pt, (255, 255, 255), cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)

    ordered = sorted(enumerate(detections), key=lambda item: item[1]['confidence'], reverse=True)
    for rank, (_orig_idx, det) in enumerate(ordered):
        is_top = rank == 0
        color = _detection_color(det, model_name, status, is_top)
        cx, cy = det['center']
        center_pt = (int(round(cx - x_off)), int(round(cy - y_off)))
        xyxy = det.get('xyxy')
        thickness = 2 if is_top else 1
        if xyxy is not None:
            x0, y0, x1, y1 = xyxy
            p0 = (int(round(x0 - x_off)), int(round(y0 - y_off)))
            p1 = (int(round(x1 - x_off)), int(round(y1 - y_off)))
            cv2.rectangle(canvas, p0, p1, color, thickness, cv2.LINE_AA)
        cv2.circle(canvas, center_pt, 10 if is_top else 6, color, thickness, cv2.LINE_AA)
        cv2.circle(canvas, center_pt, 2, color, -1, cv2.LINE_AA)
        label_prefix = det.get('source') or model_name
        label_text = f"{label_prefix} {det['confidence']:.2f}"
        cv2.putText(
            canvas,
            label_text,
            (center_pt[0] + 12, max(20, center_pt[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55 if is_top else 0.45,
            color,
            thickness,
            cv2.LINE_AA,
        )

    hud = f"Frame {frame_idx}  |  {model_name}  |  {status}"
    if gt_label is not None:
        hud += f"  |  GT: {'visible' if gt_label['visible'] else 'absent'}"
    (text_w, text_h), baseline = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(canvas, (12, 10), (24 + text_w, 24 + text_h + baseline), (15, 15, 15), -1)
    hud_color = (180, 180, 180) if status == 'unavailable' else (245, 245, 245)
    cv2.putText(canvas, hud, (18, 18 + text_h), cv2.FONT_HERSHEY_SIMPLEX, 0.7, hud_color, 2, cv2.LINE_AA)
    return canvas


def render_predictions(
    source,
    predictions,
    output,
    annotations=None,
    start_frame=0,
    end_frame=None,
    top_only=False,
):
    """Render saved per-frame disc predictions onto source video and write an MP4."""
    source, predictions_path, output = Path(source), Path(predictions), Path(output)
    if output.suffix.lower() != '.mp4':
        raise ValueError('Overlay output must be an .mp4 file')
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')

    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f'Cannot open video: {source}')
        metadata = source_metadata(source, capture)
        frame_count = metadata['frame_count']
        loaded = load_disc_predictions(predictions_path, source, metadata)
        gt_samples = {}
        if annotations is not None:
            _, _, gt_samples = load_disc_samples(annotations, metadata, source)

        last_frame = frame_count - 1 if end_frame is None else end_frame
        if not 0 <= start_frame <= last_frame < frame_count:
            raise ValueError('Selected frame range is outside the clip')

        model_name = loaded.get('model', 'yolo')
        crop_offset = tuple(loaded.get('crop_offset', (0, 0)))
        records = loaded['frames']

        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as directory:
            candidate = None
            writer = None
            for index, codec in enumerate(('mp4v', 'avc1')):
                candidate = Path(directory) / f'{index}_{output.name}'
                writer = cv2.VideoWriter(
                    str(candidate),
                    cv2.VideoWriter_fourcc(*codec),
                    metadata['fps'],
                    (metadata['width'], metadata['height']),
                )
                if writer.isOpened():
                    break
                writer.release()
                writer = None
            try:
                if writer is None:
                    raise RuntimeError('Cannot open output video writer')
                for skipped in range(start_frame):
                    if not capture.grab():
                        raise RuntimeError(f'Cannot seek past frame {skipped}')
                for frame_idx in range(start_frame, last_frame + 1):
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        raise RuntimeError(f'Cannot read source frame {frame_idx}')
                    rendered = draw_prediction_frame(
                        frame,
                        records[frame_idx],
                        model_name=model_name,
                        crop_offset=crop_offset,
                        gt_label=gt_samples.get(frame_idx),
                        top_only=top_only,
                    )
                    writer.write(rendered)
            finally:
                if writer is not None:
                    writer.release()
            output.hardlink_to(candidate)
    finally:
        capture.release()

    print(f'Saved overlay for {last_frame - start_frame + 1} frames to {output}')
