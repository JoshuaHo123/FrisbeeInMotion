"""Track people within one camera shot and export the same tracks as video and JSON."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from .annotation import source_metadata


SETTINGS = {'classes': [0], 'imgsz': 1280, 'conf': 0.10, 'persist': True}
TRACK_COLORS = ((63, 224, 255), (180, 233, 80), (255, 162, 80), (242, 121, 215), (119, 186, 255))


def tracking_geometry(source, metadata):
    """Return the original clip, its size, the crop offset, and any known shot boundaries."""
    path = source.with_suffix('.json')
    sidecar = json.loads(path.read_text()) if path.is_file() else {}
    if not isinstance(sidecar, dict):
        raise ValueError(f'Expected an object in the clip sidecar: {path}')
    size = [metadata['width'], metadata['height']]
    if 'crop_xyxy' not in sidecar:
        return str(source), size, (0, 0), sidecar.get('scene_cuts', [])
    try:
        original = sidecar['source']
        config = sidecar['field_config']
        width, height = config['source_size']
        x0, y0, x1, y1 = sidecar['crop_xyxy']
        valid = (
            isinstance(original, str)
            and all(type(value) is int for value in (width, height, x0, y0, x1, y1))
            and 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height
            and [x1 - x0, y1 - y0] == size
            and sidecar['frames'] == metadata['frame_count']
            and math.isclose(sidecar['fps'], metadata['fps'], abs_tol=0.01)
        )
    except (KeyError, TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError(f'Crop sidecar does not match the tracking clip: {path}')
    return original, [width, height], (x0, y0), config.get('scene_cuts', [])


def tracked_players(boxes, offset):
    if boxes is None or not boxes.is_track:
        return []
    x0, y0 = offset
    return [
        {
            'track_id': int(track_id),
            'bbox_xyxy': [left + x0, top + y0, right + x0, bottom + y0],
            'confidence': confidence,
        }
        for (left, top, right, bottom), track_id, confidence in zip(
            boxes.xyxy.cpu().tolist(), boxes.id.cpu().tolist(), boxes.conf.cpu().tolist(), strict=True
        )
    ]


def draw_players(image, players, offset, frame, roster_size=None, unassigned=()):
    x0, y0 = offset
    for detection in unassigned:
        left, top, right, bottom = map(round, detection['bbox_xyxy'])
        cv2.rectangle(image, (left - x0, top - y0), (right - x0, bottom - y0), (225, 225, 225), 1)
    for player in players:
        left, top, right, bottom = player['bbox_xyxy']
        left, top, right, bottom = map(round, (left - x0, top - y0, right - x0, bottom - y0))
        track_id = player['track_id']
        color = TRACK_COLORS[track_id % len(TRACK_COLORS)]
        cv2.rectangle(image, (left, top), (right, bottom), color, 2)
        cv2.putText(image, str(track_id), (left, max(16, top - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    status = f'Player tracks: {len(players)}'
    if roster_size is not None:
        status = f'Roster matches: {len(players)}/{roster_size}'
        if unassigned:
            status += f'  |  {len(unassigned)} without ID'
    caption = f'Clip frame {frame}  |  {status}'
    cv2.putText(image, caption, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 2, cv2.LINE_AA)


def write_tracking_outputs(output, fps, size, report_data, frame_rows):
    """Publish the overlay and the matching JSON only after both are written."""
    report_path = output.with_suffix('.json')
    if output.suffix.lower() != '.mp4':
        raise ValueError('Player tracking output must be an MP4')
    if output.exists() or report_path.exists():
        raise FileExistsError('Choose a new output path for the MP4 and its JSON report')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        video = Path(directory) / output.name
        report = Path(directory) / report_path.name
        # Pad odd dimensions for the MP4 codec without shifting the image origin.
        pad_x, pad_y = (dimension % 2 for dimension in size)
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), fps,
                                 (size[0] + pad_x, size[1] + pad_y))
        frames = []
        try:
            if not writer.isOpened():
                raise RuntimeError('Cannot open player tracking video writer')
            for row, image in frame_rows:
                frames.append(row)
                if pad_x or pad_y:
                    image = cv2.copyMakeBorder(image, 0, pad_y, 0, pad_x, cv2.BORDER_CONSTANT)
                writer.write(image)
        finally:
            writer.release()
        with report.open('w') as file:
            json.dump({**report_data, 'frames': frames}, file, indent=2, allow_nan=False)
            file.write('\n')
        output.hardlink_to(video)
        try:
            report_path.hardlink_to(report)
        except OSError:
            output.unlink()
            raise
    print(f'Saved {len(frames)} frames to {output} and {report_path}')


def track_players(source, output, start, end, device, tracker='bytetrack.yaml'):
    from ultralytics import YOLO

    source, output = Path(source), Path(output)
    weights = Path('yolo11s.pt')
    settings = {**SETTINGS, 'tracker': tracker}
    if not weights.is_file():
        raise FileNotFoundError(f'Weights not found: {weights}')

    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f'Cannot open video: {source}')
        metadata = source_metadata(source, capture)
        original, original_size, offset, cuts = tracking_geometry(source, metadata)
        if not 0 <= start <= end < metadata['frame_count']:
            raise ValueError(f"Use a frame range within 0–{metadata['frame_count'] - 1}")
        if any(start < cut <= end for cut in cuts):
            raise ValueError('Frame range crosses a known camera cut. Track each shot separately.')
        if start > 0 and not capture.set(cv2.CAP_PROP_POS_FRAMES, start):
            raise RuntimeError(f'Cannot seek to frame {start}')

        report = {
            'version': 1,
            'source': str(source),
            'original_clip': original,
            'original_size': original_size,
            'input_crop_offset': offset,
            'fps': metadata['fps'],
            'start_frame': start,
            'end_frame': end,
            'weights': str(weights),
            'device': device,
            'settings': settings,
        }

        def tracked_frames():
            model = YOLO(str(weights))
            for index in range(start, end + 1):
                ok, image = capture.read()
                if not ok:
                    raise RuntimeError(f'Cannot decode source frame {index}')
                result = model.track(image, device=device, verbose=False, **settings)[0]
                players = tracked_players(result.boxes, offset)
                draw_players(image, players, offset, index)
                yield {'frame': index, 'players': players}, image
                if (index - start + 1) % 100 == 0:
                    print(f'Tracked {index - start + 1}/{end - start + 1} frames', flush=True)

        write_tracking_outputs(output, metadata['fps'], (metadata['width'], metadata['height']),
                               report, tracked_frames())
    finally:
        capture.release()
