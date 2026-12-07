"""Consecutive-frame disc annotations for temporal-model training."""

import json
import math
from pathlib import Path

import cv2
import numpy as np

from .annotation import Annotator, save_annotations, source_metadata


TEMPORAL_STATES = {'visible', 'absent', 'uncertain'}


def load_temporal_annotations(path, source_path, source, start_frame, end_frame):
    header = {
        'version': 1,
        'task': 'temporal_disc',
        'source_path': str(source_path.resolve()),
        'source': source,
        'frame_range': {'start': start_frame, 'end': end_frame},
    }
    if not path.exists():
        return {
            **header,
            'disc': {},
            'scene_cuts': [],
            'cursor': {'frame': start_frame, 'mode': 'disc'},
        }

    data = json.loads(path.read_text())
    if not isinstance(data, dict) or any(data.get(key) != value for key, value in header.items()):
        raise ValueError('Existing temporal labels use a different clip, frame range, or schema')
    if (
        not isinstance(data.get('disc'), dict)
        or not isinstance(data.get('scene_cuts'), list)
        or not isinstance(data.get('cursor'), dict)
        or type(data['cursor'].get('frame')) is not int
        or not start_frame <= data['cursor']['frame'] <= end_frame
        or data['cursor'].get('mode') != 'disc'
    ):
        raise ValueError('Existing temporal labels have invalid annotations or cursor')

    scene_cuts = data['scene_cuts']
    if (
        any(type(frame) is not int or not start_frame <= frame <= end_frame for frame in scene_cuts)
        or scene_cuts != sorted(set(scene_cuts))
    ):
        raise ValueError('Scene cuts must be unique, sorted frame indices within the selected range')

    for frame_key, label in data['disc'].items():
        try:
            frame = int(frame_key)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'Invalid temporal label frame {frame_key}') from exc
        if (
            str(frame) != frame_key
            or not start_frame <= frame <= end_frame
            or not isinstance(label, dict)
            or label.get('state') not in TEMPORAL_STATES
        ):
            raise ValueError(f'Invalid temporal label for frame {frame_key}')
        center = label.get('center')
        if label['state'] == 'visible':
            if not isinstance(center, list) or len(center) != 2 or not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                and 0 <= value < limit
                for value, limit in zip(center, (source['width'], source['height']))
            ):
                raise ValueError(f'Visible disc label on frame {frame} needs an in-frame center')
        elif center is not None:
            raise ValueError(f'{label["state"]} disc label on frame {frame} must have a null center')
    return data


class TemporalAnnotator(Annotator):
    def render(self):
        image = self.current_image()
        height, width = image.shape[:2]
        self.viewport = self.zoom or (0, 0, width, height)
        x0, y0, crop_width, crop_height = self.viewport
        cropped = image[y0:y0 + crop_height, x0:x0 + crop_width]
        view = cv2.resize(cropped, (self.display_width, self.display_height))
        frame = self.cursor['frame']
        label = self.labels['disc'].get(str(frame))
        state = 'unlabeled' if label is None else label['state']
        if label and label['state'] == 'visible':
            self.draw_point(view, label['center'], 'Disc')
        cut = '  |  SCENE CUT' if frame in self.labels['scene_cuts'] else ''
        position = frame / self.source['fps']
        lines = [
            f"{self.source['file']}  |  Frame {frame}/{self.labels['frame_range']['end']}  |  {position:.2f}s",
            f'Disc: {state}{cut}',
            'Click center: visible  |  N: confidently absent  |  U: uncertain/occluded  |  X: clear label',
            'A/D: previous/next frame  |  S/W: -/+ 1s  |  C: toggle scene cut  |  Right-click: zoom  |  Q: quit',
        ]
        panel = np.zeros((self.display_height + 112, max(750, self.display_width), 3), dtype=np.uint8)
        panel[:self.display_height, :self.display_width] = view
        for line, message in enumerate(lines, start=1):
            cv2.putText(panel, message, (10, self.display_height + line * 21),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.47, (240, 240, 240), 1, cv2.LINE_AA)
        return panel

    def click(self, event, x, y):
        if event == cv2.EVENT_RBUTTONDOWN:
            return super().click(event, x, y)
        if event != cv2.EVENT_LBUTTONDOWN or not (
            0 <= x < self.display_width and 0 <= y < self.display_height
        ):
            return
        x0, y0, width, height = self.viewport
        point = [
            x0 + int((x + 0.5) * width / self.display_width),
            y0 + int((y + 0.5) * height / self.display_height),
        ]
        self.labels['disc'][str(self.cursor['frame'])] = {'state': 'visible', 'center': point}
        save_annotations(self.output, self.labels)

    def handle_key(self, key):
        frame = self.cursor['frame']
        if key in ('a', 'd', 's', 'w'):
            direction = -1 if key in ('a', 's') else 1
            step = round(self.source['fps']) if key in ('s', 'w') else 1
            start = self.labels['frame_range']['start']
            end = self.labels['frame_range']['end']
            self.cursor['frame'] = min(max(frame + direction * max(1, step), start), end)
        elif key in ('n', 'u'):
            state = 'absent' if key == 'n' else 'uncertain'
            self.labels['disc'][str(frame)] = {'state': state, 'center': None}
        elif key == 'x':
            self.labels['disc'].pop(str(frame), None)
        elif key == 'c':
            scene_cuts = self.labels['scene_cuts']
            if frame in scene_cuts:
                scene_cuts.remove(frame)
            else:
                scene_cuts.append(frame)
                scene_cuts.sort()
        else:
            return False
        save_annotations(self.output, self.labels)
        return True


def annotate_temporal(source, output, start_frame, end_frame):
    source = Path(source)
    output = (
        Path(output) if output else
        Path('data/temporal_annotations') / f'{source.stem}_{start_frame}_{end_frame}.json'
    )
    if output.suffix.lower() != '.json' or output.resolve() == source.with_suffix('.json').resolve():
        raise ValueError('Choose a JSON output separate from the clip metadata sidecar')

    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f'Cannot open video: {source}')
        metadata = source_metadata(source, capture)
        if not 0 <= start_frame <= end_frame < metadata['frame_count']:
            raise ValueError('Selected inclusive frame range is outside the clip')
        labels = load_temporal_annotations(output, source, metadata, start_frame, end_frame)
        print(f'Saving consecutive-frame labels to {output}', flush=True)
        TemporalAnnotator(capture, output, labels, list(range(start_frame, end_frame + 1))).run()
    except cv2.error as exc:
        raise RuntimeError(f'OpenCV annotator failed: {exc}') from exc
    finally:
        capture.release()
