"""Desktop tool for labeling disc centers and field landmarks."""

import json
import math
from bisect import bisect_left
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np


LANDMARKS = tuple(
    f'end_{end}_side_{side}_{feature}'
    for feature in ('corner', 'goal_line')
    for end in ('a', 'b')
    for side in ('a', 'b')
)
WINDOW = 'Frisbee In Motion - Annotator'


def sampled_frames(count, fps, label_fps):
    """Select the source frame nearest to each regularly spaced sample time."""
    if not math.isfinite(label_fps) or label_fps <= 0:
        raise ValueError('Annotation rate must be a finite positive number')
    rate = min(label_fps, fps)
    samples = max(1, math.ceil(count * (rate / fps)))
    return [
        frame
        for tick in range(samples)
        if (frame := round(tick * fps / rate)) < count
    ]


def source_metadata(source, capture):
    metadata = {
        'file': source.name,
        'width': int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'frame_count': int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        'fps': capture.get(cv2.CAP_PROP_FPS),
    }
    fps = metadata['fps']
    if not math.isfinite(fps) or min(fps, metadata['width'], metadata['height'], metadata['frame_count']) <= 0:
        raise ValueError('Video must have a valid resolution, frame count, and frame rate')
    sidecar = source.with_suffix('.json')
    if sidecar.is_file():
        clip = json.loads(sidecar.read_text())
        if isinstance(clip, dict) and 'source' in clip and 'source_start_frame' in clip:
            metadata['recording'] = clip['source']
            metadata['recording_start_frame'] = clip['source_start_frame']
    return metadata


def load_annotations(path, source, label_fps):
    header = {'version': 1, 'source': source, 'sample_fps': min(label_fps, source['fps'])}
    if not path.exists():
        return {**header, 'disc': {}, 'field': {}, 'cursor': {'frame': 0, 'mode': 'disc'}}
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or any(data.get(key) != value for key, value in header.items()):
        raise ValueError('Existing output uses a different source, sample rate, or schema version')
    cursor = data.get('cursor')
    if (
        not isinstance(data.get('disc'), dict)
        or not isinstance(data.get('field'), dict)
        or not isinstance(cursor, dict)
        or type(cursor.get('frame')) is not int
        or not 0 <= cursor['frame'] < source['frame_count']
        or cursor.get('mode') not in ('disc', 'field')
    ):
        raise ValueError('Existing output has invalid annotations or cursor')
    return data


def save_annotations(path, data):
    """Write a complete copy before replacing the saved labels."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(mode='w', dir=path.parent, encoding='utf-8', delete=False) as output:
            temp = Path(output.name)
            json.dump(data, output, indent=2)
            output.write('\n')
        temp.replace(path)
    finally:
        if temp:
            temp.unlink(missing_ok=True)


class Annotator:
    def __init__(self, capture, output, labels, frames):
        self.capture = capture
        self.output = output
        self.labels = labels
        self.frames = frames
        self.source = labels['source']
        self.cursor = labels['cursor']
        self.landmark = 0
        self.zoom = None
        self.viewport = (0, 0, self.source['width'], self.source['height'])
        self.decoded = -1
        self.image = None
        self.pending_clicks = []
        width, height = self.viewport[2:]
        scale = min(1, 1120 / width, 590 / height)
        self.display_width = max(1, round(width * scale))
        self.display_height = max(1, round(height * scale))

    def current_image(self):
        frame = self.cursor['frame']
        if frame != self.decoded:
            if frame != self.decoded + 1 and not self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame):
                raise RuntimeError(f'Cannot seek to frame {frame}')
            ok, image = self.capture.read()
            if not ok:
                raise RuntimeError(f'Cannot read frame {frame}')
            self.image = image
            self.decoded = frame
        return self.image

    def render(self):
        image = self.current_image()
        height, width = image.shape[:2]
        self.viewport = self.zoom or (0, 0, width, height)
        x0, y0, crop_width, crop_height = self.viewport
        cropped = image[y0:y0 + crop_height, x0:x0 + crop_width]
        view = cv2.resize(cropped, (self.display_width, self.display_height))
        frame = str(self.cursor['frame'])
        if self.cursor['mode'] == 'disc':
            label = self.labels['disc'].get(frame)
            status = 'Disc: unlabeled' if label is None else 'Disc: not visible'
            if label and label['visible']:
                self.draw_point(view, label['center'], 'Disc')
                status = f"Disc: {label['center']}"
            actions = ['Click disc center  |  N: not visible  |  X: clear label']
        else:
            points = self.labels['field'].get(frame, {})
            for index, landmark in enumerate(LANDMARKS, start=1):
                if landmark in points:
                    self.draw_point(view, points[landmark], str(index))
            selected = LANDMARKS[self.landmark].replace('_', ' ')
            status = f'Field: {len(points)}/8 points  |  Selected: {self.landmark + 1} ({selected})'
            actions = [
                '1-4: corners (AA AB BA BB)  |  5-8: goal-line/sideline intersections (same order)',
                'Click selected point  |  X: clear selected point',
            ]

        position = self.cursor['frame'] / self.source['fps']
        lines = [
            f"{self.source['file']}  |  Frame {frame}/{self.source['frame_count'] - 1}  |  {position:.2f}s",
            status,
            *actions,
            'A/D: previous/next  |  S/W: -/+ 1s  |  M: disc/field  |  Right-click: zoom  |  Q: quit',
        ]
        panel = np.zeros((self.display_height + 112, max(750, self.display_width), 3), dtype=np.uint8)
        panel[:self.display_height, :self.display_width] = view
        for line, message in enumerate(lines, start=1):
            cv2.putText(panel, message, (10, self.display_height + line * 21),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.47, (240, 240, 240), 1, cv2.LINE_AA)
        return panel

    def draw_point(self, view, point, label):
        x0, y0, width, height = self.viewport
        if x0 <= point[0] < x0 + width and y0 <= point[1] < y0 + height:
            x = int((point[0] - x0 + 0.5) * self.display_width / width)
            y = int((point[1] - y0 + 0.5) * self.display_height / height)
            cv2.drawMarker(view, (x, y), (0, 0, 0), cv2.MARKER_CROSS, 16, 3)
            cv2.drawMarker(view, (x, y), (50, 255, 255), cv2.MARKER_CROSS, 16, 1)
            cv2.putText(view, label, (x + 9, max(12, y - 7)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (50, 255, 255), 1, cv2.LINE_AA)

    def queue_click(self, event, x, y, _flags, _userdata):
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            self.pending_clicks.append((event, x, y))

    def click(self, event, x, y):
        if not (0 <= x < self.display_width and 0 <= y < self.display_height):
            return
        x0, y0, width, height = self.viewport
        point = [x0 + int((x + 0.5) * width / self.display_width),
                 y0 + int((y + 0.5) * height / self.display_height)]
        if event == cv2.EVENT_RBUTTONDOWN:
            if self.zoom:
                self.zoom = None
            else:
                zoom_width, zoom_height = max(1, width // 4), max(1, height // 4)
                left = max(0, min(point[0] - zoom_width // 2, width - zoom_width))
                top = max(0, min(point[1] - zoom_height // 2, height - zoom_height))
                self.zoom = left, top, zoom_width, zoom_height
            return
        frame = str(self.cursor['frame'])
        if self.cursor['mode'] == 'disc':
            self.labels['disc'][frame] = {'visible': True, 'center': point}
        else:
            self.labels['field'].setdefault(frame, {})[LANDMARKS[self.landmark]] = point
        save_annotations(self.output, self.labels)

    def handle_key(self, key):
        mode = self.cursor['mode']
        frame = self.cursor['frame']
        frame_key = str(frame)
        if key in ('\t', 'm'):
            self.cursor['mode'] = 'field' if mode == 'disc' else 'disc'
            if mode == 'field':
                self.cursor['frame'] = self.nearest_sample(frame)
        elif key in ('a', 'd', 's', 'w'):
            direction = -1 if key in ('a', 's') else 1
            if mode == 'disc' and key in ('a', 'd'):
                index = bisect_left(self.frames, frame) + direction
                self.cursor['frame'] = self.frames[min(max(index, 0), len(self.frames) - 1)]
            else:
                step = round(self.source['fps']) if key in ('s', 'w') else 1
                target = min(max(frame + direction * max(1, step), 0), self.source['frame_count'] - 1)
                self.cursor['frame'] = self.nearest_sample(target) if mode == 'disc' else target
        elif key == 'n' and mode == 'disc':
            self.labels['disc'][frame_key] = {'visible': False, 'center': None}
        elif key == 'x':
            if mode == 'disc':
                self.labels['disc'].pop(frame_key, None)
            elif points := self.labels['field'].get(frame_key):
                points.pop(LANDMARKS[self.landmark], None)
                if not points:
                    del self.labels['field'][frame_key]
        elif mode == 'field' and key in '12345678':
            self.landmark = int(key) - 1
            return True
        else:
            return False
        save_annotations(self.output, self.labels)
        return True

    def nearest_sample(self, frame):
        index = bisect_left(self.frames, frame)
        neighbors = self.frames[max(index - 1, 0):index + 1]
        return min(neighbors, key=lambda sample: abs(frame - sample))

    def run(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        try:
            cv2.imshow(WINDOW, self.render())
            cv2.setMouseCallback(WINDOW, self.queue_click)
            while True:
                key = cv2.waitKey(30) & 0xff
                for click in self.pending_clicks:
                    self.click(*click)
                redraw = bool(self.pending_clicks)
                self.pending_clicks.clear()
                if key in (ord('q'), ord('Q'), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) == 0:
                    return
                if key != 255:
                    redraw = self.handle_key(chr(key).lower()) or redraw
                if redraw:
                    cv2.imshow(WINDOW, self.render())
        finally:
            cv2.destroyAllWindows()


def annotate(source, output, label_fps):
    source = Path(source)
    output = Path(output) if output else Path('data/annotations') / f'{source.stem}.json'
    if output.suffix.lower() != '.json' or output.resolve() == source.with_suffix('.json').resolve():
        raise ValueError('Choose a JSON output separate from the clip metadata sidecar')
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f'Cannot open video: {source}')
        metadata = source_metadata(source, capture)
        frames = sampled_frames(metadata['frame_count'], metadata['fps'], label_fps)
        labels = load_annotations(output, metadata, label_fps)
        print(f'Saving annotations to {output}', flush=True)
        Annotator(capture, output, labels, frames).run()
    except cv2.error as exc:
        raise RuntimeError(f'OpenCV annotator failed: {exc}') from exc
    finally:
        capture.release()
