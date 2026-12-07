import json

import cv2
import numpy as np
import pytest

from frisbee_in_motion.overlay import draw_prediction_frame, render_predictions


class FakeCapture:
    def __init__(self, frames):
        self.frames = frames
        self.position = 0

    def isOpened(self):
        return True

    def get(self, property_id):
        height, width = self.frames[0].shape[:2]
        return {
            cv2.CAP_PROP_FRAME_WIDTH: width,
            cv2.CAP_PROP_FRAME_HEIGHT: height,
            cv2.CAP_PROP_FRAME_COUNT: len(self.frames),
            cv2.CAP_PROP_FPS: 30.0,
        }[property_id]

    def grab(self):
        if self.position >= len(self.frames):
            return False
        self.position += 1
        return True

    def read(self):
        if self.position >= len(self.frames):
            return False, None
        image = self.frames[self.position]
        self.position += 1
        return True, image

    def release(self):
        pass


class FakeWriter:
    def __init__(self, path, written_frames):
        self.path = path
        self.written_frames = written_frames

    def isOpened(self):
        return True

    def write(self, frame):
        self.written_frames.append(frame)

    def release(self):
        open(self.path, 'wb').close()


def test_draw_prediction_frame_draws_markers_boxes_and_top_only():
    image = np.zeros((100, 120, 3), dtype=np.uint8)
    record = {
        'frame': 2,
        'status': 'observed',
        'detections': [
            {'xyxy': None, 'center': [70.0, 50.0], 'confidence': 0.9, 'source': 'tracknet'},
            {'xyxy': [10, 10, 20, 20], 'center': [15.0, 15.0], 'confidence': 0.3, 'source': 'yolo'},
        ],
    }
    drawn_all = draw_prediction_frame(
        image,
        record,
        model_name='tracknet',
        crop_offset=(10, 10),
        gt_label={'visible': True, 'center': [70, 50]},
        top_only=False,
    )
    # Secondary YOLO box at (15-10, 15-10) = (5, 5) is drawn when top_only=False
    assert drawn_all[5, 5].sum() > 0

    drawn_top = draw_prediction_frame(
        image,
        record,
        model_name='tracknet',
        crop_offset=(10, 10),
        top_only=True,
    )
    assert drawn_top[5, 5].sum() == 0
    assert drawn_top[40, 60].sum() > 0


def test_render_predictions_slices_range_and_refuses_overwrite(tmp_path, monkeypatch):
    source = tmp_path / 'clip.mp4'
    source.touch()
    metadata = {
        'file': source.name,
        'width': 64,
        'height': 48,
        'frame_count': 4,
        'fps': 30.0,
    }
    predictions = tmp_path / 'preds.json'
    predictions.write_text(json.dumps({
        'version': 1,
        'model': 'tracknet',
        'source': str(source.resolve()),
        'source_metadata': metadata,
        'coordinate_space': 'original_frame_pixels',
        'frames': [
            {'frame': 0, 'status': 'unavailable', 'detections': []},
            {'frame': 1, 'status': 'observed', 'detections': [
                {'xyxy': None, 'center': [32.0, 24.0], 'confidence': 0.8, 'source': 'tracknet'},
            ]},
            {'frame': 2, 'status': 'observed', 'detections': []},
            {'frame': 3, 'status': 'unavailable', 'detections': []},
        ],
    }))
    annotations = tmp_path / 'ann.json'
    annotations.write_text(json.dumps({
        'version': 1,
        'task': 'temporal_disc',
        'source_path': str(source.resolve()),
        'source': metadata,
        'frame_range': {'start': 0, 'end': 3},
        'disc': {
            '1': {'state': 'visible', 'center': [30, 24]},
            '2': {'state': 'absent', 'center': None},
        },
        'scene_cuts': [],
        'cursor': {'frame': 2, 'mode': 'disc'},
    }))

    frames = [np.zeros((48, 64, 3), dtype=np.uint8) for _ in range(4)]
    written = []
    monkeypatch.setattr(cv2, 'VideoCapture', lambda _src: FakeCapture(frames))
    monkeypatch.setattr(cv2, 'VideoWriter', lambda path, *_args: FakeWriter(path, written))

    output = tmp_path / 'overlay.mp4'
    render_predictions(
        source,
        predictions,
        output,
        annotations=annotations,
        start_frame=1,
        end_frame=2,
    )
    assert output.is_file()
    assert len(written) == 2

    with pytest.raises(FileExistsError):
        render_predictions(source, predictions, output)
