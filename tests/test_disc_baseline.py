import json
import sys
from types import SimpleNamespace

import cv2
import pytest

from frisbee_in_motion.disc_baseline import (
    evaluate_disc,
    save_disc_predictions,
    score_predictions,
    source_coordinates,
)


class FakeCapture:
    def __init__(self):
        self.frames = [0, 1, 2]
        self.position = 0
        self.current = None

    def isOpened(self):
        return True

    def get(self, property_id):
        return {
            cv2.CAP_PROP_FRAME_WIDTH: 4,
            cv2.CAP_PROP_FRAME_HEIGHT: 3,
            cv2.CAP_PROP_FRAME_COUNT: len(self.frames),
            cv2.CAP_PROP_FPS: 30.0,
        }[property_id]

    def read(self):
        if self.position >= len(self.frames):
            return False, None
        self.current = self.frames[self.position]
        self.position += 1
        return True, self.current

    def grab(self):
        if self.position >= len(self.frames):
            return False
        self.current = self.frames[self.position]
        self.position += 1
        return True

    def retrieve(self):
        return True, self.current

    def release(self):
        pass


class FakeBoxes:
    def __init__(self, rows):
        self.rows = rows

    def cpu(self):
        return self

    def tolist(self):
        return self.rows


class FakeYOLO:
    def __init__(self, _weights):
        pass

    def predict(self, image, **_kwargs):
        boxes = [[1, 0, 3, 2, 0.8, 29]] if image in (0, 2) else []
        return [SimpleNamespace(boxes=SimpleNamespace(data=FakeBoxes(boxes)))]


def install_fake_video(monkeypatch):
    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=FakeYOLO))
    monkeypatch.setattr(cv2, 'VideoCapture', lambda _source: FakeCapture())


def test_scoring_uses_top_confidence_and_counts_missed_detections():
    visible = {'visible': True, 'center': [100, 100]}
    invisible = {'visible': False, 'center': None}
    hit = {'center': [105, 100], 'confidence': 0.4}
    wrong = {'center': [300, 100], 'confidence': 0.9}
    records = [
        {'label': visible, 'detections': [hit]},
        {'label': visible, 'detections': [hit, wrong]},
        {'label': visible, 'detections': []},
        {'label': invisible, 'detections': [wrong]},
    ]
    result = score_predictions(records, diagonal=1000)
    assert result['coverage'] == pytest.approx(2 / 3)
    assert result['localization_success'] == pytest.approx(1 / 3)
    assert result['median_normalized_center_error'] == pytest.approx((0.005 + 0.2) / 2)
    assert result['not_visible_frames_with_prediction'] == 1
    assert records[2]['normalized_error'] is None


def test_prediction_export_covers_every_frame_and_evaluation_reuses_it(tmp_path, monkeypatch):
    install_fake_video(monkeypatch)
    source = tmp_path / 'clip.mp4'
    weights = tmp_path / 'weights.pt'
    weights.touch()
    prediction_file = tmp_path / 'predictions.json'
    annotation_file = tmp_path / 'annotations.json'
    metadata = {
        'file': source.name,
        'width': 4,
        'height': 3,
        'frame_count': 3,
        'fps': 30.0,
    }
    annotation_file.write_text(json.dumps({
        'version': 1,
        'source': metadata,
        'disc': {
            '0': {'visible': True, 'center': [2, 1]},
            '2': {'visible': False, 'center': None},
        },
    }))

    save_disc_predictions(source, prediction_file, weights)
    predictions = json.loads(prediction_file.read_text())
    assert [frame['frame'] for frame in predictions['frames']] == [0, 1, 2]
    assert predictions['frames'][0]['detections'][0]['center'] == [2, 1]
    assert predictions['frames'][1]['detections'] == []

    report_file = tmp_path / 'evaluation.json'
    evaluate_disc(source, annotation_file, report_file, weights, 'cpu', prediction_file)
    report = json.loads(report_file.read_text())
    assert report['metrics']['localization_success'] == 1
    assert report['metrics']['not_visible_frames_with_prediction'] == 1
    assert [frame['frame'] for frame in report['frames']] == [0, 2]

    direct_report = tmp_path / 'direct-evaluation.json'
    evaluate_disc(source, annotation_file, direct_report, weights, 'cpu')
    assert json.loads(direct_report.read_text())['metrics'] == report['metrics']


def test_masked_predictions_map_boxes_to_original_frame_coordinates(tmp_path, monkeypatch):
    install_fake_video(monkeypatch)
    source = tmp_path / 'masked.mp4'
    weights = tmp_path / 'weights.pt'
    weights.touch()
    source.with_suffix('.json').write_text(json.dumps({
        'frames': 3,
        'fps': 30.0,
        'output_size': [4, 3],
        'crop_xyxy': [2, 1, 6, 4],
        'field_config': {'source_size': [8, 7]},
    }))
    prediction_file = tmp_path / 'predictions.json'
    metadata = {
        'file': source.name,
        'width': 4,
        'height': 3,
        'frame_count': 3,
        'fps': 30.0,
    }

    assert source_coordinates(source, metadata) == ((8, 7), (2, 1))
    save_disc_predictions(source, prediction_file, weights)
    predictions = json.loads(prediction_file.read_text())
    assert predictions['frames'][0]['detections'][0]['xyxy'] == [3, 1, 5, 3]
    assert predictions['frames'][0]['detections'][0]['center'] == [4, 2]

    source.with_suffix('.json').write_text(json.dumps({
        'source': 'recording.mp4',
        'source_start_frame': 100,
    }))
    assert source_coordinates(source, metadata) == ((4, 3), (0, 0))


def test_evaluate_disc_accepts_point_predictions_and_temporal_annotations(tmp_path, monkeypatch):
    monkeypatch.setattr(cv2, 'VideoCapture', lambda _source: FakeCapture())
    source = tmp_path / 'clip.mp4'
    source.touch()
    metadata = {
        'file': source.name,
        'width': 4,
        'height': 3,
        'frame_count': 3,
        'fps': 30.0,
    }
    annotations = tmp_path / 'temporal.json'
    annotations.write_text(json.dumps({
        'version': 1,
        'task': 'temporal_disc',
        'source_path': str(source.resolve()),
        'source': metadata,
        'frame_range': {'start': 0, 'end': 2},
        'disc': {
            '0': {'state': 'uncertain', 'center': None},
            '1': {'state': 'visible', 'center': [2, 1]},
            '2': {'state': 'absent', 'center': None},
        },
        'scene_cuts': [],
        'cursor': {'frame': 2, 'mode': 'disc'},
    }))
    predictions = tmp_path / 'tracknet_preds.json'
    predictions.write_text(json.dumps({
        'version': 1,
        'model': 'tracknet',
        'source': str(source.resolve()),
        'source_metadata': metadata,
        'coordinate_space': 'original_frame_pixels',
        'checkpoint': 'model.pt',
        'device': 'cpu',
        'settings': {'sequence_length': 3},
        'frames': [
            {'frame': 0, 'status': 'unavailable', 'detections': []},
            {'frame': 1, 'status': 'observed', 'detections': [
                {'xyxy': None, 'center': [2.0, 1.0], 'confidence': 0.9, 'source': 'tracknet'},
            ]},
            {'frame': 2, 'status': 'unavailable', 'detections': []},
        ],
    }))

    report_file = tmp_path / 'eval.json'
    evaluate_disc(source, annotations, report_file, 'unused.pt', 'cpu', predictions)
    report = json.loads(report_file.read_text())
    assert report['model'] == 'tracknet'
    assert report['weights'] == 'model.pt'
    assert report['metrics']['labeled_frames'] == 2
    assert report['metrics']['visible_frames'] == 1
    assert report['metrics']['not_visible_frames'] == 1
    assert report['metrics']['localization_success'] == 1.0
    assert report['metrics']['not_visible_frames_with_prediction'] == 0
