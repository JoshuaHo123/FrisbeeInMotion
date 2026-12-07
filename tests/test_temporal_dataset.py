import json

import cv2
import numpy as np
import pytest

from frisbee_in_motion.temporal_dataset import TemporalDiscDataset


class FakeCapture:
    def __init__(self):
        self.frame_index = 0

    def isOpened(self):
        return True

    def set(self, property_id, value):
        assert property_id == cv2.CAP_PROP_POS_FRAMES
        self.frame_index = int(value)
        return True

    def read(self):
        image = np.full((3, 4, 3), self.frame_index * 30, dtype=np.uint8)
        return True, image

    def release(self):
        pass


@pytest.fixture
def temporal_manifest(tmp_path):
    source_path = tmp_path / 'clip.mp4'
    source_path.touch()
    labels_path = tmp_path / 'labels.json'
    labels = {
        'version': 1,
        'task': 'temporal_disc',
        'source_path': str(source_path.resolve()),
        'source': {
            'file': source_path.name,
            'width': 4,
            'height': 3,
            'frame_count': 7,
            'fps': 30.0,
        },
        'frame_range': {'start': 0, 'end': 6},
        'disc': {
            '0': {'state': 'uncertain', 'center': None},
            '1': {'state': 'visible', 'center': [2, 1]},
            '2': {'state': 'absent', 'center': None},
            '3': {'state': 'uncertain', 'center': None},
            '4': {'state': 'visible', 'center': [1, 1]},
            '5': {'state': 'absent', 'center': None},
            '6': {'state': 'visible', 'center': [3, 2]},
        },
        'scene_cuts': [4],
        'cursor': {'frame': 6, 'mode': 'disc'},
    }
    labels_path.write_text(json.dumps(labels))
    manifest_path = tmp_path / 'pilot_manifest.json'
    manifest_path.write_text(json.dumps({
        'schema': 'frisbee-temporal-pilot',
        'version': 1,
        'segments': [{
            'id': 'train_clip',
            'source': str(source_path),
            'split': 'train',
            'start_frame': 0,
            'end_frame': 6,
            'labels': str(labels_path),
        }],
    }))
    return manifest_path


def test_dataset_builds_sequences_heatmaps_and_skips_uncertain_and_cuts(
    temporal_manifest, monkeypatch
):
    monkeypatch.setattr(cv2, 'VideoCapture', lambda _source: FakeCapture())
    dataset = TemporalDiscDataset(
        temporal_manifest,
        'train',
        sequence_length=3,
        input_size=(4, 3),
        heatmap_scale=1,
        sigma=0.5,
    )
    try:
        assert [dataset[index]['frame_index'] for index in range(len(dataset))] == [1, 2, 5]

        visible = dataset[0]
        assert visible['frames'].shape == (3, 3, 3, 4)
        assert visible['frames'][:, 0, 0, 0].tolist() == pytest.approx([0, 30 / 255, 60 / 255])
        assert visible['heatmap'].shape == (1, 3, 4)
        assert visible['heatmap'][0, 1, 2].item() == pytest.approx(1.0)
        assert visible['state'] == 'visible'

        absent = dataset[1]
        assert absent['state'] == 'absent'
        assert absent['heatmap'].count_nonzero().item() == 0
    finally:
        dataset.close()


def test_dataset_rejects_unlabeled_frames(temporal_manifest):
    labels_path = temporal_manifest.parent / 'labels.json'
    labels = json.loads(labels_path.read_text())
    del labels['disc']['3']
    labels_path.write_text(json.dumps(labels))

    with pytest.raises(ValueError, match='must label every frame'):
        TemporalDiscDataset(temporal_manifest, 'train')


def test_dataset_rejects_a_source_assigned_to_multiple_splits(temporal_manifest):
    manifest = json.loads(temporal_manifest.read_text())
    second_segment = dict(manifest['segments'][0])
    second_segment.update({'id': 'validation_clip', 'split': 'validation'})
    manifest['segments'].append(second_segment)
    temporal_manifest.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match='appears in multiple dataset splits'):
        TemporalDiscDataset(temporal_manifest, 'train')
