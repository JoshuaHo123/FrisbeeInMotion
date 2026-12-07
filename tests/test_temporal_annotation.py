import json

import cv2
import pytest

from frisbee_in_motion.temporal_annotation import (
    TemporalAnnotator,
    load_temporal_annotations,
)


@pytest.fixture
def temporal_source(tmp_path):
    source_path = tmp_path / 'Game to 3_P1.mp4'
    source = {
        'file': source_path.name,
        'width': 1920,
        'height': 1080,
        'frame_count': 1145,
        'fps': 29.0,
    }
    return source_path, source


def test_temporal_labels_save_states_and_scene_cuts(tmp_path, temporal_source):
    source_path, source = temporal_source
    output = tmp_path / 'temporal.json'
    labels = load_temporal_annotations(output, source_path, source, 10, 12)
    session = TemporalAnnotator(None, output, labels, [10, 11, 12])

    session.handle_key('n')
    session.handle_key('d')
    session.handle_key('u')
    session.handle_key('d')
    session.handle_key('c')
    session.click(cv2.EVENT_LBUTTONDOWN, session.display_width // 2, session.display_height // 2)

    restored = load_temporal_annotations(output, source_path, source, 10, 12)
    assert restored['disc']['10'] == {'state': 'absent', 'center': None}
    assert restored['disc']['11'] == {'state': 'uncertain', 'center': None}
    assert restored['disc']['12']['state'] == 'visible'
    assert restored['disc']['12']['center'] == [960, 540]
    assert restored['scene_cuts'] == [12]
    assert restored['cursor']['frame'] == 12


def test_temporal_labels_reject_uncertain_centers(tmp_path, temporal_source):
    source_path, source = temporal_source
    output = tmp_path / 'temporal.json'
    labels = load_temporal_annotations(output, source_path, source, 0, 2)
    labels['disc']['1'] = {'state': 'uncertain', 'center': [10, 10]}
    output.write_text(json.dumps(labels))

    with pytest.raises(ValueError, match='must have a null center'):
        load_temporal_annotations(output, source_path, source, 0, 2)


def test_temporal_labels_are_bound_to_source_and_inclusive_range(tmp_path, temporal_source):
    source_path, source = temporal_source
    output = tmp_path / 'temporal.json'
    labels = load_temporal_annotations(output, source_path, source, 10, 12)
    output.write_text(json.dumps(labels))

    with pytest.raises(ValueError, match='different clip, frame range'):
        load_temporal_annotations(output, source_path, source, 10, 13)
