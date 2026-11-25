import cv2
import numpy as np
import pytest

from frisbee_in_motion.annotation import (
    Annotator,
    load_annotations,
    sampled_frames,
)


def test_sampling_uses_source_frame_numbers():
    assert sampled_frames(749, 30000 / 1001, 10)[-1] == 746
    assert len(sampled_frames(749, 30000 / 1001, 10)) == 250
    assert sampled_frames(6, 24, 10) == [0, 2, 5]
    assert sampled_frames(3, 24, 30) == [0, 1, 2]
    with pytest.raises(ValueError, match='finite positive'):
        sampled_frames(6, 24, float('nan'))


def test_zoomed_labels_save_in_source_coordinates_and_resume(tmp_path):
    source = {'file': 'clip.mp4', 'width': 1920, 'height': 1080, 'frame_count': 99, 'fps': 30}
    output = tmp_path / 'annotations' / 'clip.json'
    frames = sampled_frames(99, 30, 10)
    labels = load_annotations(output, source, 10)
    session = Annotator(None, output, labels, frames)
    session.image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    session.decoded = 0
    session.click(cv2.EVENT_RBUTTONDOWN, session.display_width // 2, session.display_height // 2)
    session.render()
    left, top, width, height = session.viewport
    session.click(cv2.EVENT_LBUTTONDOWN, 0, 0)
    assert labels['disc']['0'] == {'visible': True, 'center': [left, top]}
    assert [width, height] == [480, 270]

    session.handle_key('d')
    session.handle_key('n')
    session.handle_key('m')
    session.handle_key('d')
    session.handle_key('5')
    session.click(cv2.EVENT_LBUTTONDOWN, 0, 0)
    restored = load_annotations(output, source, 10)
    assert restored['cursor'] == {'frame': 4, 'mode': 'field'}
    assert restored['disc']['3'] == {'visible': False, 'center': None}
    assert restored['field'] == {'4': {'end_a_side_a_goal_line': [left, top]}}

    resumed = Annotator(None, output, restored, frames)
    resumed.handle_key('5')
    resumed.handle_key('x')
    resumed.handle_key('m')
    assert restored['field'] == {}
    assert restored['cursor'] == {'frame': 3, 'mode': 'disc'}
    with pytest.raises(ValueError, match='different source'):
        load_annotations(output, {**source, 'file': 'another.mp4'}, 10)
