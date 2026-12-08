import json

import pytest
import torch
from ultralytics.engine.results import Boxes

from frisbee_in_motion.player_tracking import tracked_players, tracking_geometry


def test_track_boxes_use_original_clip_pixels_and_ignore_unassigned_detections():
    tracked = Boxes(torch.tensor([[12, 18, 25, 41, 7, 0.5, 0]]), (200, 300))
    unassigned = Boxes(torch.tensor([[12, 18, 25, 41, 0.5, 0]]), (200, 300))

    assert tracked_players(tracked, (80, 60)) == [
        {'track_id': 7, 'bbox_xyxy': [92, 78, 105, 101], 'confidence': 0.5}
    ]
    assert tracked_players(unassigned, (80, 60)) == []
    assert tracked_players(None, (80, 60)) == []


def test_mask_geometry_rejects_crop_sidecar_from_different_clip(tmp_path):
    source = tmp_path / 'masked.mp4'
    sidecar = {
        'source': 'original.mp4',
        'field_config': {'source_size': [1920, 1080], 'scene_cuts': [118]},
        'crop_xyxy': [80, 60, 1680, 960],
        'frames': 749,
        'fps': 29.97,
    }
    source.with_suffix('.json').write_text(json.dumps(sidecar))
    metadata = {'width': 1600, 'height': 900, 'frame_count': 749, 'fps': 29.97}

    assert tracking_geometry(source, metadata) == ('original.mp4', [1920, 1080], (80, 60), [118])
    with pytest.raises(ValueError, match='Crop sidecar does not match'):
        tracking_geometry(source, {**metadata, 'frame_count': 750})
