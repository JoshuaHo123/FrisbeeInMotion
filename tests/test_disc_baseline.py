import pytest

from frisbee_in_motion.disc_baseline import score_predictions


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
