import cv2
import numpy as np
import pytest

from frisbee_in_motion.homography import field_homography


def test_field_preview_maps_mixed_landmarks_to_field_coordinates():
    labels = {
        'end_a_side_a_corner': [70, 10],
        'end_a_side_b_corner': [130, 10],
        'end_b_side_a_goal_line': [20, 100],
        'end_b_side_b_goal_line': [180, 100],
    }
    transform = field_homography(labels, length=110, width=40, end_zone=20)
    pixels = np.array([list(labels.values())], dtype=np.float64)
    projected = cv2.perspectiveTransform(pixels, transform)
    np.testing.assert_allclose(projected[0], [[0, 0], [40, 0], [0, 90], [40, 90]], atol=1e-6)

    labels['end_b_side_a_goal_line'], labels['end_b_side_b_goal_line'] = (
        labels['end_b_side_b_goal_line'], labels['end_b_side_a_goal_line']
    )
    with pytest.raises(ValueError, match='A/B labels'):
        field_homography(labels, length=110, width=40, end_zone=20)
