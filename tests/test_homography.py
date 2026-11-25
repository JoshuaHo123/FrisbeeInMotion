import cv2
import numpy as np
import pytest

from frisbee_in_motion.homography import field_homography, warp_field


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


def test_partial_field_anchor_can_render_when_far_side_crosses_horizon():
    field_to_image = np.array([[1, -2, 130], [0, -1, 65], [0, -0.02, 1]], dtype=np.float64)
    field_points = np.array([[[0, 0], [40, 0], [0, 20], [40, 20]]], dtype=np.float64)
    image_points = cv2.perspectiveTransform(field_points, field_to_image)[0]
    names = ('end_a_side_a_corner', 'end_a_side_b_corner', 'end_a_side_a_goal_line', 'end_a_side_b_goal_line')
    transform = field_homography(dict(zip(names, image_points)), length=110, width=40, end_zone=20)
    image = np.full((300, 300, 3), 255, dtype=np.uint8)
    preview = warp_field(image, transform, (41, 111), 1, field_points[0, 0])
    assert np.all(preview[20] == 255)
    assert np.any(cv2.warpPerspective(image, transform, (41, 111))[110])
    assert not np.any(preview[51:])
