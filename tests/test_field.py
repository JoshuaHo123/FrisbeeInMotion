import cv2
import numpy as np
import pytest

from frisbee_in_motion.field import corners_at, crop_bounds, mask_field, validate_config


def field_config():
    return {
        "source_size": [100, 80], "frame_count": 3,
        "keyframes": [
            {"frame": 0, "corners": [[20, 10], [60, 10], [80, 60], [10, 60]]},
            {"frame": 2, "corners": [[24, 14], [64, 14], [84, 64], [14, 64]]},
        ],
    }


def test_interpolation_tracks_camera_motion():
    keys = field_config()["keyframes"]
    np.testing.assert_allclose(corners_at(keys, 0), keys[0]["corners"])
    np.testing.assert_allclose(corners_at(keys, 1), np.asarray(keys[0]["corners"]) + 2)
    np.testing.assert_allclose(corners_at(keys, 2), keys[-1]["corners"])


def test_union_crop_contains_all_keyframes_and_has_even_dimensions():
    keys = field_config()["keyframes"]
    x0, y0, x1, y1 = crop_bounds(keys, 100, 80)
    assert (x1-x0) % 2 == (y1-y0) % 2 == 0
    for key in keys:
        for x, y in key["corners"]:
            assert x0 <= x < x1 and y0 <= y < y1


def test_mismatched_clip_rejected():
    with pytest.raises(ValueError, match="does not match"):
        validate_config(field_config(), 1920, 1080, 149)


def test_offscreen_field_corners_clamp_to_video_bounds():
    config = field_config()
    for key in config["keyframes"]:
        key["corners"] = [[20, 0], [60, 0], [120, 79], [-20, 79]]
    validate_config(config, 100, 80, 3)
    assert crop_bounds(config["keyframes"], 100, 80) == (0, 0, 100, 80)


def test_adjacent_keyframes_preserve_hard_cut():
    keys = field_config()["keyframes"]
    keys[1]["frame"] = 1
    np.testing.assert_allclose(corners_at(keys, 0), keys[0]["corners"])
    np.testing.assert_allclose(corners_at(keys, 1), keys[1]["corners"])


def test_mask_removes_sideline_preserves_field_and_frame_count(tmp_path):
    import json

    source, output = tmp_path/"source.mp4", tmp_path/"masked.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (100, 80))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.full((80, 100, 3), 220, dtype=np.uint8))
    writer.release()
    config = tmp_path/"field.json"
    config.write_text(json.dumps(field_config()))
    mask_field(source, config, output)
    metadata = json.loads(output.with_suffix(".json").read_text())
    x0, y0, _, _ = metadata["crop_xyxy"]
    cap = cv2.VideoCapture(str(output))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(10)
    ok, frame = cap.read()
    cap.release()
    assert ok
    assert frame[35-y0, 40-x0].mean() > 180
    assert frame[15-y0, 80-x0].max() < 20
    with pytest.raises(ValueError, match="already exists"):
        mask_field(source, config, output)
