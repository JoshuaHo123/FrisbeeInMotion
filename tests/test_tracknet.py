import json

import cv2
import numpy as np
import pytest
import torch

from frisbee_in_motion.disc_baseline import evaluate_disc
from frisbee_in_motion.temporal_dataset import TemporalDiscDataset
from frisbee_in_motion.tracknet import (
    SmallTrackNet,
    decode_heatmap,
    heatmap_focal_loss,
    save_tracknet_predictions,
    train_tracknet,
)


class SequenceCapture:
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

    def set(self, property_id, value):
        assert property_id == cv2.CAP_PROP_POS_FRAMES
        self.position = int(value)
        return True

    def read(self):
        if not 0 <= self.position < len(self.frames):
            return False, None
        image = self.frames[self.position]
        self.position += 1
        return True, image

    def release(self):
        pass


@pytest.mark.parametrize('heatmap_scale', [1, 2, 4])
@pytest.mark.parametrize('height,width', [(3, 4), (19, 25), (32, 48)])
def test_small_tracknet_output_shapes_match_dataset_contract(heatmap_scale, height, width):
    model = SmallTrackNet(sequence_length=3, base_channels=8, heatmap_scale=heatmap_scale)
    x = torch.zeros((2, 3, 3, height, width), dtype=torch.float32)
    out = model(x)
    expected_h = (height + heatmap_scale - 1) // heatmap_scale
    expected_w = (width + heatmap_scale - 1) // heatmap_scale
    assert out.shape == (2, 1, expected_h, expected_w)


def test_heatmap_focal_loss_handles_visible_and_absent_targets():
    logits = torch.full((2, 1, 8, 8), -4.0, requires_grad=True)
    target = torch.zeros((2, 1, 8, 8), dtype=torch.float32)
    target[0, 0, 3, 5] = 1.0  # first sample visible, second sample absent

    loss = heatmap_focal_loss(logits, target)
    assert torch.isfinite(loss)
    assert loss.item() > 0
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_decode_heatmap_scales_coordinates_and_respects_threshold():
    heatmap = np.zeros((16, 20), dtype=np.float32)
    # Peak at heatmap (x=10, y=6) -> input (x=20, y=12) -> clip (x=40, y=24) -> +offset (5, 3)
    heatmap[6, 10] = 0.9
    heatmap[5, 10] = 0.4
    heatmap[7, 10] = 0.4
    heatmap[6, 9] = 0.4
    heatmap[6, 11] = 0.4
    # Secondary weaker peak
    heatmap[2, 3] = 0.35

    detections = decode_heatmap(
        heatmap,
        input_size=(40, 32),
        clip_size=(80, 64),
        heatmap_scale=2,
        crop_offset=(5, 3),
        conf_threshold=0.25,
    )
    assert len(detections) == 2
    assert detections[0]['xyxy'] is None
    assert detections[0]['source'] == 'tracknet'
    assert detections[0]['confidence'] == pytest.approx(0.9)
    assert detections[0]['center'] == pytest.approx([45.0, 27.0])
    assert detections[1]['confidence'] == pytest.approx(0.35)

    assert decode_heatmap(
        heatmap, input_size=(40, 32), clip_size=(80, 64), heatmap_scale=2, conf_threshold=0.95
    ) == []


def test_dataset_augmentation_flips_horizontal_center_and_caches_frames(tmp_path, monkeypatch):
    source = tmp_path / 'clip.mp4'
    source.touch()
    labels_path = tmp_path / 'labels.json'
    labels_path.write_text(json.dumps({
        'version': 1,
        'task': 'temporal_disc',
        'source_path': str(source.resolve()),
        'source': {'file': source.name, 'width': 8, 'height': 6, 'frame_count': 3, 'fps': 30.0},
        'frame_range': {'start': 0, 'end': 2},
        'disc': {
            '0': {'state': 'absent', 'center': None},
            '1': {'state': 'visible', 'center': [1, 2]},
            '2': {'state': 'absent', 'center': None},
        },
        'scene_cuts': [],
        'cursor': {'frame': 2, 'mode': 'disc'},
    }))
    manifest_path = tmp_path / 'manifest.json'
    manifest_path.write_text(json.dumps({
        'schema': 'frisbee-temporal-pilot',
        'version': 1,
        'segments': [{
            'id': 'seg',
            'source': str(source),
            'split': 'train',
            'start_frame': 0,
            'end_frame': 2,
            'labels': str(labels_path),
        }],
    }))

    frames = []
    for i in range(3):
        img = np.zeros((6, 8, 3), dtype=np.uint8)
        img[2, 1] = [10 * (i + 1), 20, 30]
        frames.append(img)
    monkeypatch.setattr(cv2, 'VideoCapture', lambda _src: SequenceCapture(frames))

    dataset = TemporalDiscDataset(
        manifest_path,
        'train',
        sequence_length=3,
        input_size=(8, 6),
        crop_size=(6, 4),
        heatmap_scale=1,
        sigma=0.5,
        augment=True,
        cache_frames=True,
        positive_crop_prob=1.0,
    )
    try:
        # Mock randint: flip=1, reverse=0, crop x0=0, crop y0=1 (so pixel (1,2) -> (6-1-1=4, 2-1=1))
        monkeypatch.setattr(np.random, 'randint', lambda _low, _high, _calls=iter([1, 0, 0, 1]): next(_calls))
        monkeypatch.setattr(np.random, 'uniform', lambda low, high: 1.0 if low > 0 else 0.0)
        sample = dataset[0]
        assert sample['frames'].shape == (3, 3, 4, 6)
        assert sample['heatmap'].shape == (1, 4, 6)
        assert sample['heatmap'][0, 1, 4].item() == pytest.approx(1.0)
        assert sample['frames'][1, 2, 1, 4].item() > 0
        assert len(dataset._frame_cache) == 3
    finally:
        dataset.close()


def test_train_predict_and_evaluate_tracknet_with_scene_cut_resets(tmp_path, monkeypatch):
    train_src = tmp_path / 'train.mp4'
    val_src = tmp_path / 'val.mp4'
    train_src.touch()
    val_src.touch()

    def make_labels(src, count, cut_frames):
        disc = {}
        for i in range(count):
            if i == 2:
                disc[str(i)] = {'state': 'absent', 'center': None}
            else:
                disc[str(i)] = {'state': 'visible', 'center': [8, 6]}
        path = tmp_path / f'{src.stem}.json'
        path.write_text(json.dumps({
            'version': 1,
            'task': 'temporal_disc',
            'source_path': str(src.resolve()),
            'source': {'file': src.name, 'width': 16, 'height': 12, 'frame_count': count, 'fps': 30.0},
            'frame_range': {'start': 0, 'end': count - 1},
            'disc': disc,
            'scene_cuts': cut_frames,
            'cursor': {'frame': count - 1, 'mode': 'disc'},
        }))
        return path

    train_labels = make_labels(train_src, 6, [])
    val_labels = make_labels(val_src, 7, [4])

    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({
        'schema': 'frisbee-temporal-pilot',
        'version': 1,
        'segments': [
            {
                'id': 'tr',
                'source': str(train_src),
                'split': 'train',
                'start_frame': 0,
                'end_frame': 5,
                'labels': str(train_labels),
            },
            {
                'id': 'va',
                'source': str(val_src),
                'split': 'validation',
                'start_frame': 0,
                'end_frame': 6,
                'labels': str(val_labels),
            },
        ],
    }))

    synthetic_frames = [np.full((12, 16, 3), 20, dtype=np.uint8) for _ in range(7)]
    for i, img in enumerate(synthetic_frames):
        if i != 2:
            img[5:8, 7:10] = 240

    monkeypatch.setattr(
        cv2,
        'VideoCapture',
        lambda src: SequenceCapture(
            synthetic_frames[:6] if str(src).endswith('train.mp4') else synthetic_frames
        ),
    )

    ckpt = tmp_path / 'tracknet.pt'
    train_tracknet(
        manifest,
        ckpt,
        epochs=2,
        batch_size=2,
        sequence_length=3,
        input_size=(16, 12),
        crop_size=(12, 8),
        heatmap_scale=2,
        base_channels=4,
        conf_threshold=0.05,
        device='cpu',
    )
    assert ckpt.is_file()
    assert ckpt.with_suffix('.json').is_file()

    preds_path = tmp_path / 'val_preds.json'
    save_tracknet_predictions(
        val_src,
        ckpt,
        preds_path,
        scene_cuts=[4],
        conf_threshold=0.05,
        device='cpu',
    )
    preds = json.loads(preds_path.read_text())
    assert preds['model'] == 'tracknet'
    assert [f['frame'] for f in preds['frames']] == list(range(7))
    # Boundary frames (0, 6) and cut-straddling windows around scene_cut=4 (frames 3 and 4) are unavailable.
    statuses = [f['status'] for f in preds['frames']]
    assert statuses == ['unavailable', 'observed', 'observed', 'unavailable', 'unavailable', 'observed', 'unavailable']
    assert preds['frames'][3]['detections'] == []
    assert preds['frames'][4]['detections'] == []

    eval_path = tmp_path / 'val_eval.json'
    evaluate_disc(val_src, val_labels, eval_path, ckpt, 'cpu', preds_path)
    report = json.loads(eval_path.read_text())
    assert report['model'] == 'tracknet'
    assert report['metrics']['labeled_frames'] == 7
