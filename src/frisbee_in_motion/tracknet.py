"""Small TrackNet-style temporal heatmap model for disc localization."""

from collections import deque
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .annotation import source_metadata
from .disc_baseline import COORDINATE_SPACE, PREDICTION_VERSION, score_predictions, source_coordinates
from .temporal_dataset import TemporalDiscDataset


VALID_HEATMAP_SCALES = (1, 2, 4, 8)


def resolve_device(device='auto'):
    """Resolve 'auto', 'mps', 'cuda', or 'cpu' to a PyTorch device."""
    if device == 'auto':
        if torch.backends.mps.is_available():
            return torch.device('mps')
        if torch.cuda.is_available():
            return torch.device('cuda')
        return torch.device('cpu')
    resolved = torch.device(device)
    if resolved.type == 'mps' and not torch.backends.mps.is_available():
        raise ValueError('Requested device mps is not available')
    if resolved.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('Requested device cuda is not available')
    return resolved


class ConvBlock(nn.Module):
    """Two 3x3 Conv-BN-ReLU layers used in encoder and decoder stages."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class SmallTrackNet(nn.Module):
    """Lightweight U-Net-style TrackNet predicting center-frame disc heatmaps."""

    def __init__(self, sequence_length=3, base_channels=16, heatmap_scale=2, dropout=0.1):
        super().__init__()
        if type(sequence_length) is not int or sequence_length < 1 or sequence_length % 2 == 0:
            raise ValueError('sequence_length must be a positive odd integer')
        if type(base_channels) is not int or base_channels < 4:
            raise ValueError('base_channels must be an integer >= 4')
        if heatmap_scale not in VALID_HEATMAP_SCALES:
            raise ValueError(f'heatmap_scale must be one of {VALID_HEATMAP_SCALES}')
        if not 0.0 <= dropout < 1.0:
            raise ValueError('dropout must be in [0.0, 1.0)')

        self.sequence_length = sequence_length
        self.base_channels = base_channels
        self.heatmap_scale = heatmap_scale
        self.dropout = float(dropout)

        in_channels = sequence_length * 3
        c = base_channels
        self.enc1 = ConvBlock(in_channels, c)
        self.enc2 = ConvBlock(c, c * 2)
        self.enc3 = ConvBlock(c * 2, c * 4)
        self.enc4 = ConvBlock(c * 4, c * 8)
        self.bottleneck = ConvBlock(c * 8, c * 8)
        self.bottleneck_dropout = nn.Dropout2d(self.dropout) if self.dropout > 0 else nn.Identity()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.dec4 = ConvBlock(c * 16, c * 4)
        out_channels = c * 4
        if heatmap_scale <= 4:
            self.dec3 = ConvBlock(c * 8, c * 2)
            out_channels = c * 2
        if heatmap_scale <= 2:
            self.dec2 = ConvBlock(c * 4, c)
            out_channels = c
        if heatmap_scale == 1:
            self.dec1 = ConvBlock(c * 2, c)
            out_channels = c

        self.head = nn.Conv2d(out_channels, 1, kernel_size=1)
        nn.init.constant_(self.head.bias, -4.0)

    def forward(self, frames):
        """Predict raw heatmap logits of shape (B, 1, ceil(H/scale), ceil(W/scale))."""
        if frames.ndim == 5:
            batch, seq, channels, height, width = frames.shape
            if seq != self.sequence_length or channels != 3:
                raise ValueError(
                    f'Expected (B, {self.sequence_length}, 3, H, W), got {tuple(frames.shape)}'
                )
            x = frames.reshape(batch, seq * channels, height, width)
        elif frames.ndim == 4:
            height, width = frames.shape[2], frames.shape[3]
            if frames.shape[1] != self.sequence_length * 3:
                raise ValueError(
                    f'Expected {self.sequence_length * 3} channels, got {frames.shape[1]}'
                )
            x = frames
        else:
            raise ValueError(f'Expected 4D or 5D input tensor, got shape {tuple(frames.shape)}')

        pad_h = (16 - height % 16) % 16
        pad_w = (16 - width % 16) % 16
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate')

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck_dropout(self.bottleneck(self.pool(e4)))

        d = self._upsample_concat(b, e4, self.dec4)
        if self.heatmap_scale <= 4:
            d = self._upsample_concat(d, e3, self.dec3)
        if self.heatmap_scale <= 2:
            d = self._upsample_concat(d, e2, self.dec2)
        if self.heatmap_scale == 1:
            d = self._upsample_concat(d, e1, self.dec1)

        logits = self.head(d)
        target_h = math.ceil(height / self.heatmap_scale)
        target_w = math.ceil(width / self.heatmap_scale)
        return logits[:, :, :target_h, :target_w]

    @staticmethod
    def _upsample_concat(x, skip, block):
        upsampled = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        return block(torch.cat([upsampled, skip], dim=1))


def heatmap_focal_loss(logits, target, alpha=2.0, beta=4.0):
    """Penalty-reduced focal loss over continuous [0, 1] Gaussian heatmaps."""
    probs = torch.sigmoid(logits)
    peak_threshold = 0.9 * target.amax(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    pos_mask = (target >= peak_threshold).float()
    neg_weight = (1.0 - target).clamp(min=0.0) ** beta

    pos_loss = -((1.0 - probs) ** alpha) * F.logsigmoid(logits) * pos_mask
    neg_loss = -(probs ** alpha) * F.logsigmoid(-logits) * neg_weight * (1.0 - pos_mask)
    denom = pos_mask.sum().clamp(min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / denom


def decode_heatmap(
    heatmap,
    input_size,
    clip_size,
    heatmap_scale,
    crop_offset=(0, 0),
    conf_threshold=0.25,
    nms_radius=2,
    max_detections=5,
):
    """Decode local maxima in a [0, 1] heatmap into original-frame detections."""
    if isinstance(heatmap, np.ndarray):
        tensor = torch.from_numpy(heatmap).float()
    else:
        tensor = heatmap.detach().float().cpu()
    if tensor.ndim == 3 and tensor.shape[0] == 1:
        tensor = tensor.squeeze(0)
    if tensor.ndim != 2:
        raise ValueError(f'Expected 2D heatmap, got shape {tuple(tensor.shape)}')

    height, width = tensor.shape
    kernel = 2 * nms_radius + 1
    pooled = F.max_pool2d(
        tensor[None, None, ...], kernel_size=kernel, stride=1, padding=nms_radius
    )[0, 0]
    peaks = torch.nonzero((tensor == pooled) & (tensor >= conf_threshold), as_tuple=False)
    if peaks.numel() == 0:
        return []

    scores = tensor[peaks[:, 0], peaks[:, 1]]
    order = torch.argsort(scores, descending=True)
    hm_np = tensor.numpy()

    input_w, input_h = input_size
    clip_w, clip_h = clip_size
    x0, y0 = crop_offset
    scale_x = heatmap_scale * (clip_w / input_w)
    scale_y = heatmap_scale * (clip_h / input_h)

    accepted = []
    detections = []
    for idx in order.tolist():
        py = int(peaks[idx, 0].item())
        px = int(peaks[idx, 1].item())
        if any(abs(py - ay) <= nms_radius and abs(px - ax) <= nms_radius for ay, ax in accepted):
            continue
        accepted.append((py, px))
        confidence = float(scores[idx].item())

        y_start, y_end = max(0, py - 1), min(height, py + 2)
        x_start, x_end = max(0, px - 1), min(width, px + 2)
        patch = hm_np[y_start:y_end, x_start:x_end]
        weights = patch - float(patch.min())
        total_weight = float(weights.sum())
        if total_weight > 0:
            ys, xs = np.mgrid[y_start:y_end, x_start:x_end]
            refined_x = float((xs * weights).sum() / total_weight)
            refined_y = float((ys * weights).sum() / total_weight)
        else:
            refined_x, refined_y = float(px), float(py)

        center_x = min(max(refined_x * scale_x + x0, float(x0)), float(x0 + clip_w - 1e-3))
        center_y = min(max(refined_y * scale_y + y0, float(y0)), float(y0 + clip_h - 1e-3))
        detections.append({
            'xyxy': None,
            'center': [center_x, center_y],
            'confidence': confidence,
            'source': 'tracknet',
        })
        if len(detections) >= max_detections:
            break
    return detections


def _evaluate_validation_loader(model, dataset, device, conf_threshold=0.25, batch_size=8):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    total_loss = 0.0
    total_batches = 0
    records = []

    sample_idx = 0
    with torch.no_grad():
        for batch in loader:
            frames = batch['frames'].to(device)
            targets = batch['heatmap'].to(device)
            logits = model(frames)
            loss = heatmap_focal_loss(logits, targets)
            total_loss += float(loss.item())
            total_batches += 1

            probs = torch.sigmoid(logits).cpu()
            for item_idx in range(probs.shape[0]):
                segment, _frame_index, raw_label = dataset._samples[sample_idx]
                sample_idx += 1
                detections = decode_heatmap(
                    probs[item_idx, 0],
                    input_size=(dataset.input_width, dataset.input_height),
                    clip_size=(segment['width'], segment['height']),
                    heatmap_scale=dataset.heatmap_scale,
                    conf_threshold=conf_threshold,
                )
                records.append({
                    'label': {
                        'visible': raw_label['state'] == 'visible',
                        'center': raw_label['center'],
                    },
                    'detections': detections,
                })

    mean_loss = total_loss / max(total_batches, 1)
    if not records or not any(r['label']['visible'] for r in records):
        return mean_loss, None

    first_segment = dataset._segments[0]
    diagonal = math.hypot(first_segment['width'], first_segment['height'])
    metrics = score_predictions(records, diagonal)
    return mean_loss, metrics


def train_tracknet(
    manifest,
    output,
    epochs=25,
    batch_size=8,
    lr=1e-3,
    sequence_length=3,
    input_size=None,
    crop_size=(512, 512),
    heatmap_scale=2,
    sigma=2.0,
    base_channels=16,
    dropout=0.1,
    conf_threshold=0.25,
    device='auto',
    cache_frames=True,
    seed=42,
):
    """Train SmallTrackNet on the 'train' split and checkpoint best 'validation' epoch."""
    output = Path(output)
    if output.suffix != '.pt':
        raise ValueError('Checkpoint output must end with .pt')
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    if type(epochs) is not int or epochs < 1:
        raise ValueError('epochs must be a positive integer')
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    if lr <= 0:
        raise ValueError('lr must be positive')
    if not 0 < conf_threshold <= 1:
        raise ValueError('conf_threshold must be in (0, 1]')

    torch.manual_seed(seed)
    np.random.seed(seed)
    resolved_device = resolve_device(device)

    train_dataset = TemporalDiscDataset(
        manifest,
        'train',
        sequence_length=sequence_length,
        input_size=input_size,
        crop_size=crop_size,
        heatmap_scale=heatmap_scale,
        sigma=sigma,
        augment=True,
        cache_frames=cache_frames,
    )
    val_dataset = TemporalDiscDataset(
        manifest,
        'validation',
        sequence_length=sequence_length,
        input_size=input_size,
        crop_size=None,
        heatmap_scale=heatmap_scale,
        sigma=sigma,
        augment=False,
        cache_frames=cache_frames,
    )
    try:
        model = SmallTrackNet(
            sequence_length=sequence_length,
            base_channels=base_channels,
            heatmap_scale=heatmap_scale,
            dropout=dropout,
        ).to(resolved_device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_batch_size = min(batch_size, 2) if crop_size is None or input_size is None else batch_size

        best_score = (-1.0, float('-inf'))
        best_state = None
        best_epoch = 0
        best_val_metrics = None
        history = []

        for epoch in range(1, epochs + 1):
            model.train()
            epoch_loss = 0.0
            batches = 0
            for batch in train_loader:
                frames = batch['frames'].to(resolved_device)
                targets = batch['heatmap'].to(resolved_device)
                optimizer.zero_grad()
                logits = model(frames)
                loss = heatmap_focal_loss(logits, targets)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item())
                batches += 1
            scheduler.step()

            train_loss = epoch_loss / max(batches, 1)
            val_loss, val_metrics = _evaluate_validation_loader(
                model, val_dataset, resolved_device, conf_threshold=conf_threshold, batch_size=val_batch_size
            )
            loc_success = val_metrics['localization_success'] if val_metrics else 0.0
            score = (loc_success, -val_loss)
            history.append({
                'epoch': epoch,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'val_metrics': val_metrics,
            })
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_val_metrics = val_metrics
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            cov = val_metrics['coverage'] if val_metrics else 0.0
            print(
                f'Epoch {epoch}/{epochs}  train_loss={train_loss:.4f}  '
                f'val_loss={val_loss:.4f}  val_loc={loc_success:.3f}  val_cov={cov:.3f}',
                flush=True,
            )

        model_config = {
            'sequence_length': sequence_length,
            'base_channels': base_channels,
            'heatmap_scale': heatmap_scale,
            'dropout': dropout,
            'input_size': [train_dataset.input_width, train_dataset.input_height],
            'crop_size': list(crop_size) if crop_size is not None else None,
            'sigma': sigma,
        }
        checkpoint = {
            'model_type': 'SmallTrackNet',
            'model_config': model_config,
            'state_dict': best_state,
            'best_epoch': best_epoch,
            'best_val_metrics': best_val_metrics,
            'training_args': {
                'manifest': str(Path(manifest)),
                'epochs': epochs,
                'batch_size': batch_size,
                'lr': lr,
                'conf_threshold': conf_threshold,
                'device': str(resolved_device),
                'train_samples': len(train_dataset),
                'validation_samples': len(val_dataset),
            },
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, output)

        summary_path = output.with_suffix('.json')
        with summary_path.open('w') as file:
            json.dump({
                'checkpoint': str(output),
                'model_type': 'SmallTrackNet',
                'model_config': model_config,
                'best_epoch': best_epoch,
                'best_val_metrics': best_val_metrics,
                'training_args': checkpoint['training_args'],
                'history': history,
            }, file, indent=2, allow_nan=False)
            file.write('\n')
        print(f'Saved best checkpoint (epoch {best_epoch}) to {output}')
        return checkpoint
    finally:
        train_dataset.close()
        val_dataset.close()


def load_tracknet_checkpoint(checkpoint_path, device='auto'):
    """Load a saved SmallTrackNet checkpoint and return (model, config, resolved_device)."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')
    resolved_device = resolve_device(device)
    payload = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if not isinstance(payload, dict) or 'model_config' not in payload or 'state_dict' not in payload:
        raise ValueError(f'Invalid TrackNet checkpoint: {checkpoint_path}')
    config = payload['model_config']
    model = SmallTrackNet(
        sequence_length=config['sequence_length'],
        base_channels=config['base_channels'],
        heatmap_scale=config['heatmap_scale'],
        dropout=config.get('dropout', 0.0),
    )
    model.load_state_dict(payload['state_dict'])
    model.to(resolved_device)
    model.eval()
    return model, config, resolved_device


def _preprocess_bgr_frame(image, input_width, input_height):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if (rgb.shape[1], rgb.shape[0]) != (input_width, input_height):
        rgb = cv2.resize(rgb, (input_width, input_height), interpolation=cv2.INTER_AREA)
    chw = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    return chw


def infer_tracknet_frames(
    capture,
    source,
    metadata,
    checkpoint_path,
    scene_cuts=(),
    conf_threshold=0.25,
    max_detections=5,
    device='auto',
):
    """Run cut-aware sliding-window TrackNet inference on every frame of a clip."""
    frame_count = metadata['frame_count']
    cut_set = sorted(set(scene_cuts))
    if any(type(cut) is not int or not 0 <= cut < frame_count for cut in cut_set):
        raise ValueError('Scene cuts must be valid zero-based frame indices within the clip')

    model, config, resolved_device = load_tracknet_checkpoint(checkpoint_path, device=device)
    sequence_length = config['sequence_length']
    radius = sequence_length // 2
    input_w, input_h = config['input_size']
    heatmap_scale = config['heatmap_scale']
    original_size, crop_offset = source_coordinates(source, metadata)
    clip_size = (metadata['width'], metadata['height'])

    frames = []
    if frame_count < sequence_length:
        for frame_index in range(frame_count):
            ok, _ = capture.read()
            if not ok:
                raise RuntimeError(f'Cannot read source frame {frame_index}')
            frames.append({'frame': frame_index, 'status': 'unavailable', 'detections': []})
    else:
        for frame_index in range(radius):
            frames.append({'frame': frame_index, 'status': 'unavailable', 'detections': []})

        buffer = deque(maxlen=sequence_length)
        with torch.no_grad():
            for read_index in range(frame_count):
                ok, image = capture.read()
                if not ok or image is None:
                    raise RuntimeError(f'Cannot read source frame {read_index}')
                buffer.append(_preprocess_bgr_frame(image, input_w, input_h))
                if len(buffer) < sequence_length:
                    continue

                target_frame = read_index - radius
                window_start = target_frame - radius
                window_end = target_frame + radius
                if any(window_start < cut <= window_end for cut in cut_set):
                    frames.append({'frame': target_frame, 'status': 'unavailable', 'detections': []})
                else:
                    stacked = np.stack(list(buffer), axis=0)
                    batch = torch.from_numpy(np.ascontiguousarray(stacked))[None, ...].to(resolved_device)
                    probs = torch.sigmoid(model(batch))[0, 0].cpu()
                    detections = decode_heatmap(
                        probs,
                        input_size=(input_w, input_h),
                        clip_size=clip_size,
                        heatmap_scale=heatmap_scale,
                        crop_offset=crop_offset,
                        conf_threshold=conf_threshold,
                        max_detections=max_detections,
                    )
                    frames.append({
                        'frame': target_frame,
                        'status': 'observed',
                        'detections': detections,
                    })
                if len(frames) % 50 == 0:
                    print(f'Processed {len(frames)} frames', flush=True)

        for frame_index in range(frame_count - radius, frame_count):
            frames.append({'frame': frame_index, 'status': 'unavailable', 'detections': []})

    return {
        'version': PREDICTION_VERSION,
        'model': 'tracknet',
        'source': str(source.resolve()),
        'source_metadata': metadata,
        'coordinate_space': COORDINATE_SPACE,
        'original_size': list(original_size),
        'crop_offset': list(crop_offset),
        'checkpoint': str(checkpoint_path),
        'device': str(resolved_device),
        'scene_cuts': cut_set,
        'settings': {
            **config,
            'conf_threshold': conf_threshold,
            'max_detections': max_detections,
        },
        'frames': frames,
    }


def save_tracknet_predictions(
    source,
    checkpoint,
    output,
    scene_cuts=(),
    conf_threshold=0.25,
    max_detections=5,
    device='auto',
):
    """Run TrackNet on a video clip and export per-frame JSON predictions."""
    source, output = Path(source), Path(output)
    if output.suffix.lower() != '.json':
        raise ValueError('TrackNet predictions output must be a JSON file')
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')

    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f'Cannot open video: {source}')
        metadata = source_metadata(source, capture)
        report = infer_tracknet_frames(
            capture,
            source,
            metadata,
            checkpoint,
            scene_cuts=scene_cuts,
            conf_threshold=conf_threshold,
            max_detections=max_detections,
            device=device,
        )
    finally:
        capture.release()

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write('\n')
    print(f'Saved predictions for {len(report["frames"])} frames to {output}')
