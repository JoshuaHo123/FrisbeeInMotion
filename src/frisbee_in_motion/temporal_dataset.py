"""PyTorch dataset for consecutive-frame disc localization."""

import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .temporal_annotation import load_temporal_annotations


VALID_SPLITS = {'train', 'validation', 'held_out'}


class TemporalDiscDataset(Dataset):
    """Load frame windows and center-frame heatmaps from a temporal pilot manifest."""

    def __init__(
        self,
        manifest_path,
        split,
        sequence_length=3,
        input_size=None,
        crop_size=None,
        heatmap_scale=4,
        sigma=2.0,
        augment=False,
        cache_frames=False,
        positive_crop_prob=0.8,
    ):
        self.manifest_path = Path(manifest_path).resolve()
        if split not in VALID_SPLITS:
            raise ValueError(f'Split must be one of {sorted(VALID_SPLITS)}')
        if type(sequence_length) is not int or sequence_length < 1 or sequence_length % 2 == 0:
            raise ValueError('sequence_length must be a positive odd integer')
        if type(heatmap_scale) is not int or heatmap_scale < 1:
            raise ValueError('heatmap_scale must be a positive integer')
        if (
            not isinstance(sigma, (int, float))
            or isinstance(sigma, bool)
            or not math.isfinite(sigma)
            or sigma <= 0
        ):
            raise ValueError('sigma must be a finite positive number')
        if input_size is not None and (
            not isinstance(input_size, (tuple, list))
            or len(input_size) != 2
            or any(type(value) is not int or value < 1 for value in input_size)
        ):
            raise ValueError('input_size must be None or a positive (width, height) pair')
        if crop_size is not None and (
            not isinstance(crop_size, (tuple, list))
            or len(crop_size) != 2
            or any(type(value) is not int or value < 1 for value in crop_size)
        ):
            raise ValueError('crop_size must be None or a positive (width, height) pair')
        if not 0.0 <= positive_crop_prob <= 1.0:
            raise ValueError('positive_crop_prob must be in [0.0, 1.0]')

        self.split = split
        self.sequence_length = sequence_length
        self.radius = sequence_length // 2
        self.heatmap_scale = heatmap_scale
        self.sigma = float(sigma)
        self.augment = bool(augment)
        self.cache_frames = bool(cache_frames)
        self.positive_crop_prob = float(positive_crop_prob)
        self._captures = {}
        self._frame_cache = {}
        self._segments = []
        self._samples = []

        manifest = self._read_manifest()
        project_root = self._project_root()
        segment_ids = set()
        source_splits = {}
        source_ranges = {}
        for item in manifest['segments']:
            segment = self._load_segment(item, project_root, segment_ids)
            source_path = segment['source_path']
            previous_split = source_splits.setdefault(source_path, segment['split'])
            if previous_split != segment['split']:
                raise ValueError(f'Source video {source_path} appears in multiple dataset splits')
            ranges = source_ranges.setdefault(source_path, [])
            if any(
                segment['start'] <= previous_end and previous_start <= segment['end']
                for previous_start, previous_end in ranges
            ):
                raise ValueError(f'Overlapping annotation ranges for source video {source_path}')
            ranges.append((segment['start'], segment['end']))
            if segment['split'] == split:
                self._segments.append(segment)
        if not self._segments:
            raise ValueError(f'Manifest contains no segments for split {split!r}')

        source_sizes = {(segment['width'], segment['height']) for segment in self._segments}
        if input_size is None and len(source_sizes) != 1:
            raise ValueError('Segments have different source sizes; set input_size to a common (width, height)')
        self.input_width, self.input_height = (
            tuple(input_size) if input_size is not None else next(iter(source_sizes))
        )
        if crop_size is not None:
            crop_w, crop_h = tuple(crop_size)
            if crop_w > self.input_width or crop_h > self.input_height:
                raise ValueError('crop_size cannot exceed input_size')
            self.crop_size = (crop_w, crop_h)
            target_w, target_h = crop_w, crop_h
        else:
            self.crop_size = None
            target_w, target_h = self.input_width, self.input_height
        self.heatmap_width = math.ceil(target_w / heatmap_scale)
        self.heatmap_height = math.ceil(target_h / heatmap_scale)

        for segment in self._segments:
            self._add_segment_samples(segment)
        if not self._samples:
            raise ValueError(f'No eligible {split!r} samples fit sequence_length={sequence_length}')

    def _project_root(self):
        for parent in self.manifest_path.parents:
            if (parent / 'pyproject.toml').is_file():
                return parent
        return Path.cwd()

    def _read_manifest(self):
        try:
            manifest = json.loads(self.manifest_path.read_text())
        except OSError as exc:
            raise OSError(f'Cannot read temporal manifest: {self.manifest_path}') from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f'Invalid temporal manifest JSON: {self.manifest_path}') from exc
        if (
            not isinstance(manifest, dict)
            or manifest.get('schema') != 'frisbee-temporal-pilot'
            or manifest.get('version') != 1
            or not isinstance(manifest.get('segments'), list)
        ):
            raise ValueError('Unsupported or invalid temporal pilot manifest')
        return manifest

    def _load_segment(self, item, project_root, segment_ids):
        if not isinstance(item, dict):
            raise ValueError('Manifest segments must be objects')
        segment_id = item.get('id')
        split = item.get('split')
        start = item.get('start_frame')
        end = item.get('end_frame')
        if (
            not isinstance(segment_id, str)
            or not segment_id
            or segment_id in segment_ids
            or not isinstance(split, str)
            or split not in VALID_SPLITS
            or type(start) is not int
            or type(end) is not int
            or start < 0
            or end < start
        ):
            raise ValueError(f'Invalid or duplicate manifest segment: {item!r}')
        segment_ids.add(segment_id)

        source_value = item.get('source')
        labels_value = item.get('labels')
        if not isinstance(source_value, str) or not isinstance(labels_value, str):
            raise ValueError(f'Segment {segment_id!r} needs source and labels paths')
        source_path = self._resolve_path(source_value, project_root)
        labels_path = self._resolve_path(labels_value, project_root)
        if not source_path.is_file():
            raise FileNotFoundError(f'Source video for segment {segment_id!r} does not exist: {source_path}')
        if not labels_path.is_file():
            raise FileNotFoundError(f'Labels for segment {segment_id!r} do not exist: {labels_path}')

        try:
            raw_labels = json.loads(labels_path.read_text())
        except json.JSONDecodeError as exc:
            raise ValueError(f'Invalid annotation JSON for segment {segment_id!r}') from exc
        if not isinstance(raw_labels, dict) or not isinstance(raw_labels.get('source'), dict):
            raise ValueError(f'Invalid annotation header for segment {segment_id!r}')
        original_source_path = raw_labels.get('source_path')
        if (
            not isinstance(original_source_path, str)
            or Path(original_source_path).name != source_path.name
            or raw_labels['source'].get('file') != source_path.name
        ):
            raise ValueError(f'Annotation source does not match manifest source for segment {segment_id!r}')
        labels = load_temporal_annotations(
            labels_path,
            Path(original_source_path),
            raw_labels['source'],
            start,
            end,
        )
        width = labels['source'].get('width')
        height = labels['source'].get('height')
        frame_count = labels['source'].get('frame_count')
        if (
            type(width) is not int
            or type(height) is not int
            or width < 1
            or height < 1
            or type(frame_count) is not int
            or end >= frame_count
        ):
            raise ValueError(f'Invalid source dimensions or frame range for segment {segment_id!r}')
        expected_frames = {str(frame) for frame in range(start, end + 1)}
        if set(labels['disc']) != expected_frames:
            raise ValueError(f'Annotations for segment {segment_id!r} must label every frame in its range')
        return {
            'id': segment_id,
            'split': split,
            'source_path': source_path,
            'start': start,
            'end': end,
            'width': width,
            'height': height,
            'labels': labels,
            'scene_cuts': set(labels['scene_cuts']),
        }

    @staticmethod
    def _resolve_path(path_value, project_root):
        path = Path(path_value)
        return path.resolve() if path.is_absolute() else (project_root / path).resolve()

    def _add_segment_samples(self, segment):
        for target_frame in range(segment['start'], segment['end'] + 1):
            label = segment['labels']['disc'][str(target_frame)]
            if label['state'] == 'uncertain':
                continue
            window_start = target_frame - self.radius
            window_end = target_frame + self.radius
            if window_start < segment['start'] or window_end > segment['end']:
                continue
            if any(window_start < cut <= window_end for cut in segment['scene_cuts']):
                continue
            self._samples.append((segment, target_frame, label))

    def __len__(self):
        return len(self._samples)

    def __getitem__(self, index):
        segment, target_frame, label = self._samples[index]
        frame_indices = list(range(target_frame - self.radius, target_frame + self.radius + 1))
        flip_horizontal = self.augment and bool(np.random.randint(0, 2))
        reverse_temporal = self.augment and self.sequence_length > 1 and bool(np.random.randint(0, 2))
        if reverse_temporal:
            frame_indices.reverse()

        frames = np.stack([self._read_frame(segment, frame) for frame in frame_indices])
        if self.crop_size is not None:
            frames, effective_label = self._crop_sample(frames, segment, label)
            effective_width, effective_height = self.crop_size
        else:
            effective_label = label
            effective_width, effective_height = segment['width'], segment['height']

        if flip_horizontal:
            frames = frames[:, :, ::-1, :]
            if effective_label['state'] == 'visible':
                cx, cy = effective_label['center']
                effective_label = {
                    'state': 'visible',
                    'center': [effective_width - 1 - cx, cy],
                }
        frames = frames.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        if self.augment:
            alpha = float(np.random.uniform(0.85, 1.15))
            beta = float(np.random.uniform(-0.06, 0.06))
            frames = np.clip(frames * alpha + beta, 0.0, 1.0)

        heatmap = self._make_heatmap(effective_width, effective_height, effective_label)
        return {
            'frames': torch.from_numpy(np.ascontiguousarray(frames)),
            'heatmap': torch.from_numpy(heatmap[None, ...]),
            'state': effective_label['state'],
            'source': segment['source_path'].name,
            'segment_id': segment['id'],
            'frame_index': target_frame,
        }

    def _crop_sample(self, frames, segment, label):
        crop_w, crop_h = self.crop_size
        max_x0 = self.input_width - crop_w
        max_y0 = self.input_height - crop_h

        if label['state'] == 'visible':
            cx_in = label['center'][0] * (self.input_width / segment['width'])
            cy_in = label['center'][1] * (self.input_height / segment['height'])
            use_positive = (not self.augment) or (np.random.random() < self.positive_crop_prob)
        else:
            cx_in, cy_in = None, None
            use_positive = False

        if use_positive:
            margin_x = min(16, max(0, crop_w // 4))
            margin_y = min(16, max(0, crop_h // 4))
            low_x = max(0, min(max_x0, int(math.floor(cx_in)) + margin_x - crop_w + 1))
            high_x = min(max_x0, max(0, int(math.floor(cx_in)) - margin_x))
            low_y = max(0, min(max_y0, int(math.floor(cy_in)) + margin_y - crop_h + 1))
            high_y = min(max_y0, max(0, int(math.floor(cy_in)) - margin_y))
            if low_x > high_x:
                low_x, high_x = max(0, min(max_x0, int(cx_in) - crop_w // 2)), max(0, min(max_x0, int(cx_in) - crop_w // 2))
            if low_y > high_y:
                low_y, high_y = max(0, min(max_y0, int(cy_in) - crop_h // 2)), max(0, min(max_y0, int(cy_in) - crop_h // 2))
            x0 = int(np.random.randint(low_x, high_x + 1))
            y0 = int(np.random.randint(low_y, high_y + 1))
        else:
            x0 = int(np.random.randint(0, max_x0 + 1))
            y0 = int(np.random.randint(0, max_y0 + 1))

        cropped = frames[:, y0:y0 + crop_h, x0:x0 + crop_w, :]
        if cx_in is not None and 0 <= cx_in - x0 < crop_w and 0 <= cy_in - y0 < crop_h:
            return cropped, {'state': 'visible', 'center': [cx_in - x0, cy_in - y0]}
        return cropped, {'state': 'absent', 'center': None}

    def _read_frame(self, segment, frame_index):
        source_path = segment['source_path']
        cache_key = (source_path, frame_index)
        if self.cache_frames and cache_key in self._frame_cache:
            return self._frame_cache[cache_key]
        capture = self._captures.get(source_path)
        if capture is None:
            capture = cv2.VideoCapture(str(source_path))
            if not capture.isOpened():
                capture.release()
                raise RuntimeError(f'Cannot open video: {source_path}')
            self._captures[source_path] = capture
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, image = capture.read()
        if not ok or image is None:
            raise RuntimeError(f'Cannot decode frame {frame_index} from {source_path}')
        if image.shape[1] != segment['width'] or image.shape[0] != segment['height']:
            raise RuntimeError(
                f'Frame dimensions changed in {source_path} at frame {frame_index}: '
                f'expected {segment["width"]}x{segment["height"]}, '
                f'got {image.shape[1]}x{image.shape[0]}'
            )
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if (image.shape[1], image.shape[0]) != (self.input_width, self.input_height):
            image = cv2.resize(image, (self.input_width, self.input_height), interpolation=cv2.INTER_AREA)
        if self.cache_frames:
            self._frame_cache[cache_key] = image
        return image

    def _make_heatmap(self, source_width, source_height, label):
        heatmap = np.zeros((self.heatmap_height, self.heatmap_width), dtype=np.float32)
        if label['state'] == 'absent':
            return heatmap
        center_x, center_y = label['center']
        if self.crop_size is None:
            center_x *= self.input_width / source_width / self.heatmap_scale
            center_y *= self.input_height / source_height / self.heatmap_scale
        else:
            center_x /= self.heatmap_scale
            center_y /= self.heatmap_scale
        x = np.arange(self.heatmap_width, dtype=np.float32)
        y = np.arange(self.heatmap_height, dtype=np.float32)
        distance_squared = (x[None, :] - center_x) ** 2 + (y[:, None] - center_y) ** 2
        return np.exp(-distance_squared / (2 * self.sigma**2)).astype(np.float32)

    def close(self):
        for capture in self._captures.values():
            capture.release()
        self._captures.clear()
        self._frame_cache.clear()

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_captures'] = {}
        state['_frame_cache'] = {}
        return state
