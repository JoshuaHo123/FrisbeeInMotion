"""Associate raw tracker observations with a fixed roster for one continuous point."""

import json
import math
from collections import deque
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import cv2
import lap
import numpy as np

from .annotation import source_metadata
from .field_video import frame_projection, load_field_anchors
from .homography import box_feet, project_ground_points
from .player_tracking import draw_players, write_tracking_outputs


MAX_COST = 0.86
AMBIGUITY = 0.10
UNMATCHABLE = 10.0


@dataclass
class Observation:
    raw: dict
    box: np.ndarray
    center: np.ndarray
    height: float
    appearance: np.ndarray
    keys: tuple = ()
    jersey: np.ndarray | None = None
    field_xy: np.ndarray | None = None
    field_anchor: int | None = None

    @property
    def raw_id(self):
        return self.raw['track_id']

    @property
    def track_keys(self):
        return self.keys or (('primary', self.raw_id),)


def jersey_tone(torso):
    hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    hue, saturation, value = hsv.T
    grass = (hue > 27) & (hue < 96) & (saturation > 60)
    foreground = value[~grass]
    if len(foreground) < max(6, len(value) * 0.20):
        return None
    return np.array([np.mean(foreground < 100), np.mean(foreground > 190),
                     np.median(foreground) / 255])


def observe(image, players, origin='primary'):
    observations = []
    height, width = image.shape[:2]
    for player in players:
        box = np.asarray(player['bbox_xyxy'], dtype=np.float64)
        left, top, right, bottom = np.clip(box, 0, [width, height, width, height])
        w, h = right - left, bottom - top
        if w < 3 or h < 5:
            continue
        torso = image[int(top + 0.18 * h):math.ceil(top + 0.60 * h),
                      int(left + 0.20 * w):math.ceil(right - 0.20 * w)]
        lab = cv2.cvtColor(torso, cv2.COLOR_BGR2LAB)
        hist = np.concatenate([
            cv2.calcHist([lab], [channel], None, [16], [0, 256]).ravel()
            for channel in range(3)
        ])
        feature = np.sqrt(hist / hist.sum())
        jersey = image[int(top + 0.12 * h):math.ceil(top + 0.55 * h),
                       int(left + 0.22 * w):math.ceil(right - 0.22 * w)]
        observations.append(Observation(player, box, (box[:2] + box[2:]) / 2, h, feature,
                                        ((origin, player['track_id']),), jersey_tone(jersey)))
    return observations


def pairwise_overlap(observations):
    boxes = np.asarray([item.box for item in observations])
    extent = np.minimum(boxes[:, None, 2:], boxes[None, :, 2:]) - np.maximum(
        boxes[:, None, :2], boxes[None, :, :2]
    )
    intersection = np.maximum(extent, 0).prod(axis=2)
    area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
    overlap = intersection / (area[:, None] + area[None, :] - intersection)
    np.fill_diagonal(overlap, 0)
    return overlap


def merge_observations(primary, recovery):
    if not primary or not recovery:
        return primary + recovery
    overlap = pairwise_overlap(primary + recovery)[:len(primary), len(primary):]
    primary_boxes = np.array([item.box for item in primary])[:, None, :]
    recovery_boxes = np.array([item.box for item in recovery])[None, :, :]
    primary_size = primary_boxes[:, :, 2:] - primary_boxes[:, :, :2]
    recovery_size = recovery_boxes[:, :, 2:] - recovery_boxes[:, :, :2]
    primary_area, recovery_area = primary_size.prod(axis=2), recovery_size.prod(axis=2)
    intersection = overlap * (primary_area + recovery_area) / (1 + overlap)
    center_x = np.abs((primary_boxes[:, :, 0] + primary_boxes[:, :, 2]) -
                      (recovery_boxes[:, :, 0] + recovery_boxes[:, :, 2])) / 2
    endpoints = np.abs(primary_boxes[:, :, [1, 3]] - recovery_boxes[:, :, [1, 3]]).min(axis=2)
    # A mask can leave just the top or bottom of the same player inside the field polygon.
    clipped = (
        (intersection / primary_area >= 0.70)
        & (primary_size[:, :, 1] <= 0.75 * recovery_size[:, :, 1])
        & (center_x <= 0.32 * recovery_size[:, :, 0])
        & (endpoints <= 0.18 * recovery_size[:, :, 1])
    )
    similarity = np.where(clipped, np.maximum(overlap, 0.80 * intersection / primary_area), overlap)
    _, choices, _ = lap.lapjv(1 - similarity, extend_cost=True, cost_limit=0.50)
    matched = set()
    merged = []
    for row, (item, index) in enumerate(zip(primary, choices, strict=True)):
        if index >= 0:
            alternate = recovery[index]
            if clipped[row, index]:
                alternate.keys = alternate.track_keys + item.track_keys
                item = alternate
            else:
                item.keys = item.track_keys + alternate.track_keys
            matched.add(index)
        merged.append(item)
    return merged + [item for index, item in enumerate(recovery) if index not in matched]


@dataclass
class RosterSlot:
    last: Observation
    frame: int
    velocity: np.ndarray
    appearance: np.ndarray
    keys: tuple
    jersey: np.ndarray | None = None
    contested_frame: int | None = None
    field_history: deque = field(default_factory=deque)

    def predict(self, frame, fps):
        return self.last.center + self.velocity * min(frame - self.frame, fps * 0.35)

    def field_error(self, candidate, frame, fps, field_length):
        if candidate.field_xy is None or len(self.field_history) < 4:
            return None
        last_frame, last_point, anchor = self.field_history[-1]
        gap = (frame - last_frame) / fps
        if gap > 0.60 or anchor != candidate.field_anchor:
            return None
        steps = [
            (current - previous) * fps / (end - start)
            for (start, previous, _), (end, current, _) in pairwise(self.field_history)
        ]
        velocity = np.median(steps, axis=0)
        if np.linalg.norm(velocity) > field_length * 0.15:
            return None
        prediction = last_point + velocity * min(gap, 0.45)
        uncertainty = field_length * (0.006 + 0.04 * gap)
        return float(np.linalg.norm(candidate.field_xy - prediction) / uncertainty)

    def remember_field(self, observation, frame, fps, field_length):
        if observation.field_xy is None or field_length is None:
            return
        if self.field_history:
            previous, point, anchor = self.field_history[-1]
            gap = (frame - previous) / fps
            if (
                observation.field_anchor != anchor or gap > 0.23
                or np.linalg.norm(observation.field_xy - point) > field_length * (0.01 + 0.14 * gap)
            ):
                self.field_history.clear()
        self.field_history.append((frame, observation.field_xy, observation.field_anchor))
        while frame - self.field_history[0][0] > fps * 0.28:
            self.field_history.popleft()

    def cost(self, candidate, frame, fps, contested=False, field_length=None):
        gap = frame - self.frame
        height = max(12, (self.last.height + candidate.height) / 2)
        # Extrapolate briefly. After longer gaps the player may have changed direction.
        predicted = self.predict(frame, fps)
        distance = np.linalg.norm(candidate.center - predicted) / height
        radius = min(3.6, 0.72 + 0.12 * (gap - 1) * 30 / fps)
        appearance = max(0.0, 1.0 - float(self.appearance @ candidate.appearance))
        if distance > radius or appearance > 0.52:
            return UNMATCHABLE
        if gap > fps and appearance > 0.23:
            return UNMATCHABLE
        jersey = 0.0
        if self.jersey is not None and candidate.jersey is not None:
            jersey = float(np.abs(self.jersey - candidate.jersey).mean())
            if contested and jersey > 0.39:
                return UNMATCHABLE
        continuity = 0.0
        if any(key in self.keys for key in candidate.track_keys):
            continuity = 0.04 if contested else 0.24
        scale_error = abs(math.log(candidate.height / self.last.height))
        recovery_cost = 0.06 if candidate.track_keys[0][0] == 'recovery' else 0.0
        appearance_cost = 1.25 * appearance + (1.65 * jersey if contested else 0.0)
        motion = 0.68 * distance / radius
        if contested and field_length is not None:
            field_error = self.field_error(candidate, frame, fps, field_length)
            if field_error is not None:
                motion = 0.45 * motion + 0.32 * min(field_error, 1.6)
        return motion + appearance_cost + 0.15 * scale_error - continuity + recovery_cost

    def update(self, observation, frame, clear, fps):
        gap = frame - self.frame
        measured = (observation.center - self.last.center) / gap
        self.velocity = 0.55 * self.velocity + 0.45 * measured if gap < fps * 0.35 else np.zeros(2)
        if clear:
            feature = 0.88 * self.appearance + 0.12 * observation.appearance
            self.appearance = feature / np.linalg.norm(feature)
            if observation.jersey is not None:
                self.jersey = (
                    observation.jersey if self.jersey is None else 0.9 * self.jersey + 0.1 * observation.jersey
                )
        self.last, self.frame, self.keys = observation, frame, observation.track_keys


def assignment(costs):
    _, choices, _ = lap.lapjv(costs, extend_cost=True, cost_limit=MAX_COST)
    total = sum(costs[row, column] if column >= 0 else MAX_COST for row, column in enumerate(choices))
    return choices, total


def contested_matches(slots, observations, overlaps, frame, fps):
    predictions = np.array([slot.predict(frame, fps) for slot in slots])
    centers = np.array([item.center for item in observations])
    heights = np.array([item.height for item in observations])
    distance = np.linalg.norm(predictions[:, None, :] - centers[None, :, :], axis=2)
    near = distance <= np.maximum(8, 0.34 * heights)
    crowded = (overlaps.max(axis=0) >= 0.28) | (near.sum(axis=0) > 1)
    for slot, close in zip(slots, np.any(near & crowded, axis=1), strict=True):
        if close:
            slot.contested_frame = frame
    recent = np.array([
        slot.contested_frame is not None and frame - slot.contested_frame <= fps * 0.20
        for slot in slots
    ])
    return crowded[None, :] | recent[:, None]


def roster_players(slots, observations, frame, fps, unassigned=None, field_length=None):
    if not observations:
        return []
    overlaps = pairwise_overlap(observations)
    contested = contested_matches(slots, observations, overlaps, frame, fps)
    costs = np.asarray([
        [slot.cost(item, frame, fps, contested[row, column], field_length)
         for column, item in enumerate(observations)]
        for row, slot in enumerate(slots)
    ])
    choices, best = assignment(costs)
    accepted = {}
    for slot_index, observation_index in enumerate(choices):
        if observation_index < 0:
            continue
        slot, candidate = slots[slot_index], observations[observation_index]
        reconnecting = not any(key in slot.keys for key in candidate.track_keys) or frame - slot.frame > 1
        if reconnecting or contested[slot_index, observation_index]:
            score = costs[slot_index, observation_index]
            costs[slot_index, observation_index] = UNMATCHABLE
            _, alternative = assignment(costs)
            costs[slot_index, observation_index] = score
            # Compare complete assignments so another player's clear match cannot block a reconnect.
            margin = AMBIGUITY if reconnecting else 0.07
            if alternative - best < margin:
                continue
        accepted[slot_index] = observation_index

    # Overlapping duplicate boxes can otherwise fill both an active and a missing slot.
    players = []
    owners = {}
    for slot_index, observation_index in sorted(accepted.items(), key=lambda item: costs[item]):
        if any(overlaps[observation_index, other] >= 0.78 for other in owners):
            continue
        item = observations[observation_index]
        clear = not contested[slot_index, observation_index] and item.raw['confidence'] >= 0.35
        slots[slot_index].update(item, frame, clear, fps)
        if clear:
            slots[slot_index].remember_field(item, frame, fps, field_length)
        owners[observation_index] = slot_index
        players.append({
            **item.raw, 'source_track_id': item.raw_id, 'source_track_origin': item.track_keys[0][0],
            'track_id': slot_index + 1,
        })
    # Ownership of a raw ID can move only after another roster slot accepted it.
    raw_owners = {key: slot_index for index, slot_index in owners.items() for key in observations[index].track_keys}
    for slot_index, slot in enumerate(slots):
        slot.keys = tuple(key for key in slot.keys if raw_owners.get(key, slot_index) == slot_index)
    if unassigned is not None:
        displayed = list(owners)
        unmatched = [slot for index, slot in enumerate(slots) if index not in owners.values()]
        candidates = sorted(range(len(observations)), key=lambda i: (
            observations[i].track_keys[0][0] != 'primary', -observations[i].raw['confidence']
        ))
        for index in candidates:
            item = observations[index]
            if len(displayed) >= len(slots):
                break
            if index in owners or item.raw['confidence'] < 0.45:
                continue
            if item.track_keys[0][0] == 'recovery' and not any(
                np.linalg.norm(slot.predict(frame, fps) - item.center) <= max(8, 0.45 * item.height)
                for slot in unmatched
            ):
                continue
            if any(overlaps[index, other] >= 0.55 for other in displayed):
                continue
            unassigned.append({'bbox_xyxy': item.raw['bbox_xyxy'], 'confidence': item.raw['confidence']})
            displayed.append(index)
    return sorted(players, key=lambda player: player['track_id'])


def load_track_report(tracks):
    data = json.loads(Path(tracks).read_text())
    if not isinstance(data, dict) or data.get('version') != 1:
        raise ValueError('Expected version 1 player track JSON')
    try:
        source = Path(data['original_clip'])
        start, end = data['start_frame'], data['end_frame']
        rows = data['frames']
        valid = (
            isinstance(rows, list) and type(start) is int and type(end) is int
            and bool(rows) and len(rows) == end - start + 1
            and all(row['frame'] == index and isinstance(row['players'], list)
                    for index, row in enumerate(rows, start))
        )
    except (KeyError, TypeError):
        valid = False
    if not valid:
        raise ValueError('Track report must include a contiguous range of source frames')
    return data, source, rows


def stabilize_players(tracks, output, roster_size, recovery_tracks=None, *,
                      field_annotations=None, anchors=(), scene_cuts=(),
                      length=110, width=40, end_zone=20):
    if roster_size <= 0:
        raise ValueError('Roster size must be positive')
    data, source, rows = load_track_report(tracks)
    if 'roster_size' in data:
        raise ValueError('Roster stabilization requires the original track-players JSON')
    start, end = data['start_frame'], data['end_frame']
    if len(rows[0]['players']) != roster_size:
        raise ValueError(f'First tracked frame must show exactly {roster_size} known players')
    if recovery_tracks:
        recovery, original, recovery_rows = load_track_report(recovery_tracks)
        fields = ('start_frame', 'end_frame', 'original_size', 'fps')
        if ('roster_size' in recovery or original.resolve() != source.resolve()
                or any(recovery[key] != data[key] for key in fields)):
            raise ValueError('Recovery and primary tracks must cover the same original clip and frame range')
    else:
        recovery_rows = [None] * len(rows)

    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f'Cannot open original clip: {source}')
        metadata = source_metadata(source, capture)
        pixel_size = metadata['width'], metadata['height']
        fps = metadata['fps']
        if list(pixel_size) != data['original_size'] or not math.isclose(fps, data['fps'], abs_tol=0.01):
            raise ValueError('Original clip size or FPS does not match the track report')
        if not 0 <= start <= end < metadata['frame_count']:
            raise ValueError('Track report extends outside the original clip')
        shots, cuts = {}, []
        if field_annotations:
            if not anchors:
                raise ValueError('Provide at least one --anchor for field-motion matching')
            shots, cuts = load_field_anchors(capture, metadata, field_annotations, anchors, scene_cuts,
                                             length, width, end_zone)
            if any(start < cut <= end for cut in cuts):
                raise ValueError('Track each camera shot separately before roster stabilization')
        if start and not capture.set(cv2.CAP_PROP_POS_FRAMES, start):
            raise RuntimeError(f'Cannot seek to roster frame {start}')

        def roster_frames():
            slots = []
            for row, recovery_row in zip(rows, recovery_rows, strict=True):
                frame = row['frame']
                ok, image = capture.read()
                if not ok:
                    raise RuntimeError(f'Cannot decode source frame {frame}')
                observations = observe(image, row['players'])
                if frame != start and recovery_row is not None:
                    observations = merge_observations(observations, observe(image, recovery_row['players'], 'recovery'))
                if field_annotations:
                    transform, anchor, reference = frame_projection(shots, cuts, frame, image)
                    points = project_ground_points([box_feet(item.box) for item in observations],
                                                   transform, reference)
                    for item, point in zip(observations, points, strict=True):
                        if point is not None and 0 <= point[0] <= width and 0 <= point[1] <= length:
                            item.field_xy, item.field_anchor = point, anchor
                unassigned = []
                if frame == start:
                    observations.sort(key=lambda item: item.raw_id)
                    if (
                        len(observations) != roster_size
                        or len({item.raw_id for item in observations}) != roster_size
                        or np.any(pairwise_overlap(observations) >= 0.70)
                    ):
                        raise ValueError('Roster anchor contains invalid or duplicate player boxes')
                    slots = [
                        RosterSlot(item, frame, np.zeros(2), item.appearance, item.track_keys, item.jersey)
                        for item in observations
                    ]
                    for slot in slots:
                        slot.remember_field(slot.last, frame, fps, length if field_annotations else None)
                    players = [
                        {**item.raw, 'source_track_id': item.raw_id, 'source_track_origin': 'primary', 'track_id': index}
                        for index, item in enumerate(observations, start=1)
                    ]
                else:
                    players = roster_players(slots, observations, frame, fps, unassigned,
                                             field_length=length if field_annotations else None)
                draw_players(image, players, (0, 0), frame, roster_size, unassigned)
                yield {'frame': frame, 'players': players, 'unassigned': unassigned}, image

        report = {key: value for key, value in data.items() if key != 'frames'}
        report.update(
            source=str(source),
            input_crop_offset=[0, 0],
            raw_tracks=str(tracks),
            roster_size=roster_size,
            roster_anchor_frame=start,
        )
        if recovery_tracks:
            report['recovery_tracks'] = str(recovery_tracks)
        if field_annotations:
            report['field_motion'] = {
                'annotations': str(field_annotations), 'anchors': sorted(set(anchors)), 'scene_cuts': cuts,
                'length': length, 'width': width, 'end_zone': end_zone,
            }
        write_tracking_outputs(Path(output), fps, pixel_size, report, roster_frames())
    finally:
        capture.release()
