"""Project tracked players onto the field and render recent ground-plane movement."""

import math
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .annotation import source_metadata
from .field_video import field_panel_geometry, frame_projection, load_field_anchors, panel
from .homography import box_feet, project_ground_points
from .player_roster import load_track_report
from .player_tracking import TRACK_COLORS, draw_players, write_tracking_outputs


def project_players(players, transform, reference, length, width):
    """Keep every numbered observation and record when its field position is unavailable."""
    feet = [box_feet(player['bbox_xyxy']) for player in players]
    points = project_ground_points(feet, transform, reference)
    projected = []
    for player, foot, point in zip(players, feet, points, strict=True):
        within_field = point is not None and 0 <= point[0] <= width and 0 <= point[1] <= length
        projected.append({**player, 'foot_xy': foot, 'field_xy': None if point is None else point.tolist(),
                          'within_field': bool(within_field)})
    return projected


class MotionTrails:
    def __init__(self, fps, field_size):
        self.fps = fps
        self.trail_frames = max(1, round(1.0 * fps))
        self.velocity_frames = max(4, round(0.35 * fps))
        self.max_step = 0.025 * max(field_size)
        self.histories = {}
        self.last_anchor = None

    def update(self, frame, players, anchor):
        visible = set()
        for player in players:
            track_id = player['track_id']
            player['velocity_xy_per_second'] = None
            if not player['within_field']:
                continue
            point = np.array(player['field_xy'], dtype=np.float64)
            visible.add(track_id)
            trail = self.histories.setdefault(track_id, deque(maxlen=self.trail_frames))
            if trail:
                last_frame, last = trail[-1]
                limit = self.max_step * (0.60 if anchor != self.last_anchor else 1)
                if frame != last_frame + 1 or np.linalg.norm(point - last) > limit:
                    trail.clear()
            trail.append((frame, point))
            recent = list(trail)[-self.velocity_frames:]
            if len(recent) == self.velocity_frames:
                offsets = (np.arange(len(recent)) - (len(recent) - 1) / 2) / self.fps
                positions = np.array([sample[1] for sample in recent])
                player['velocity_xy_per_second'] = ((offsets @ positions) / (offsets @ offsets)).tolist()

        self.histories = {track_id: trail for track_id, trail in self.histories.items() if track_id in visible}
        self.last_anchor = anchor


def draw_trails(canvas, histories, length, width):
    origin, scale, _ = field_panel_geometry(length, width)
    for track_id, trail in histories.items():
        points = np.array([point for _, point in trail])
        pixels = np.rint(points * scale + origin).astype(np.int32)
        color = TRACK_COLORS[track_id % len(TRACK_COLORS)]
        if len(pixels) > 1:
            cv2.polylines(canvas, [pixels], False, (18, 18, 18), 4, cv2.LINE_AA)
            cv2.polylines(canvas, [pixels], False, color, 2, cv2.LINE_AA)
        x, y = map(int, pixels[-1])
        cv2.circle(canvas, (x, y), 6, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(canvas, (x, y), 4, color, -1, cv2.LINE_AA)
        label = str(track_id)
        label_origin = (min(x + 7, 1252), max(y - 6, 44))
        for ink, thickness in (((16, 16, 16), 3), (color, 1)):
            cv2.putText(canvas, label, label_origin, cv2.FONT_HERSHEY_SIMPLEX, 0.52, ink, thickness, cv2.LINE_AA)


def project_player_movement(tracks, annotations, output, anchors, scene_cuts, length, width, end_zone):
    data, source, rows = load_track_report(tracks)
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f'Cannot open original clip: {source}')
        metadata = source_metadata(source, capture)
        fps = metadata['fps']
        if [metadata['width'], metadata['height']] != data['original_size'] or not math.isclose(
            fps, data['fps'], abs_tol=0.01
        ):
            raise ValueError('Original clip size or FPS does not match the track report')
        start, end = data['start_frame'], data['end_frame']
        if not 0 <= start <= end < metadata['frame_count']:
            raise ValueError('Track report extends outside the original clip')
        shots, cuts = load_field_anchors(capture, metadata, annotations, anchors, scene_cuts,
                                         length, width, end_zone)
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, start):
            raise RuntimeError(f'Cannot seek to frame {start}')

        def movement_frames():
            motion = MotionTrails(fps, (length, width))
            for row in rows:
                frame = row['frame']
                ok, image = capture.read()
                if not ok:
                    raise RuntimeError(f'Cannot read source frame {frame}')
                if frame in cuts:
                    motion.histories.clear()
                transform, anchor, reference = frame_projection(shots, cuts, frame, image)
                players = project_players(row['players'], transform, reference, length, width)
                motion.update(frame, players, anchor)
                camera = image.copy()
                draw_players(camera, players, (0, 0), frame, data.get('roster_size'), row.get('unassigned', ()))
                overlay = panel(image, transform, frame, anchor, reference, length, width, camera_view=camera)
                draw_trails(overlay, motion.histories, length, width)
                yield {
                    'frame': frame,
                    'time_s': frame / fps,
                    'field_anchor': anchor if transform is not None else None,
                    'players': players,
                }, overlay

        report = {
            'version': 1,
            'source': str(source),
            'player_tracks': str(tracks),
            'field_annotations': str(annotations),
            'anchors': sorted(set(anchors)),
            'scene_cuts': cuts,
            'fps': fps,
            'start_frame': start,
            'end_frame': end,
            'field': {'length': length, 'width': width, 'end_zone': end_zone,
                      'origin': 'end A, side A', 'x': 'toward side B', 'y': 'toward end B'},
        }
        write_tracking_outputs(Path(output), fps, (1280, 768), report, movement_frames())
    finally:
        capture.release()
