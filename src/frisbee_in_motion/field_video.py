"""Track camera movement from labeled field keyframes and preview the visible ground."""

from bisect import bisect_right
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .annotation import source_metadata
from .homography import field_homography, load_field_annotations, validate_field_projection, warp_field


FLOW_OPTIONS = {'winSize': (25, 25), 'maxLevel': 3}
MIN_MATCHES = 25


class FieldAnchor:
    def __init__(self, frame, points, length, width, end_zone):
        self.gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.transform = field_homography(points, length, width, end_zone)
        pixels = np.array([list(points.values())], dtype=np.float64)
        self.support = cv2.perspectiveTransform(pixels, self.transform)[0]
        self.height_px, self.width_px = self.gray.shape

        # Sample texture near ground markings and limit the influence of moving players.
        segments = [[(0, y), (width, y)] for y in (0, end_zone, length - end_zone, length)]
        stations = np.linspace(0, length, 9)
        segments.extend(
            [(x, start), (x, end)]
            for x in (0, width)
            for start, end in zip(stations, stations[1:])
        )
        field_to_image = np.linalg.inv(self.transform)
        segments = np.asarray(segments, dtype=np.float64)
        image_segments = cv2.perspectiveTransform(segments, field_to_image)
        # Draw only segments that project on the visible side of the camera.
        depth = segments @ field_to_image[2, :2] + field_to_image[2, 2]
        visible_depth = np.dot(self.support[0], field_to_image[2, :2]) + field_to_image[2, 2]
        image_segments = image_segments[np.all(depth * visible_depth > 0, axis=1)]
        # These chords supply sideline texture when the full sideline crosses the horizon.
        hull = cv2.convexHull(pixels.astype(np.float32).reshape(-1, 2)).reshape(-1, 2)
        mask = np.zeros_like(self.gray)
        paint_band = max(5, round(self.height_px * 0.10))
        for start, end in np.clip(np.rint(image_segments), -1_000_000, 1_000_000).astype(int):
            cv2.line(mask, tuple(start), tuple(end), 255, paint_band)
        cv2.polylines(mask, [np.rint(hull).astype(np.int32)], True, 255, paint_band)
        self.features = cv2.goodFeaturesToTrack(self.gray, 400, 0.003, 10, mask=mask)

    def estimate(self, gray):
        """Estimate a current-frame-to-field transform, or return None on weak matches."""
        if self.features is None or len(self.features) < MIN_MATCHES:
            return None
        tracked, forward, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.features, None, **FLOW_OPTIONS)
        if tracked is None or forward is None:
            return None
        forward_ok = (forward[:, 0] == 1) & np.isfinite(tracked[:, 0]).all(axis=1)
        tracked, reference = tracked[forward_ok], self.features[forward_ok]
        if len(tracked) < MIN_MATCHES:
            return None
        returned, backward, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, tracked, None, **FLOW_OPTIONS)
        if returned is None or backward is None:
            return None
        tolerance = max(1.0, 1.5 * self.height_px / 1080)
        error = np.linalg.norm((returned - reference)[:, 0], axis=1)
        keep = (backward[:, 0] == 1) & (error < tolerance)
        if np.count_nonzero(keep) < MIN_MATCHES:
            return None

        motion, inliers = cv2.findHomography(tracked[keep], reference[keep], cv2.RANSAC, tolerance * 4 / 3)
        if motion is None or inliers is None or not np.isfinite(motion).all():
            return None
        good = inliers[:, 0].astype(bool)
        if np.count_nonzero(good) < MIN_MATCHES or good.mean() < 0.60:
            return None
        spread = np.ptp(reference[keep][good, 0], axis=0)
        if np.any(spread < [0.31 * self.width_px, 0.23 * self.height_px]):
            return None

        transform = self.transform @ motion
        try:
            validate_field_projection(transform, self.support)
        except ValueError:
            return None
        return transform


def read_frame(capture, index):
    if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
        raise RuntimeError(f'Cannot seek to frame {index}')
    ok, frame = capture.read()
    if not ok:
        raise RuntimeError(f'Cannot read frame {index}')
    return frame


def load_field_anchors(capture, metadata, annotations, anchors, scene_cuts, length, width, end_zone):
    labels = load_field_annotations(annotations)
    if labels.get('source') != metadata:
        raise ValueError('Annotations do not match the source clip')
    count = metadata['frame_count']
    cuts = sorted(set(scene_cuts))
    if any(not 0 < cut < count for cut in cuts):
        raise ValueError(f'Use scene cut indices within 1–{count - 1}')

    shots = {}
    for index in sorted(set(anchors)):
        if not 0 <= index < count:
            raise ValueError(f'Anchor frame {index} is outside the clip')
        try:
            anchor = FieldAnchor(read_frame(capture, index), labels['field'].get(str(index), {}),
                                 length, width, end_zone)
        except ValueError as exc:
            raise ValueError(f'Anchor frame {index}: {exc}') from exc
        shots.setdefault(bisect_right(cuts, index), []).append((index, anchor))
    return shots, cuts


def frame_projection(shots, cuts, index, frame):
    candidates = shots.get(bisect_right(cuts, index), [])
    if not candidates:
        return None, None, None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for anchor_index, anchor in sorted(candidates, key=lambda item: abs(index - item[0])):
        transform = anchor.transform if index == anchor_index else anchor.estimate(gray)
        if transform is not None:
            return transform, anchor_index, anchor.support[0]
    return None, anchor_index, None


def field_panel_geometry(length, width):
    scale = min(298 / width, 715 / length)
    size = round(width * scale) + 1, round(length * scale) + 1
    return (980 + (298 - size[0]) // 2, 40), scale, size


def panel(frame, transform, index, anchor_index, reference, length, width, camera_view=None):
    canvas = np.full((768, 1280, 3), 24, dtype=np.uint8)
    original_height, original_width = frame.shape[:2]
    scale = min(940 / original_width, 680 / original_height)
    size = max(1, round(original_width * scale)), max(1, round(original_height * scale))
    x, y = 20 + (940 - size[0]) // 2, 48 + (680 - size[1]) // 2
    camera_view = frame if camera_view is None else camera_view
    canvas[y:y + size[1], x:x + size[0]] = cv2.resize(camera_view, size, interpolation=cv2.INTER_AREA)

    text_style = cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 1, cv2.LINE_AA
    cv2.putText(canvas, f'Drone footage  |  Clip frame {index}', (20, 28), *text_style)
    if transform is None:
        status = 'No anchor in this shot' if anchor_index is None else 'Alignment unreliable'
        cv2.putText(canvas, status, (980, 28), *text_style)
        return canvas

    cv2.putText(canvas, f'Top-down field  |  Anchor {anchor_index}', (980, 28), *text_style)
    (left, top), scale, (width_px, length_px) = field_panel_geometry(length, width)
    overhead = warp_field(frame, transform, (width_px, length_px), scale, reference)
    canvas[top:top + length_px, left:left + width_px] = overhead
    return canvas


def preview_field_video(source, annotations, output, start, end, anchors, scene_cuts, length, width, end_zone):
    source, output = Path(source), Path(output)
    if output.suffix.lower() != '.mp4':
        raise ValueError('Video output must be an MP4')
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f'Cannot open video: {source}')
        metadata = source_metadata(source, capture)
        count = metadata['frame_count']
        if not 0 <= start <= end < count:
            raise ValueError(f'Use a frame range within 0–{count - 1}')
        shots, cuts = load_field_anchors(capture, metadata, annotations, anchors, scene_cuts,
                                         length, width, end_zone)

        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as directory:
            candidate = Path(directory) / output.name
            writer = cv2.VideoWriter(str(candidate), cv2.VideoWriter_fourcc(*'mp4v'), metadata['fps'], (1280, 768))
            unreliable = []
            try:
                if not writer.isOpened():
                    raise RuntimeError('Cannot open output video writer')
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, start):
                    raise RuntimeError(f'Cannot seek to frame {start}')
                for index in range(start, end + 1):
                    ok, frame = capture.read()
                    if not ok:
                        raise RuntimeError(f'Cannot read frame {index}')
                    transform, anchor_index, reference = frame_projection(shots, cuts, index, frame)
                    if transform is None:
                        if unreliable and index == unreliable[-1][1] + 1:
                            unreliable[-1][1] = index
                        else:
                            unreliable.append([index, index])
                    writer.write(panel(frame, transform, index, anchor_index, reference, length, width))
            finally:
                writer.release()
            output.hardlink_to(candidate)
    finally:
        capture.release()

    skipped = sum(last - first + 1 for first, last in unreliable)
    print(f'Saved {end - start + 1} frames to {output}. Uncalibrated: {skipped}.')
    if unreliable:
        print('Uncalibrated frame ranges: ' + ', '.join(f'{first}–{last}' for first, last in unreliable))
