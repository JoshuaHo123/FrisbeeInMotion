# Experiment plan

## Research question

Do temporal disc-localization methods improve on frame-by-frame YOLO detection
in drone footage, and does combining YOLO evidence with TrackNet help with
small, fast, and intermittently occluded discs?

## Current development baseline

- Source: own drone footage, `Game to 3.mp4`, 0:55–1:20 (749 frames).
- Detection: pretrained YOLO11s, image size 2560, confidence 0.25, frisbee class 29.
- Sidelines excluded using a manually specified field polygon.
- Direct `yolo predict` produces the labeled overlay; no custom detection script
  is required. This is development footage, not held-out evaluation data.

## Preliminary observations

Higher inference resolution improved visibility of detections in manual review.
An exploratory tiled YOLO11n test recovered some small discs but also produced
false candidates; the current workflow uses direct YOLO11s for simplicity.

Default ByteTrack did not reliably associate detections. In a diagnostic on
frames 225–314 of the current clip, YOLO11s produced candidates on 54 of 90 frames
while ByteTrack returned confirmed tracks on 7. These are candidate counts, not
accuracy measurements, and the tracker was initialized at frame 225 for this
diagnostic. Sparse detections and overlap-based association are likely obstacles.

The development clip now has 223 reviewed samples. With the highest-confidence
YOLO box per frame, 64 of 139 visible-disc frames were localized within 1% of
the original image diagonal (46.0%). Coverage was 71 of 139 (51.1%).
The median center error on detected visible frames was 0.19% of the image
diagonal. There were predictions on 13 of 84 frames marked not visible.
These results describe the development clip. Held-out evaluation and a
comparison with temporal tracking remain open.

## Planned minimum experiment

- Keep the current clip for development and select two short held-out clips.
- Keep the existing 10 FPS labels for consistent evaluation, and annotate
  selected short passages at consecutive source frames for temporal-model
  training. Distinguish confidently absent discs from occluded/uncertain frames.
- Preserve pretrained YOLO11s as the frame-by-frame baseline. Train a
  TrackNet-style temporal model on short frame sequences with disc-center
  heatmap targets, following the approach cited in the proposal.
- Compare YOLO-only, TrackNet-only, and a hybrid that uses YOLO candidates while
  retaining a search path for frames YOLO misses. Keep a constant-velocity
  Kalman tracker as a lightweight temporal reference, with at most three
  explicitly marked motion-only predictions.
- Reset model/tracker state at camera cuts. Freeze model, confidence, and
  association settings before held-out evaluation; split training and
  validation by source clip or recording session.
- Export predictions, metrics, and a side-by-side overlay from the same saved run.

## Evaluation

- Localization success: fraction of visible frames with a prediction within 1%
  of the image diagonal of the ground-truth center; missing predictions fail.
- Coverage: fraction of visible frames with a prediction.
- Median normalized center error on visible frames with predictions, reported
  alongside coverage.
- False predictions on frames confidently labeled as not visible. Exclude
  occluded/uncertain frames from negative scoring when the disc center cannot be
  established.
- Compare all methods on the same held-out frames; report inference cost and
  qualitative failures including blur, clutter, orientation changes, camera
  movement, occlusion, and drift.

## Implementation order

1. Annotate the existing sampled evaluation frames and denser consecutive
   training passages; separate held-out footage by source recording.
2. Save YOLO baseline detections and freeze its settings.
3. Train and validate a TrackNet-style temporal heatmap model; then test a
   hybrid with YOLO candidates and a fallback search for missed detections.
4. Run the lightweight Kalman comparator with explicitly limited predictions
   and reset all temporal state at camera cuts.
5. Evaluate every method against identical held-out labels and export
   comparable overlays from saved predictions.
6. If data supports it, investigate a physics-informed layer for confidently
   airborne disc flight. Do not apply a flight prior through possession or
   occlusion.
7. Write the report using measured comparisons and documented limitations.

## Boundaries and open inputs

Quantitative evaluation, TrackNet training, and disc-specific temporal tracking
are not implemented yet. TrackNet should be evaluated as an adaptation to
Ultimate footage, especially under clutter and occlusion, rather than assumed to
transfer unchanged. A physics-informed flight layer remains a follow-up to the
measured YOLO and TrackNet results. Player tracking, field mapping, and
statistics are outside this minimum disc experiment.

Held-out footage selection, the course rubric, deadlines, and final experiment settings
still need to be confirmed. Keep original videos local. For a larger final
dataset, split by source video or recording session to avoid leakage.
