# Experiment plan

## Research question

Does a lightweight temporal tracker improve disc localization over
frame-by-frame detection in drone footage?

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
- Annotate disc centers at 10 frames per second, recording visibility explicitly.
- Compare pretrained YOLO11s frisbee detections against the same detections with
  a constant-velocity Kalman tracker.
- Initialize automatically and predict through at most three missing frames.
- Freeze confidence and association settings before held-out evaluation.
- Export predictions, metrics, and a side-by-side overlay from the same saved run.

## Evaluation

- Localization success: fraction of visible frames with a prediction within 1%
  of the image diagonal of the ground-truth center; missing predictions fail.
- Coverage: fraction of visible frames with a prediction.
- Median normalized center error on visible frames with predictions, reported
  alongside coverage.
- Qualitative failures: blur, occlusion, camera movement, false detections,
  and drift. Do not score unknown centers during full occlusion.

## Implementation order

1. Annotate sampled frames with center points and visibility labels.
2. Save baseline detections and freeze settings before held-out evaluation.
3. Add a disc-specific center-motion tracker with short, explicitly marked
   predictions through missed detections; reset at camera cuts.
4. Evaluate against labels and export overlays from the same saved predictions.
5. Write the report using measured results and documented limitations.

## Boundaries and open inputs

Quantitative evaluation and disc-specific temporal tracking are not implemented
yet. The planned tracker is a motion prior,
not a physical model of disc flight. Player tracking, field mapping, statistics,
and physics-informed neural networks are stretch goals.

Held-out footage selection, the course rubric, deadlines, and final experiment settings
still need to be confirmed. Keep original videos local. For a larger final
dataset, split by source video or recording session to avoid leakage.
