"""Command-line tools for incremental disc-localization experiments."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="frisbee",
        description="Frisbee In Motion: CS566 disc localization experiment.",
    )
    commands = parser.add_subparsers(dest="command")
    mask = commands.add_parser("mask-field", help="Mask sidelines and crop a video")
    mask.add_argument("--source", required=True)
    mask.add_argument("--config", required=True, help="JSON field-corner keyframes")
    mask.add_argument("--output", required=True)
    annotation = commands.add_parser("annotate", help="Label disc centers and field landmarks")
    annotation.add_argument("--source", required=True, help="Unmasked clip to annotate")
    annotation.add_argument("--output", help="JSON path (default: data/annotations/<clip>.json)")
    annotation.add_argument("--sample-fps", type=float, default=10, help="Disc labeling rate (default: 10)")
    temporal = commands.add_parser(
        "annotate-temporal", help="Label every frame in a temporal training passage"
    )
    temporal.add_argument("--source", required=True, help="Unmasked clip to annotate")
    temporal.add_argument("--start-frame", type=int, required=True, help="First zero-based frame")
    temporal.add_argument("--end-frame", type=int, required=True, help="Last zero-based frame, inclusive")
    temporal.add_argument("--output", help="JSON path (default: data/temporal_annotations/<clip>_<start>_<end>.json)")
    preview = commands.add_parser("preview-field", help="Generate a top-down PNG from one annotated keyframe")
    video = commands.add_parser("preview-field-video", help="Render a top-down video within calibrated shots")
    for command in (preview, video):
        command.add_argument("--source", required=True, help="Unmasked clip used for labeling")
        command.add_argument("--annotations", required=True, help="JSON with field landmarks")
        command.add_argument("--length", type=float, default=110, help="Full field length (default: 110)")
        command.add_argument("--width", type=float, default=40, help="Field width (default: 40)")
        command.add_argument("--end-zone", type=float, default=20, help="Length of each end zone (default: 20)")
    preview.add_argument("--frame", type=int, required=True, help="Zero-based clip frame")
    preview.add_argument("--output", required=True, help="New PNG file")
    video.add_argument("--output", required=True, help="New side-by-side MP4 file")
    video.add_argument("--start", type=int, required=True, help="First zero-based clip frame")
    video.add_argument("--end", type=int, required=True, help="Last zero-based clip frame, inclusive")
    video.add_argument("--anchor", type=int, action="append", required=True, help="Labeled keyframe (repeatable)")
    video.add_argument("--scene-cut", type=int, action="append", default=[],
                       help="First frame of a new shot (repeatable)")
    prediction = commands.add_parser("predict-disc", help="Save per-frame YOLO disc predictions")
    prediction.add_argument("--source", required=True, help="Clip to run inference on")
    prediction.add_argument("--output", required=True, help="New JSON prediction file")
    prediction.add_argument("--weights", default="yolo11s.pt", help="Local weights (default: yolo11s.pt)")
    prediction.add_argument("--device", default="cpu", help="Inference device (default: cpu)")
    baseline = commands.add_parser("evaluate-disc", help="Score the pretrained YOLO disc baseline")
    baseline.add_argument("--source", required=True, help="Clip to run inference on, with sidecar if masked")
    baseline.add_argument("--annotations", required=True, help="Disc labels from frisbee annotate")
    baseline.add_argument("--output", required=True, help="New JSON with metrics and per-frame predictions")
    baseline.add_argument("--weights", default="yolo11s.pt", help="Local weights (default: yolo11s.pt)")
    baseline.add_argument("--device", default="cpu", help="Inference device (default: cpu)")
    baseline.add_argument("--predictions", help="Reuse a JSON file from predict-disc instead of rerunning inference")
    args = parser.parse_args()
    if args.command == "mask-field":
        from .field import mask_field

        try:
            mask_field(args.source, args.config, args.output)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(1, f"Error: {exc}\n")
    elif args.command == "annotate":
        from .annotation import annotate

        try:
            annotate(args.source, args.output, args.sample_fps)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(1, f"Error: {exc}\n")
    elif args.command == "annotate-temporal":
        from .temporal_annotation import annotate_temporal

        try:
            annotate_temporal(args.source, args.output, args.start_frame, args.end_frame)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(1, f"Error: {exc}\n")
    elif args.command == "preview-field":
        from .homography import preview_field

        try:
            preview_field(args.source, args.annotations, args.frame, args.output,
                          args.length, args.width, args.end_zone)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(1, f"Error: {exc}\n")
    elif args.command == "preview-field-video":
        from .field_video import preview_field_video

        try:
            preview_field_video(args.source, args.annotations, args.output, args.start, args.end,
                                args.anchor, args.scene_cut, args.length, args.width, args.end_zone)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(1, f"Error: {exc}\n")
    elif args.command == "predict-disc":
        from .disc_baseline import save_disc_predictions

        try:
            save_disc_predictions(args.source, args.output, args.weights, args.device)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(1, f"Error: {exc}\n")
    elif args.command == "evaluate-disc":
        from .disc_baseline import evaluate_disc

        try:
            evaluate_disc(
                args.source, args.annotations, args.output, args.weights, args.device,
                args.predictions,
            )
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(1, f"Error: {exc}\n")
    else:
        parser.print_help()
