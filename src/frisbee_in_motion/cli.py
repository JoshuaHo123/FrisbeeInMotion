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
    preview = commands.add_parser("preview-field", help="Generate a top-down PNG from one annotated keyframe")
    preview.add_argument("--source", required=True, help="Unmasked clip used for labeling")
    preview.add_argument("--annotations", required=True, help="JSON from frisbee annotate")
    preview.add_argument("--frame", type=int, required=True, help="Zero-based clip frame")
    preview.add_argument("--output", required=True, help="New PNG file")
    preview.add_argument("--length", type=float, default=110, help="Full field length (default: 110)")
    preview.add_argument("--width", type=float, default=40, help="Field width (default: 40)")
    preview.add_argument("--end-zone", type=float, default=20, help="Length of each end zone (default: 20)")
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
    elif args.command == "preview-field":
        from .homography import preview_field

        try:
            preview_field(args.source, args.annotations, args.frame, args.output,
                          args.length, args.width, args.end_zone)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(1, f"Error: {exc}\n")
    else:
        parser.print_help()
