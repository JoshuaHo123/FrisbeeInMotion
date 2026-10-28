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
    args = parser.parse_args()
    if args.command == "mask-field":
        from .field import mask_field

        try:
            mask_field(args.source, args.config, args.output)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(1, f"Error: {exc}\n")
    else:
        parser.print_help()
