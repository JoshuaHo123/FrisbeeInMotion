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
    video = commands.add_parser("preview-field-video", help="Render a top-down video within calibrated shots")
    movement = commands.add_parser("project-player-movement", help="Render player paths and export field positions")
    for command in (preview, video):
        command.add_argument("--source", required=True, help="Unmasked clip used for labeling")
    for command in (preview, video, movement):
        command.add_argument("--annotations", required=True, help="JSON with field landmarks")
        command.add_argument("--length", type=float, default=110, help="Full field length (default: 110)")
        command.add_argument("--width", type=float, default=40, help="Field width (default: 40)")
        command.add_argument("--end-zone", type=float, default=20, help="Length of each end zone (default: 20)")
    preview.add_argument("--frame", type=int, required=True, help="Zero-based clip frame")
    preview.add_argument("--output", required=True, help="New PNG file")
    video.add_argument("--output", required=True, help="New side-by-side MP4 file")
    video.add_argument("--start", type=int, required=True, help="First zero-based clip frame")
    video.add_argument("--end", type=int, required=True, help="Last zero-based clip frame, inclusive")
    for command in (video, movement):
        command.add_argument("--anchor", type=int, action="append", required=True, help="Labeled keyframe (repeatable)")
        command.add_argument("--scene-cut", type=int, action="append", default=[],
                             help="First frame of a new shot (repeatable)")
    movement.add_argument("--tracks", required=True, help="JSON from track-players or stabilize-players")
    movement.add_argument("--output", required=True, help="New movement overlay MP4 and field-coordinate JSON")
    baseline = commands.add_parser("evaluate-disc", help="Score the pretrained YOLO disc baseline")
    baseline.add_argument("--source", required=True, help="Clip to run inference on, with sidecar if masked")
    baseline.add_argument("--annotations", required=True, help="Disc labels from frisbee annotate")
    baseline.add_argument("--output", required=True, help="New JSON with metrics and per-frame predictions")
    baseline.add_argument("--weights", default="yolo11s.pt", help="Local weights (default: yolo11s.pt)")
    baseline.add_argument("--device", default="cpu", help="Inference device (default: cpu)")
    players = commands.add_parser("track-players", help="Track people with YOLO within one shot")
    players.add_argument("--source", required=True, help="Input clip, with the mask sidecar if masked")
    players.add_argument("--start", type=int, required=True, help="First zero-based clip frame")
    players.add_argument("--end", type=int, required=True, help="Last zero-based clip frame, inclusive")
    players.add_argument("--output", required=True, help="New overlay MP4 with a matching JSON report")
    players.add_argument("--device", default="cpu", help="Inference device (default: cpu)")
    players.add_argument("--tracker", default="bytetrack.yaml", help="Ultralytics tracker YAML (default: bytetrack.yaml)")
    roster = commands.add_parser("stabilize-players", help="Reconnect player tracks to a fixed roster")
    roster.add_argument("--tracks", required=True, help="JSON from track-players")
    roster.add_argument("--recovery-tracks", help="Optional track-players JSON from the unmasked clip")
    roster.add_argument("--roster-size", type=int, required=True, help="Number of players in the first tracked frame")
    roster.add_argument("--output", required=True, help="New roster overlay MP4 with a matching JSON report")
    roster.add_argument("--field-annotations", help="Optional field landmark JSON for motion matching")
    roster.add_argument("--anchor", type=int, action="append", default=[], help="Labeled field keyframe (repeatable)")
    roster.add_argument("--scene-cut", type=int, action="append", default=[], help="First frame of a new shot")
    roster.add_argument("--length", type=float, default=110, help="Full field length (default: 110)")
    roster.add_argument("--width", type=float, default=40, help="Field width (default: 40)")
    roster.add_argument("--end-zone", type=float, default=20, help="Length of each end zone (default: 20)")
    heatmap = commands.add_parser("team-heatmap", help="Plot both teams' on-field occupancy")
    heatmap.add_argument("--movement", required=True, help="JSON from project-player-movement")
    heatmap.add_argument("--teams", required=True, help="JSON mapping roster IDs to teams")
    heatmap.add_argument("--output", required=True, help="New team heatmap PNG")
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
    elif args.command == "preview-field-video":
        from .field_video import preview_field_video

        try:
            preview_field_video(args.source, args.annotations, args.output, args.start, args.end,
                                args.anchor, args.scene_cut, args.length, args.width, args.end_zone)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(1, f"Error: {exc}\n")
    elif args.command == "evaluate-disc":
        from .disc_baseline import evaluate_disc

        try:
            evaluate_disc(args.source, args.annotations, args.output, args.weights, args.device)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(1, f"Error: {exc}\n")
    elif args.command == "track-players":
        from .player_tracking import track_players

        try:
            track_players(args.source, args.output, args.start, args.end, args.device, args.tracker)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(1, f"Error: {exc}\n")
    elif args.command == "stabilize-players":
        from .player_roster import stabilize_players

        try:
            stabilize_players(args.tracks, args.output, args.roster_size, args.recovery_tracks,
                              field_annotations=args.field_annotations, anchors=args.anchor, scene_cuts=args.scene_cut,
                              length=args.length, width=args.width, end_zone=args.end_zone)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(1, f"Error: {exc}\n")
    elif args.command == "project-player-movement":
        from .player_movement import project_player_movement

        try:
            project_player_movement(args.tracks, args.annotations, args.output, args.anchor,
                                    args.scene_cut, args.length, args.width, args.end_zone)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(1, f"Error: {exc}\n")
    elif args.command == "team-heatmap":
        from .player_heatmap import plot_team_heatmap

        try:
            plot_team_heatmap(args.movement, args.teams, args.output)
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(1, f"Error: {exc}\n")
    else:
        parser.print_help()
