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
    prediction = commands.add_parser("predict-disc", help="Save per-frame YOLO disc predictions")
    prediction.add_argument("--source", required=True, help="Clip to run inference on")
    prediction.add_argument("--output", required=True, help="New JSON prediction file")
    prediction.add_argument("--weights", default="yolo11s.pt", help="Local weights (default: yolo11s.pt)")
    prediction.add_argument("--device", default="cpu", help="Inference device (default: cpu)")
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
    baseline.add_argument("--predictions", help="Reuse a JSON file from predict-disc instead of rerunning inference")
    train_tn = commands.add_parser("train-tracknet", help="Train SmallTrackNet on temporal disc annotations")
    train_tn.add_argument("--manifest", required=True, help="Temporal pilot manifest JSON")
    train_tn.add_argument("--output", required=True, help="New .pt checkpoint path")
    train_tn.add_argument("--epochs", type=int, default=25, help="Training epochs (default: 25)")
    train_tn.add_argument("--batch-size", type=int, default=8, help="Batch size (default: 8)")
    train_tn.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3)")
    train_tn.add_argument("--sequence-length", type=int, default=3, help="Odd frame window length (default: 3)")
    train_tn.add_argument("--width", type=int, default=0, help="Model input width (default: 0 for native)")
    train_tn.add_argument("--height", type=int, default=0, help="Model input height (default: 0 for native)")
    train_tn.add_argument("--crop-width", type=int, default=512, help="Training crop width (default: 512, 0 for full frame)")
    train_tn.add_argument("--crop-height", type=int, default=512, help="Training crop height (default: 512, 0 for full frame)")
    train_tn.add_argument("--heatmap-scale", type=int, default=2, help="Heatmap stride: 1, 2, 4, or 8 (default: 2)")
    train_tn.add_argument("--sigma", type=float, default=2.0, help="Target Gaussian sigma (default: 2.0)")
    train_tn.add_argument("--base-channels", type=int, default=16, help="Base conv channels (default: 16)")
    train_tn.add_argument("--dropout", type=float, default=0.1, help="Bottleneck 2D dropout (default: 0.1)")
    train_tn.add_argument("--conf-threshold", type=float, default=0.25, help="Validation peak threshold (default: 0.25)")
    train_tn.add_argument("--device", default="auto", help="Training device: auto, cpu, mps, or cuda (default: auto)")
    train_tn.add_argument("--no-cache", action="store_true", help="Decode video frames every epoch instead of caching")
    pred_tn = commands.add_parser("predict-tracknet", help="Run TrackNet inference and save per-frame predictions")
    pred_tn.add_argument("--source", required=True, help="Clip to run inference on")
    pred_tn.add_argument("--checkpoint", required=True, help="Trained TrackNet .pt checkpoint")
    pred_tn.add_argument("--output", required=True, help="New JSON prediction file")
    pred_tn.add_argument("--scene-cut", type=int, action="append", default=[],
                         help="First frame of a new shot (repeatable)")
    pred_tn.add_argument("--conf-threshold", type=float, default=0.25, help="Peak confidence threshold (default: 0.25)")
    pred_tn.add_argument("--max-detections", type=int, default=5, help="Max candidates per frame (default: 5)")
    pred_tn.add_argument("--device", default="auto", help="Inference device: auto, cpu, mps, or cuda (default: auto)")
    render = commands.add_parser("render-predictions", help="Render saved disc predictions onto a video")
    render.add_argument("--source", required=True, help="Source clip matching the predictions JSON")
    render.add_argument("--predictions", required=True, help="JSON file from predict-disc or predict-tracknet")
    render.add_argument("--output", required=True, help="New MP4 overlay file")
    render.add_argument("--annotations", help="Optional disc annotations JSON to draw ground truth")
    render.add_argument("--start", type=int, default=0, help="First zero-based clip frame (default: 0)")
    render.add_argument("--end", type=int, help="Last zero-based clip frame, inclusive (default: end of clip)")
    render.add_argument("--top-only", action="store_true", help="Draw only the highest-confidence detection per frame")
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
    elif args.command == "train-tracknet":
        from .tracknet import train_tracknet

        try:
            if (args.width == 0) != (args.height == 0):
                raise ValueError("Pass both --width and --height as 0 for native size, or both positive")
            if (args.crop_width == 0) != (args.crop_height == 0):
                raise ValueError("Pass both --crop-width and --crop-height as 0 for full frame, or both positive")
            input_size = None if args.width == 0 else (args.width, args.height)
            crop_size = None if args.crop_width == 0 else (args.crop_width, args.crop_height)
            train_tracknet(
                args.manifest,
                args.output,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                sequence_length=args.sequence_length,
                input_size=input_size,
                crop_size=crop_size,
                heatmap_scale=args.heatmap_scale,
                sigma=args.sigma,
                base_channels=args.base_channels,
                dropout=args.dropout,
                conf_threshold=args.conf_threshold,
                device=args.device,
                cache_frames=not args.no_cache,
            )
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(1, f"Error: {exc}\n")
    elif args.command == "predict-tracknet":
        from .tracknet import save_tracknet_predictions

        try:
            save_tracknet_predictions(
                args.source,
                args.checkpoint,
                args.output,
                scene_cuts=args.scene_cut,
                conf_threshold=args.conf_threshold,
                max_detections=args.max_detections,
                device=args.device,
            )
        except (ValueError, OSError, RuntimeError) as exc:
            parser.exit(1, f"Error: {exc}\n")
    elif args.command == "render-predictions":
        from .overlay import render_predictions

        try:
            render_predictions(
                args.source,
                args.predictions,
                args.output,
                annotations=args.annotations,
                start_frame=args.start,
                end_frame=args.end,
                top_only=args.top_only,
            )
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
