"""Run Map2SLAM, evaluate results, plot final results and render recordings.

Examples:
    map2slam run --config configs/kitti.yaml --set dataset.sequence=05 --output outputs/kitti05
    map2slam run --config configs/generic.yaml --input /path/to/frames --output outputs/folder
    map2slam run --config configs/generic.yaml --input /path/to/video.mp4 --output outputs/video
    map2slam record --config configs/kitti.yaml --set dataset.sequence=05 --output outputs/kitti05-recorded
    map2slam eval outputs/kitti05
    map2slam plot trajectory --run outputs/kitti05 --output figures/kitti05.png
    map2slam viz trajectory --run outputs/kitti05-recorded --output videos/kitti05.mp4
    map2slam viz system --run outputs/kitti05-recorded --output videos/kitti05-system.mp4
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import os
from pathlib import Path
import sys

from map2slam import get_logger
from map2slam.inference.checkpoint import DEFAULT_HF_REPO_ID


def _configure_logging(level: str = "INFO") -> None:
    """Attach one stderr handler; subsequent configuration calls are no-ops."""
    logger = logging.getLogger("map2slam")
    if logger.handlers:
        return

    logger.setLevel(level.upper())
    logger.propagate = False

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    logger.addHandler(handler)


def _add_run_arguments(command):
    """Give computation modes the same input, configuration and output options."""
    command.add_argument(
        "--config",
        type=Path,
        required=True,
        help="YAML configuration file",
    )
    command.add_argument(
        "--input",
        dest="input_path",
        type=Path,
        help="Image directory or video",
    )
    command.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Exact nonexistent or empty output directory",
    )
    command.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY.SUB=VAL",
    )


def _add_evaluation_arguments(parser):
    """Select a result directory without loading the numerical backend."""
    parser.add_argument(
        "directory",
        type=Path,
        help="Single-run or batch result directory; reports are written to its eval/ folder",
    )
    parser.add_argument(
        "--keyframes-only",
        action="store_true",
        help="Evaluate only keyframes selected by each run's keyframes/frame_ids.npy",
    )
    parser.add_argument(
        "--gt-cloud",
        type=Path,
        default=None,
        help="Optional metric ground-truth point cloud for single-run point-cloud evaluation",
    )
    parser.add_argument(
        "--gt-cloud-dir",
        type=Path,
        default=None,
        help="Optional directory of ground-truth point clouds matched by sequence name",
    )
    parser.add_argument("--voxel-size", type=float, default=0.1)
    parser.add_argument(
        "--valid-mask-dir", type=Path,
        help="Frame ID mask directory (default: valid_masks/ beside the ground-truth cloud)",
    )
    parser.add_argument("--thresholds", type=float, nargs="+", default=None)
    parser.add_argument("--icp-max-distance", type=float, default=0.5)
    parser.add_argument("--icp-max-iterations", type=int, default=20)
    parser.add_argument("--block-points", type=int, default=250_000)
    parser.add_argument("--min-depth", type=float, default=1e-4)
    parser.add_argument("--max-depth", type=float, default=None)
    parser.add_argument("--min-confidence", type=float, default=None)
    parser.add_argument("--skip-before-icp-metrics", action="store_true")


def _add_scene_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Exact new PNG file",
    )
    parser.add_argument(
        "--view",
        choices=("top-down", "oblique"),
        default="top-down",
    )
    parser.add_argument(
        "--roll",
        type=float,
        default=0.0,
        help="Screen roll in degrees",
    )

    controls = (
        ("width", int, 2400),
        ("height", int, 1800),
        ("voxel-size", float, 0.018),
        ("max-points", int, 8_000_000),
        ("keyframe-stride", int, 1),
        ("pixel-stride", int, 2),
        ("frustum-stride", int, 1),
        ("frustum-scale", float, 24.0),
        ("point-size", float, 2.3),
        ("min-depth", float, 0.08),
        ("max-depth", float, 8.0),
        ("min-confidence", float, 2.0),
        ("point-color-scale", float, 0.95),
        ("point-color-gamma", float, 0.70),
        ("point-color-lift", float, 0.08),
    )
    help_text = {
        "voxel-size": "Voxel width in meters with GT, otherwise native units",
        "frustum-scale": "Frustum depth in screen pixels",
        "min-depth": "Strict lower depth bound in local camera units",
        "max-depth": "Inclusive upper depth bound in local camera units",
        "min-confidence": "Strict confidence threshold",
    }

    for name, value_type, default in controls:
        parser.add_argument(
            f"--{name}",
            type=value_type,
            default=default,
            help=help_text.get(name, f"Default: {default}"),
        )


def _add_trajectory_video_arguments(command) -> None:
    command.add_argument(
        "--run",
        type=Path,
        required=True,
        action="append",
        help="Completed record run; repeat to compare",
    )
    command.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Exact new .mp4 file; no sidecar",
    )
    command.add_argument(
        "--label",
        action="append",
        help="One label per run; default Ours or run directory names",
    )
    command.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Encoded frames per second",
    )
    command.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Progress-based playback duration in seconds",
    )
    command.add_argument("--width", type=int, default=1920)
    command.add_argument("--height", type=int, default=1080)
    command.add_argument("--axes", choices=("auto", "xy", "xz", "yz"), default="auto")


def _add_system_video_arguments(command) -> None:
    command.add_argument(
        "--run",
        type=Path,
        required=True,
        help="Completed record run",
    )
    command.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Exact new .mp4 file; no sidecar",
    )
    command.add_argument(
        "--device",
        default="cuda:0",
        help="cuda:N (default cuda:0) or cpu",
    )
    command.add_argument("--width", type=int, default=1920)
    command.add_argument("--height", type=int, default=1080)
    command.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Encoded frames per second; samples the recorded runtime",
    )
    command.add_argument(
        "--speed",
        type=float,
        default=0.0,
        help="Recorded runtime multiplier; 0 means 1x",
    )
    command.add_argument(
        "--hold-seconds",
        type=float,
        default=2.0,
        help="Additional canonical hold after recorded completion",
    )
    command.add_argument(
        "--bitrate",
        type=int,
        default=8_000_000,
        help="H.264 bits per second",
    )
    command.add_argument(
        "--points-per-anchor",
        type=int,
        default=12_000,
        help="Maximum deterministic sample from each online/final keyframe",
    )
    command.add_argument(
        "--min-confidence",
        type=float,
        default=2.0,
        help="Strict raw confidence threshold (at least 1)",
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("run", "Compute final trajectory and keyframe geometry"),
        ("record", "Compute final results and record self-contained playback"),
        ("profile", "Compute final results with component timings and GPU samples"),
    ):
        command = commands.add_parser(name, help=help_text)
        _add_run_arguments(command)
        command.set_defaults(handler=_run_estimator, parser=command)

    evaluation = commands.add_parser(
        "eval",
        help="Evaluate trajectories and write JSON metrics",
    )
    _add_evaluation_arguments(evaluation)
    evaluation.set_defaults(handler=_run_evaluation, parser=evaluation)

    plot = commands.add_parser("plot", help="Plot final run results")
    plots = plot.add_subparsers(dest="plot_kind", required=True)
    trajectory = plots.add_parser("trajectory", help="Plot a final trajectory")
    trajectory.add_argument("--run", type=Path, required=True)
    trajectory.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Exact nonexistent PNG or PDF file; no metadata sidecar",
    )
    trajectory.set_defaults(handler=_run_plot, parser=trajectory)

    scene = plots.add_parser("scene", help="Plot a global scene from final keyframes")
    _add_scene_arguments(scene)
    scene.set_defaults(handler=_run_plot, parser=scene)

    profile_plot = plots.add_parser(
        "profile",
        help="Plot completed component and GPU evidence",
    )
    profile_plot.add_argument("--run", type=Path, required=True)
    profile_plot.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Exact nonexistent PNG or PDF file; no metadata sidecar",
    )
    profile_plot.set_defaults(handler=_run_plot, parser=profile_plot)

    viz = commands.add_parser("viz", help="Render completed record runs")
    visualizations = viz.add_subparsers(dest="viz_kind", required=True)
    trajectory_video = visualizations.add_parser(
        "trajectory",
        help="Render recorded trajectory progress and canonical completion",
    )
    _add_trajectory_video_arguments(trajectory_video)
    trajectory_video.set_defaults(handler=_run_visualization, parser=trajectory_video)

    system_video = visualizations.add_parser(
        "system",
        help="Render recorded system runtime and canonical completion",
    )
    _add_system_video_arguments(system_video)
    system_video.set_defaults(handler=_run_visualization, parser=system_video)

    verify = commands.add_parser(
        "verify",
        help="Check installation dependencies and the retrieval weight",
        description="Check GTSAM/RiSAM, SageAttention, the Hugging Face Hub client and weights/retrieval_head.pt.",
    )
    verify.set_defaults(handler=_run_verify, parser=verify)

    return parser.parse_args(argv)


def _prepare_config(args):
    """Select auto input before user overrides; resolve its final path on load."""
    from map2slam.config import load_config
    from map2slam.config import validate_config_file

    config_path = validate_config_file(args.config)

    overrides = list(args.overrides)
    if args.input_path is not None:
        overrides = [
            "dataset.kind=auto",
            f"dataset.input_path={json.dumps(str(args.input_path))}",
        ] + overrides

    cfg = load_config(config_path, overrides=overrides)
    return config_path, cfg


def _run_verify(args: argparse.Namespace) -> int:
    """Check local installation dependencies and weights without a dataset."""
    try:
        retrieval_weight = Path("weights/retrieval_head.pt").resolve()
        if not retrieval_weight.is_file() or not os.access(retrieval_weight, os.R_OK):
            raise ValueError(f"retrieval weight is not a readable file: {retrieval_weight}")

        if importlib.util.find_spec("huggingface_hub") is None:
            raise ValueError("huggingface_hub is not installed. Follow README.md#installation")

        from map2slam.optimization.bindings import require_gtsam_bindings
        from map2slam.optimization.pose_graph import ASYNC_ISAM2_CONTRACT

        _gtsam, _native, gtsam_identity = require_gtsam_bindings()
        ASYNC_ISAM2_CONTRACT.make_params()

        if importlib.util.find_spec("sageattention") is None:
            raise ValueError(
                "patched SageAttention is not importable; follow README.md#installation"
            )
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    result = {
        "status": "ok",
        "bindings": {
            "model_weight": DEFAULT_HF_REPO_ID,
            "retrieval_weight": str(retrieval_weight),
        },
        "gtsam_binding": gtsam_identity,
    }

    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _run_evaluation(args):
    from map2slam.evaluation.command import run

    return run(args, args.parser)


def _run_plot(args):
    try:
        if args.plot_kind == "trajectory":
            from map2slam.visualization.plots.trajectory import plot_trajectory

            plot_trajectory(args.run, args.output)
        elif args.plot_kind == "scene":
            from map2slam.visualization.plots.scene import plot_scene

            plot_scene(args)
        elif args.plot_kind == "profile":
            from map2slam.visualization.plots.profile import plot_profile

            plot_profile(args.run, args.output)
    except (ImportError, ValueError, OSError, RuntimeError) as error:
        args.parser.error(str(error))

    return 0


def _run_visualization(args):
    try:
        if args.viz_kind == "trajectory":
            from map2slam.visualization.video.trajectory import render_trajectory

            render_trajectory(
                args.run,
                args.output,
                labels=args.label,
                fps=args.fps,
                duration=args.duration,
                width=args.width,
                height=args.height,
                axes=args.axes,
            )
        else:
            from map2slam.visualization.video.system import render_system

            render_system(
                args.run,
                args.output,
                device=args.device,
                width=args.width,
                height=args.height,
                fps=args.fps,
                speed=args.speed,
                hold_seconds=args.hold_seconds,
                bitrate=args.bitrate,
                points_per_anchor=args.points_per_anchor,
                min_confidence=args.min_confidence,
            )
    except (ImportError, ValueError, OSError, RuntimeError) as error:
        args.parser.error(str(error))

    return 0


def _run_estimator(args):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "backend:native")

    try:
        from map2slam.datasets.loader import load_inputs
        from map2slam.io.run import validate_output_directory
        from map2slam.system import System
        from map2slam.runtime.devices import resolve_devices
        from map2slam.config import validate_default_config
        from map2slam.config import validate_runtime_preflight

        root = validate_output_directory(args.output)
        config_path, cfg = _prepare_config(args)

        validate_default_config(cfg)
        validate_runtime_preflight(
            config_path=config_path,
            model_weight=cfg.model.checkpoint_path,
            retrieval_weight=(
                cfg.online_correction.retrieval.checkpoint_path
                if cfg.online_correction.enabled else None
            ),
        )

        resolve_devices(cfg)

        _configure_logging(level=cfg.runtime.log_level)

        dataset = load_inputs(
            cfg.dataset.kind,
            cfg.dataset,
            image_size=cfg.model.image_size,
            patch_size=14,
        )
    except (ImportError, ValueError, OSError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    csv = System(cfg, dataset, root).run(
        config_path=config_path,
        mode=args.command,
    )

    logger = get_logger("run_slam")
    logger.info("trajectory -> %s", csv)
    return 0


def main(argv=None):
    args = parse_args(argv)

    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
