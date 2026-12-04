"""Canonical run metadata, trajectory and keyframe I/O."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Mapping
import zipfile
import numpy as np
import yaml
from map2slam.scene.trajectory import TrajectoryResult, KeyframeResult
from dataclasses import dataclass
import os
import stat



def validate_output_directory(root: Path) -> Path:
    """Check the selected path without creating files or appending subdirectories."""
    root = Path(root)

    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(f"Output path must be a nonexistent or empty directory: {root}")

    if root.is_symlink() and not root.exists():
        raise FileExistsError(f"Output path is a dangling symlink: {root}")

    return root


def _write_csv(stream, trajectory: TrajectoryResult) -> None:
    pose_columns = [f"c2w_{row}{column}" for row in range(3) for column in range(4)]
    stream.write("# frame_id,timestamp," + ",".join(pose_columns) + "\n")

    for frame_id, timestamp, pose in zip(
        trajectory.frame_ids, trajectory.timestamps, trajectory.poses_c2w, strict=True
    ):
        values = (timestamp, *pose[:3, :4].reshape(-1))
        row = str(int(frame_id)) + "," + ",".join(f"{value:.17g}" for value in values)
        stream.write(row + "\n")


def write_trajectory_csv(path: Path, trajectory: TrajectoryResult) -> None:
    """Write a new 14-column CSV without replacing an existing file."""
    trajectory.validate()

    with Path(path).open("x", encoding="utf-8") as stream:
        _write_csv(stream, trajectory)


def read_trajectory_csv(path: Path, *, allow_missing: bool = False) -> TrajectoryResult:
    """Read the final CSV without sorting, repairing or filtering its rows."""
    ids, timestamps, poses = [], [], []

    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            fields = line.split(",")

            if len(fields) != 14:
                raise ValueError(f"Expected 14 CSV fields at {path}:{line_number}")

            try:
                frame_id = int(fields[0])
                values = np.asarray([float(value) for value in fields[1:]], dtype=np.float64)
            except ValueError as error:
                raise ValueError(f"Invalid CSV value at {path}:{line_number}") from error

            if frame_id < 0 or frame_id > np.iinfo(np.int64).max:
                raise ValueError("Frame IDs must be nonempty, increasing nonnegative int64 values")

            pose = np.eye(4)
            pose[:3] = values[1:].reshape(3, 4)
            if np.isnan(values[1:]).all():
                pose[:] = np.nan

            ids.append(frame_id)
            timestamps.append(values[0])
            poses.append(pose)

    result = TrajectoryResult(
        np.asarray(ids, dtype=np.int64),
        np.asarray(timestamps, dtype=np.float64),
        np.asarray(poses, dtype=np.float64),
        allow_missing=allow_missing,
    )
    result.validate()

    return result


def run_artifact(root: Path, relative: str) -> Path:
    """Resolve a bundle member without allowing symlinks to escape its root."""
    root = Path(root)
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Run artifact points outside --run: {path}")
    return path


def read_run_summary(path: Path, *, decoded: Mapping[str, Any] | None = None) -> RunSummary:
    """Validate a completion marker, reusing its decoded value when available."""
    if decoded is None:
        decoded = json.loads(Path(path).read_text(encoding="utf-8"))

    summary = RunSummary(**decoded)

    summary.validate()
    return summary


def _validate_keyframe_ids(ids: np.ndarray) -> None:
    if (
        ids.dtype != np.dtype(np.int64)
        or ids.ndim != 1
        or not len(ids)
        or np.any(ids < 0)
        or np.any(ids[1:] <= ids[:-1])
    ):
        raise ValueError("Keyframe IDs must be increasing nonnegative int64 values")


def load_keyframe_ids(root: Path) -> np.ndarray:
    """Read only canonical ordered int64 IDs; never open geometry or rasters."""
    path = run_artifact(root, "keyframes/frame_ids.npy")

    try:
        ids = np.load(path, allow_pickle=False)
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as error:
        raise ValueError(f"Invalid keyframe IDs at {path}: {error}") from error

    if not isinstance(ids, np.ndarray):
        ids.close()
        raise ValueError(f"Expected a single keyframe NPY array: {path}")

    _validate_keyframe_ids(ids)

    return ids


def load_keyframes(root: Path) -> KeyframeResult:
    """Map strict final arrays readonly and validate one raster at a time."""
    expected_dtypes = {
        "frame_ids": np.int64,
        "sim3": np.float64,
        "intrinsics": np.float64,
        "rgb": np.uint8,
        "depth": np.float32,
        "confidence": np.float16,
    }
    channels = {}

    for name, expected_dtype in expected_dtypes.items():
        path = run_artifact(root, f"keyframes/{name}.npy")
        values = np.load(path, mmap_mode="r", allow_pickle=False)

        if not isinstance(values, np.ndarray):
            values.close()
            raise ValueError(f"Expected a single NPY array: {path}")

        if values.dtype != np.dtype(expected_dtype):
            raise ValueError(
                f"Keyframe {name} must have dtype {np.dtype(expected_dtype).name}"
            )

        channels[name] = values

    keyframes = KeyframeResult(**channels)
    ids = keyframes.frame_ids
    _validate_keyframe_ids(ids)

    depth_shape = keyframes.depth.shape

    if (
        len(depth_shape) != 3
        or depth_shape[0] != len(ids)
        or min(depth_shape[1:]) <= 0
        or keyframes.sim3.shape != (len(ids), 4, 4)
        or keyframes.intrinsics.shape != (len(ids), 3, 3)
        or keyframes.confidence.shape != depth_shape
        or keyframes.rgb.shape != (*depth_shape, 3)
    ):
        raise ValueError("Keyframe geometry and RGB populations or rasters differ")

    # Validate each mapped raster independently to bound temporary allocations.
    for slot in range(len(ids)):
        batch = {
            name: values[slot:slot + 1]
            for name, values in channels.items()
        }
        KeyframeResult(**batch).validate()
        if abs(np.linalg.det(keyframes.intrinsics[slot])) <= np.finfo(float).eps:
            raise ValueError("Keyframe intrinsics must be invertible")

    return keyframes


def publish_results(
    root: Path,
    effective_config: Mapping[str, Any],
    trajectory: TrajectoryResult,
    keyframes: KeyframeResult,
    summary: RunSummary,
    *,
    reference: TrajectoryResult | None = None,
) -> Path:
    """Publish final files, then run.json; roll back only this writer's files.

    ``effective_config`` is the resolved configuration's JSON-mode model dump.
    Exclusive file creation protects existing files if another writer races.
    """
    root = validate_output_directory(root)

    trajectory.validate()
    keyframes.validate()

    summary.validate()

    if trajectory.allow_missing or not set(keyframes.frame_ids) <= set(trajectory.frame_ids):
        raise ValueError("Final trajectory must cover every keyframe without missing poses")

    if (
        summary.raw_frames != len(trajectory.frame_ids)
        or summary.anchors != len(keyframes.frame_ids)
    ):
        raise ValueError("Run counts differ from final result populations")

    if reference is not None:
        reference.validate()
        if not np.array_equal(reference.frame_ids, trajectory.frame_ids) or not np.array_equal(
            reference.timestamps, trajectory.timestamps
        ):
            raise ValueError("Reference must use the exported trajectory IDs and timestamps")

    config_text = yaml.safe_dump(dict(effective_config), sort_keys=False)
    summary_text = json.dumps(asdict(summary), indent=2, allow_nan=False) + "\n"

    created_files: list[Path] = []
    created_dirs: list[Path] = []

    def create_file(path: Path, *, binary: bool = False):
        options = {} if binary else {"encoding": "utf-8"}
        stream = path.open("xb" if binary else "x", **options)
        created_files.append(path)
        return stream

    try:
        if not root.exists():
            root.mkdir(parents=True)
            created_dirs.append(root)

        keyframe_dir = root / "keyframes"
        keyframe_dir.mkdir()
        created_dirs.append(keyframe_dir)

        with create_file(root / "config.yaml") as stream:
            stream.write(config_text)

        with create_file(root / "trajectory.csv") as stream:
            _write_csv(stream, trajectory)

        if reference is not None:
            with create_file(root / "reference.csv") as stream:
                _write_csv(stream, reference)

        for name, dtype in (
            ("frame_ids", np.int64),
            ("sim3", np.float64),
            ("intrinsics", np.float64),
            ("rgb", np.uint8),
            ("depth", np.float32),
            ("confidence", np.float16),
        ):
            with create_file(keyframe_dir / f"{name}.npy", binary=True) as stream:
                np.save(
                    stream,
                    np.asarray(getattr(keyframes, name), dtype=dtype),
                    allow_pickle=False,
                )

        with create_file(root / "run.json") as stream:
            stream.write(summary_text)
    except BaseException:
        for path in reversed(created_files):
            try:
                path.unlink()
            except FileNotFoundError:
                pass

        for path in reversed(created_dirs):
            try:
                path.rmdir()
            except OSError:
                pass
        raise

    return root


@dataclass(frozen=True)
class RunSummary:
    """Minimal completed-run counts and wall-time throughput."""

    raw_frames: int
    anchors: int
    tracking_seconds: float
    tracking_fps: float
    elapsed_seconds: float
    mode: str = "run"

    def validate(self) -> None:
        if self.mode not in ("run", "record", "profile"):
            raise ValueError("Run mode must be run, record or profile")

        for count in (self.raw_frames, self.anchors):
            if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
                raise ValueError("Run counts must be positive integers")

        values = (self.tracking_seconds, self.tracking_fps, self.elapsed_seconds)

        if not all(np.isfinite(value) and value > 0 for value in values):
            raise ValueError("Run durations and tracking FPS must be finite and positive")

        if self.elapsed_seconds < self.tracking_seconds:
            raise ValueError("Run elapsed time cannot be shorter than tracking")

        if not np.isclose(self.tracking_fps, self.raw_frames / self.tracking_seconds):
            raise ValueError("Tracking FPS differs from frame count divided by tracking time")


def _publish_recording_stage(stage: Path, root: Path) -> None:
    """Atomically publish an owned directory while preserving existing contents."""
    validate_output_directory(root)
    removed_empty_root = root.exists()
    root_mode = None
    if removed_empty_root:
        root_mode = stat.S_IMODE(root.stat().st_mode)
        stage.chmod(root_mode)
        root.rmdir()

    try:
        # A directory rename refuses a nonempty destination or a file/symlink.
        # Rechecking immediately above also rejects a raced nonempty output.
        os.rename(stage, root)
    except BaseException:
        if removed_empty_root:
            try:
                root.mkdir()
            except FileExistsError:
                pass
            else:
                root.chmod(root_mode)
        raise


def _move_canonical_results(canonical: Path, stage: Path) -> None:
    """Place completed-run evidence last in the publishable directory."""
    for artifact in canonical.iterdir():
        if artifact.name != "run.json":
            artifact.rename(stage / artifact.name)

    (canonical / "run.json").rename(stage / "run.json")

    canonical.rmdir()
