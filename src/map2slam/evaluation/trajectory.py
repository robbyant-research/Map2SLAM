from __future__ import annotations

import numpy as np

from importlib.metadata import version
from types import SimpleNamespace
from map2slam.io.run import read_trajectory_csv
from map2slam.scene.trajectory import validate_c2w
from pathlib import Path


def _physical_ids(frame_ids, count, input_count):
    if frame_ids is None:
        if count != input_count:
            raise ValueError("Partial poses require explicit physical frame IDs")

        return np.arange(input_count, dtype=np.int64)

    raw = np.asarray(frame_ids)
    if raw.shape != (count,) or not np.issubdtype(raw.dtype, np.number):
        raise ValueError("Pose-to-frame identity mismatch")

    if not np.isfinite(raw).all() or np.any(raw != np.floor(raw)):
        raise ValueError("Physical frame IDs must be finite integers")

    if np.any(raw < 0) or np.any(raw >= input_count):
        raise ValueError("Physical frame IDs are outside the input population")

    ids = raw.astype(np.int64)
    if np.any(np.diff(ids) <= 0):
        raise ValueError("Physical frame IDs must be unique and increasing")

    return ids


def _evo():
    try:
        from evo.core import geometry, metrics, trajectory
    except ImportError as error:
        raise ImportError(
            'Install evaluation dependencies: pip install -e ".[eval]"'
        ) from error

    return geometry, metrics, trajectory


def align_points(source, target):
    """Return scale, rotation, translation for one global evo Sim(3) fit."""
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)

    if (
        source.shape != target.shape
        or source.ndim != 2
        or source.shape[1:] != (3,)
        or len(source) < 3
    ):
        raise ValueError("Sim(3) requires matching Nx3 arrays with at least three points")

    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("Sim(3) points must be finite")

    geometry, _, _ = _evo()
    try:
        rotation, translation, scale = geometry.umeyama_alignment(
            source.T,
            target.T,
            with_scale=True,
        )
    except geometry.GeometryException as error:
        raise ValueError(str(error)) from error

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Sim(3) alignment has non-positive or non-finite scale")

    return float(scale), rotation, translation


def position_ape(aligned_centers, reference_centers):
    """Compute evo translation APE statistics without requiring orientations."""
    _, metrics, _ = _evo()
    aligned_centers = np.asarray(aligned_centers)
    reference_centers = np.asarray(reference_centers)

    if (
        aligned_centers.shape != reference_centers.shape
        or aligned_centers.ndim != 2
        or aligned_centers.shape[1:] != (3,)
        or not len(aligned_centers)
        or not np.isfinite(aligned_centers).all()
        or not np.isfinite(reference_centers).all()
    ):
        raise ValueError("APE requires finite matching nonempty Nx3 positions")

    # Translation APE consumes positions and pose count.
    ape = metrics.APE(metrics.PoseRelation.translation_part)
    reference = SimpleNamespace(
        positions_xyz=reference_centers,
        num_poses=len(reference_centers),
    )
    aligned = SimpleNamespace(
        positions_xyz=aligned_centers,
        num_poses=len(aligned_centers),
    )

    ape.process_data((reference, aligned))

    return {key: float(value) for key, value in ape.get_all_statistics().items()}


def evaluation_protocol(*, keyframes_only=False):
    return {
        "protocol": "keyframes" if keyframes_only else "whole_sequence",
        "alignment_type": (
            "whole_keyframe_umeyama_sim3"
            if keyframes_only
            else "whole_sequence_umeyama_sim3"
        ),
        "rpe_pair_population": (
            "adjacent_keyframes" if keyframes_only else "adjacent_selected"
        ),
    }


def evaluate_trajectory(
    reference,
    estimate,
    frame_ids=None,
    *,
    keyframes_only=False,
):
    """Evaluate matched C2W poses with a single global scale-correcting fit.

    Reference rows define the full input population, including missing GT rows.
    Complete NaN reference poses are excluded automatically; malformed references
    and predictions are rejected. Sparse estimates need physical IDs; no
    interpolation, deduplication or pose repair is performed.
    RPE uses the same aligned poses as ATE and every adjacent matched pose pair
    with evo delta=1 frames, including pairs spanning physical frame-ID gaps.
    """
    _, metrics, trajectory = _evo()
    protocol = evaluation_protocol(keyframes_only=keyframes_only)
    if keyframes_only and frame_ids is None:
        raise ValueError("Keyframe evaluation requires explicit physical frame IDs")

    reference = np.asarray(reference, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)

    if reference.ndim != 3 or reference.shape[1:] != (4, 4) or not len(reference):
        raise ValueError("Reference must be a nonempty Nx4x4 C2W array")

    if estimate.ndim != 3 or estimate.shape[1:] != (4, 4):
        raise ValueError("Estimate must be an Nx4x4 C2W array")

    ids = _physical_ids(frame_ids, len(estimate), len(reference))
    valid_gt = np.isfinite(reference).all(axis=(1, 2))
    if not valid_gt.all() and not np.isnan(reference[~valid_gt]).all():
        raise ValueError("Missing GT must consist of complete NaN poses")

    validate_c2w(reference[valid_gt], "Reference")

    if not np.isfinite(estimate).all():
        raise ValueError("Non-finite estimate; predictions are never filtered")

    validate_c2w(estimate, "Estimate")

    centers = estimate[:, :3, 3]

    matched = valid_gt[ids]
    evaluated_ids = ids[matched]
    x = centers[matched]
    gt = reference[evaluated_ids]
    adjacent_pairs = max(0, len(evaluated_ids) - 1)

    result = {
        **protocol,
        "status": "unavailable",
        "input_frames": len(reference),
        "poses_out": len(estimate),
        "pose_coverage": len(estimate) / len(reference),
        "ground_truth_valid_frames": int(valid_gt.sum()),
        "frames": len(evaluated_ids),
        "adjacent_pairs": adjacent_pairs,
        "ate_rmse_m": None,
        "rpe_translation_rmse_m": None,
        "rpe_rotation_rmse_deg": None,
        "alignment": None,
        "evaluator": {
            "library": "evo",
            "version": version("evo"),
        },
    }
    if keyframes_only:
        result["keyframes"] = len(ids)

    if len(x) < 3:
        result["metric_note"] = "Insufficient matched poses for Sim(3) alignment (minimum three)"
        return result

    try:
        scale, rotation, translation = align_points(x, gt[:, :3, 3])
    except ValueError as error:
        result["metric_note"] = f"Sim(3) alignment unavailable: {error}"
        return result

    aligned_centers = scale * (x @ rotation.T) + translation
    ate_statistics = position_ape(aligned_centers, gt[:, :3, 3])
    result["ate_rmse_m"] = ate_statistics["rmse"]
    result["status"] = "valid"
    result["alignment"] = {
        "scale": scale,
        "rotation": rotation.tolist(),
        "translation": translation.tolist(),
    }

    aligned = estimate[matched].copy()
    aligned[:, :3, :3] = rotation @ aligned[:, :3, :3]
    aligned[:, :3, 3] = aligned_centers
    paths = (
        trajectory.PosePath3D(poses_se3=gt),
        trajectory.PosePath3D(poses_se3=aligned),
    )

    for relation, key in (
        (metrics.PoseRelation.translation_part, "rpe_translation_rmse_m"),
        (metrics.PoseRelation.rotation_angle_deg, "rpe_rotation_rmse_deg"),
    ):
        rpe = metrics.RPE(
            relation,
            delta=1,
            delta_unit=metrics.Unit.frames,
            all_pairs=True,
        )
        rpe.process_data(paths)
        # evo delta=1 pairs adjacent matched rows, including physical-ID gaps.
        if not np.array_equal(rpe.delta_ids, np.arange(1, len(x))):
            raise RuntimeError("Unexpected evo RPE pair ordering")

        result[key] = float(rpe.get_statistic(metrics.StatisticsType.rmse))

    return result


def file_identity(path):
    path = Path(path)

    return {"path": str(path.resolve()), "bytes": path.stat().st_size}


def _selected_rows(estimate_ids, frame_ids):
    """Require a nonempty ordered integer subset, without sorting or guessing."""
    selected = np.asarray(frame_ids)

    if (
        selected.ndim != 1
        or not len(selected)
        or not np.issubdtype(selected.dtype, np.integer)
        or np.any(selected < 0)
        or np.any(selected[1:] <= selected[:-1])
    ):
        raise ValueError("Selected frame IDs must be nonempty, increasing integers")

    rows = np.searchsorted(estimate_ids, selected)
    if np.any(rows >= len(estimate_ids)) or not np.array_equal(
        estimate_ids[rows], selected
    ):
        raise ValueError("Selected frame IDs are absent from the estimated trajectory")

    return rows


def evaluate_files(reference, estimate, *, frame_ids=None):
    """Evaluate CSVs; optional IDs select a fixed keyframe set for ablations.

    Every estimate row is validated before selection. References retain the full
    physical population and complete NaN poses for missing ground truth.
    """
    reference = Path(reference)
    estimate = Path(estimate)

    estimated = read_trajectory_csv(estimate)
    truth = read_trajectory_csv(reference, allow_missing=True)
    ids = estimated.frame_ids
    reference_ids = truth.frame_ids
    gt = truth.poses_c2w

    if not np.array_equal(reference_ids, np.arange(len(gt))):
        raise ValueError(
            "Reference CSV must retain the full physical population starting at frame 0"
        )

    if ids[-1] >= len(reference_ids):
        raise ValueError("Estimate frame IDs exceed the reference population")

    if not np.array_equal(truth.timestamps[ids], estimated.timestamps):
        raise ValueError("Reference and estimate timestamps differ at estimated frame IDs")

    selected_ids = ids
    selected_poses = estimated.poses_c2w
    if frame_ids is None:
        if not np.array_equal(reference_ids, ids):
            raise ValueError("Reference and estimate frame ID populations differ")
    else:
        rows = _selected_rows(ids, frame_ids)
        selected_ids = ids[rows]
        selected_poses = estimated.poses_c2w[rows]

    result = evaluate_trajectory(
        gt, selected_poses, selected_ids, keyframes_only=frame_ids is not None
    )

    # Coverage describes all exported predictions, even when metrics use a subset.
    result["poses_out"] = len(ids)
    result["pose_coverage"] = len(ids) / len(reference_ids)
    result["input_files"] = {
        "reference": file_identity(reference),
        "estimate": file_identity(estimate),
    }

    return result
