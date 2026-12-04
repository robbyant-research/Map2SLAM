"""Evaluate a canonical Map2SLAM dense map against a metric reference cloud."""

from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .alignment import (
    AlignmentMoments,
    align_camera_centers,
    load_valid_mask,
    transform_points,
    unproject_depth,
)
from .metrics import (
    DEFAULT_THRESHOLDS_M,
    distance_statistics,
    summarize_metrics,
    validate_thresholds,
)
from .storage import (
    ExactNearestIndex,
    VoxelFusion,
    iter_chunks,
    iter_point_blocks,
    nearest_neighbors,
)


def _icp_state(source, reference, transform, index, prefix, cutoff, block_points):
    distances, matches = nearest_neighbors(
        source,
        reference,
        prefix,
        source_transform=transform,
        index=index,
        distance_upper_bound=cutoff,
        block_points=block_points,
    )

    moments = AlignmentMoments()
    squared_error = 0.0
    for start, chunk in iter_chunks(source, block_points):
        stop = start + len(chunk)
        local = distances[start:stop]
        valid = np.isfinite(local)
        inlier_distances = local[valid]
        squared_error += np.dot(inlier_distances, inlier_distances)
        aligned = transform_points(chunk[valid], transform)
        moments.add(aligned, matches[start:stop][valid])

    fitness = moments.count / len(source)
    rmse = float(np.sqrt(squared_error / moments.count)) if moments.count else None
    return moments, fitness, rmse


def rigid_icp(
    source,
    reference,
    scratch_dir,
    *,
    max_distance_m=0.5,
    max_iterations=20,
    tolerance=1e-6,
    block_points=250_000,
    index=None,
):
    """Fit a rigid point-to-point correction. History describes each updated pose.

    Fitness is the inlier fraction of the whole source. Inlier RMSE is in meters
    and is null when no correspondences meet the cutoff.
    """
    if not len(source):
        raise ValueError("ICP needs a nonempty source")
    if not np.isfinite(max_distance_m) or max_distance_m <= 0:
        raise ValueError("ICP correspondence distance must be finite and positive")
    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, (int, np.integer))
        or max_iterations < 0
    ):
        raise ValueError("ICP iteration limit must be a nonnegative integer")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("ICP tolerance must be finite and nonnegative")

    transform = np.eye(4)
    history = []
    if max_iterations == 0:
        return transform, history
    if index is None:
        index = ExactNearestIndex(reference, block_points=block_points)
    Path(scratch_dir).mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=scratch_dir) as folder:
        prefix = Path(folder) / "correspondences"
        moments, fitness, rmse = _icp_state(
            source, reference, transform, index, prefix, max_distance_m, block_points
        )
        for iteration in range(1, max_iterations + 1):
            previous_fitness = fitness
            previous_rmse = rmse
            if moments.count >= 3:
                update = moments.matrix(similarity=False, allow_degenerate_rigid=True)
                transform = update @ transform
                moments, fitness, rmse = _icp_state(
                    source, reference, transform, index, prefix, max_distance_m, block_points
                )
            history.append({
                "iteration": iteration,
                "correspondences": moments.count,
                "fitness": fitness,
                "rmse_m": rmse,
            })

            if moments.count < 3:
                break
            fitness_change = abs(previous_fitness - fitness)
            rmse_change = abs(previous_rmse - rmse)
            if fitness_change < tolerance and rmse_change < tolerance:
                break

    return transform, history


def _direction_metrics(source, target, prefix, thresholds, block_points, **search):
    distances, _ = nearest_neighbors(
        source, target, prefix, block_points=block_points, **search
    )
    return distance_statistics(distances, block_points, thresholds)


def _map_metrics(
    prediction, reference, transform, reference_index, scratch, thresholds, block_points
):
    with TemporaryDirectory(dir=scratch) as folder:
        prefix = Path(folder) / "neighbors"
        accuracy, precision = _direction_metrics(
            prediction, reference, prefix, thresholds, block_points,
            source_transform=transform, index=reference_index,
        )
        completeness, recall = _direction_metrics(
            reference, prediction, prefix, thresholds, block_points,
            target_transform=transform,
        )

    return summarize_metrics(accuracy, completeness, precision, recall)


def _fuse_prediction(
    keyframes, alignment, scratch, voxel_size_m, block_points, depth_filters, valid_masks_dir,
):
    raw_count = 0
    with closing(VoxelFusion(scratch / "prediction.db", voxel_size_m, block_points)) as fusion:
        for slot, pose in enumerate(keyframes.sim3):
            depth = keyframes.depth[slot]
            mask = None
            if valid_masks_dir is not None:
                path = valid_masks_dir / f"{keyframes.frame_ids[slot]:06d}.png"
                mask = load_valid_mask(path, depth.shape)
            world = unproject_depth(
                depth,
                keyframes.intrinsics[slot],
                pose,
                confidence=keyframes.confidence[slot],
                valid_mask=mask,
                **depth_filters,
            )
            raw_count += len(world)
            fusion.add(transform_points(world, alignment))
        prediction = fusion.finish(scratch / "prediction.npy")

    return prediction, raw_count


def _fuse_reference(path, scratch, voxel_size_m, block_points):
    raw_count = 0
    with closing(VoxelFusion(scratch / "reference.db", voxel_size_m, block_points)) as fusion:
        for chunk in iter_point_blocks(path, block_points):
            fusion.add(chunk)
            raw_count += len(chunk)
        reference = fusion.finish(scratch / "reference.npy")

    return reference, raw_count


def evaluate_pointcloud(
    run_dir,
    gt_cloud_path,
    *,
    output_dir=None,
    reference_trajectory_path=None,
    valid_masks_dir=None,
    voxel_size_m=0.1,
    thresholds_m=DEFAULT_THRESHOLDS_M,
    icp_max_distance_m=0.5,
    icp_max_iterations=20,
    block_points=250_000,
    min_depth=1e-4,
    max_depth=None,
    min_confidence=None,
    skip_before_icp_metrics=False,
):
    """Align keyframe centers, fuse both clouds, refine rigidly and score in meters.

    A valid_masks directory beside the reference cloud supplies per-keyframe masks
    by default. Final bidirectional nearest-neighbor distances are unbounded.
    Pass an empty or nonexistent output directory to also write metrics.json.
    """
    from map2slam.io.run import (
        load_keyframes,
        read_trajectory_csv,
        run_artifact,
        validate_output_directory,
    )

    started = perf_counter()
    thresholds = validate_thresholds(thresholds_m)
    run_dir = Path(run_dir)
    if valid_masks_dir is None:
        sibling = Path(gt_cloud_path).parent / "valid_masks"
        if sibling.is_dir():
            valid_masks_dir = sibling
    else:
        valid_masks_dir = Path(valid_masks_dir).expanduser()
        if not valid_masks_dir.is_dir():
            raise ValueError(f"Valid mask directory does not exist: {valid_masks_dir}")
    if output_dir is not None:
        output_dir = validate_output_directory(output_dir)
    if reference_trajectory_path is None:
        reference_trajectory_path = run_artifact(run_dir, "reference.csv")
    depth_filters = {
        "min_depth": float(min_depth),
        "max_depth": None if max_depth is None else float(max_depth),
        "min_confidence": None if min_confidence is None else float(min_confidence),
    }

    keyframes = load_keyframes(run_dir)
    trajectory = read_trajectory_csv(reference_trajectory_path, allow_missing=True)
    alignment, alignment_summary = align_camera_centers(
        keyframes.frame_ids, keyframes.sim3, trajectory
    )

    with TemporaryDirectory() as folder:
        scratch = Path(folder)
        prediction, raw_prediction = _fuse_prediction(
            keyframes, alignment, scratch, voxel_size_m, block_points, depth_filters, valid_masks_dir,
        )
        reference, raw_reference = _fuse_reference(
            gt_cloud_path, scratch, voxel_size_m, block_points
        )
        reference_index = ExactNearestIndex(reference, block_points=block_points)

        before = None
        if not skip_before_icp_metrics:
            before = _map_metrics(
                prediction, reference, None, reference_index, scratch, thresholds, block_points
            )
        correction, history = rigid_icp(
            prediction,
            reference,
            scratch,
            max_distance_m=icp_max_distance_m,
            max_iterations=icp_max_iterations,
            block_points=block_points,
            index=reference_index,
        )
        final = _map_metrics(
            prediction, reference, correction, reference_index, scratch, thresholds, block_points
        )
        counts = {
            "keyframes": len(keyframes.frame_ids),
            "prediction_points": raw_prediction,
            "prediction_voxels": len(prediction),
            "reference_points": raw_reference,
            "reference_voxels": len(reference),
        }
        del reference_index, reference, prediction

    flat = final.pop("flat")
    report = {
        "protocol": {
            "alignment": "camera_center_sim3",
            "refinement": "rigid_point_to_point_icp",
            "voxel_size_m": float(voxel_size_m),
            "valid_masks_used": valid_masks_dir is not None,
            "voxel_origin_m": [0.0, 0.0, 0.0],
            "thresholds_m": list(thresholds),
            "icp_max_distance_m": float(icp_max_distance_m),
            "icp_max_iterations": int(icp_max_iterations),
            "icp_tolerance": 1e-6,
            "block_points": int(block_points),
            "skip_before_icp_metrics": bool(skip_before_icp_metrics),
            **depth_filters,
        },
        "counts": counts,
        "alignment": alignment_summary,
        "icp": {
            "transform": correction.tolist(),
            "iterations": len(history),
            "history": history,
        },
        "before_icp": before,
        "metrics_flat": flat,
        **final,
        "elapsed_seconds": perf_counter() - started,
    }
    if output_dir is not None:
        payload = json.dumps(report, indent=2, allow_nan=False)
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / "metrics.json"
        stream = report_path.open("x", encoding="utf-8")
        try:
            with stream:
                stream.write(payload + "\n")
        except OSError:
            report_path.unlink(missing_ok=True)
            raise

    return report
