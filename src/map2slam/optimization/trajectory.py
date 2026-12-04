"""Recover final all-frame poses by interpolating causal-to-final Sim(3)."""
from __future__ import annotations

import numpy as np

from map2slam.optimization.bindings import (
    _canonical_similarity,
    _gtsam_similarity,
    require_gtsam_bindings,
)
from map2slam.optimization.dense.observations import DenseAnchorResult
from map2slam.scene.geometry import CanonicalSimilarity3 as Sim3
from map2slam.scene.trajectory import (
    KeyframeResult,
    OnlineTrajectoryResult,
    TrajectoryResult,
)


def complete_trajectory(
    run: OnlineTrajectoryResult,
    dense: DenseAnchorResult | None = None,
) -> TrajectoryResult:
    """Interpolate total corrections; recording retains its separate history.

    Optimized iPGO scales accompany the final keyframe rotations and translations.
    Dense, when enabled, replaces those poses but does not redefine their scales.
    Timestamp-linear Sim(3) interpolation acts on the stable causal trajectory.
    Outside the keyframe span, retain the nearest endpoint correction.
    """
    anchor_poses = run.anchor_poses_c2w
    if dense is not None:
        if run.anchor_ids != dense.anchor_ids:
            raise ValueError('completion and dense anchor identities differ')

        from map2slam.optimization.dense.observations import completed_dense_jobs

        completed_dense_jobs(run.dense, run.final_graph)
        anchor_poses = np.stack([
            Sim3.from_matrix(matrix).transform_pose(np.eye(4))
            for matrix in dense.sim3
        ])

    frames = np.asarray(run.frame_ids, dtype=np.int64)
    slots = np.searchsorted(frames, run.anchor_ids)
    causal = run.causal_poses_c2w
    times = run.timestamps
    gtsam, _native, _identity = require_gtsam_bindings()
    corrections = []
    for slot, pose, scale in zip(slots, anchor_poses, run.anchor_scales, strict=True):
        base = causal[slot]
        rotation = pose[:3, :3] @ base[:3, :3].T
        translation = pose[:3, 3] - scale * rotation @ base[:3, 3]
        correction = Sim3(scale, rotation, translation)
        corrections.append(_gtsam_similarity(correction, gtsam))

    completed = np.empty_like(causal)
    first, last = int(slots[0]), int(slots[-1])
    left_endpoint = _canonical_similarity(corrections[0])
    for slot in range(first):
        completed[slot] = left_endpoint.transform_pose(causal[slot])

    for index in range(len(slots) - 1):
        left, right = map(int, slots[index:index + 2])
        delta = corrections[index + 1].compose(corrections[index].inverse())
        tangent = gtsam.Similarity3.Logmap(delta)
        duration = times[right] - times[left]
        for slot in range(left + 1, right):
            weight = float((times[slot] - times[left]) / duration)
            increment = gtsam.Similarity3.Expmap(weight * tangent)
            correction = _canonical_similarity(increment.compose(corrections[index]))
            completed[slot] = correction.transform_pose(causal[slot])

    right_endpoint = _canonical_similarity(corrections[-1])
    for slot in range(last + 1, len(frames)):
        completed[slot] = right_endpoint.transform_pose(causal[slot])

    # Optimized keyframes are authoritative; interpolation only fills other frames.
    completed[slots] = anchor_poses
    frames.setflags(write=False)
    completed.setflags(write=False)
    result = TrajectoryResult(frames, times, completed)
    result.validate()

    return result


def _keyframe_rgb(images, depth: np.ndarray) -> np.ndarray:
    """Convert borrowed FP32 CHW inputs into one owned final RGB8 array."""
    if len(images) != len(depth):
        raise ValueError("Keyframe RGB population differs from dense anchors")

    height, width = depth.shape[1:]
    if len(images) == 0:
        raise ValueError("need at least one array to stack")

    # Preserve planar storage so each converted image copies without interleaving.
    storage = np.empty((len(images), 3, height, width), dtype=np.uint8)
    converted = storage.transpose(0, 2, 3, 1)
    for index, image in enumerate(images):
        image = np.asarray(image)

        if (
            image.dtype != np.float32
            or image.shape != (3, height, width)
            or not np.isfinite(image).all()
        ):
            raise ValueError("Keyframe RGB must be finite FP32 CHW at the dense raster")

        rgb = np.clip(image, 0.0, 1.0).transpose(1, 2, 0)
        converted[index] = np.rint(rgb * 255.0).astype(np.uint8)

    return converted


def _online_keyframes(online) -> KeyframeResult:
    """Publish online Sim(3) with each anchor's original local observations."""
    observations = online.anchor_observations
    if not np.array_equal(observations["anchor_ids"], online.anchor_ids):
        raise ValueError("Online keyframes differ from the optimized anchor population")

    matrices = online.anchor_poses_c2w.copy()
    matrices[:, :3, :3] *= online.anchor_scales[:, None, None]
    depth = np.asarray(observations["anchor_depth"], dtype=np.float32)
    result = KeyframeResult(
        frame_ids=np.asarray(online.anchor_ids, dtype=np.int64),
        sim3=matrices,
        intrinsics=np.asarray(observations["anchor_intrinsics"], dtype=np.float64),
        rgb=_keyframe_rgb(observations["rgb"], depth),
        depth=depth,
        confidence=np.asarray(observations["anchor_confidence"], dtype=np.float32),
    )
    result.validate()

    return result
