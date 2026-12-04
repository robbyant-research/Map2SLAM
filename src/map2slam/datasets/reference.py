"""Trajectory parsing and pose conversion shared by the VBR loader.

This module reads text trajectory files and converts rigid transforms; image
preprocessing remains in :mod:`map2slam.datasets.images`.
"""

from __future__ import annotations
from map2slam.scene.trajectory import TrajectoryResult

import numpy as np

from pathlib import Path
from typing import List, Tuple
from scipy.spatial.transform import Rotation


def parse_tum_trajectory(path: Path) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Parse a TUM-format trajectory into ``(timestamps, C2W matrices)``.

    File format, one pose per non-comment line::

        timestamp tx ty tz qx qy qz qw

    with a scalar-last (XYZW) quaternion. ``#``-prefixed lines are skipped.
    Used by VBR for its aligned reference poses. The returned poses are C2W
    (``t`` = camera position in world, ``q`` = camera orientation in world);
    callers invert to w2c.

    Args:
        path: Path to the trajectory text file.

    Returns:
        ``(ts, poses)`` — ``ts`` is float64 ``[N]``; ``poses`` is a list of
        ``N`` float64 ``4x4`` C2W matrices, index-aligned with ``ts``.
    """
    timestamps: List[float] = []
    poses: List[np.ndarray] = []

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            vals = line.split()
            if len(vals) < 8:
                continue

            timestamps.append(float(vals[0]))
            tx, ty, tz = (float(v) for v in vals[1:4])
            qx, qy, qz, qw = (float(v) for v in vals[4:8])

            c2w = np.eye(4, dtype=np.float64)
            c2w[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            c2w[:3, 3] = (tx, ty, tz)
            poses.append(c2w)

    return np.asarray(timestamps, dtype=np.float64), poses


def invert_c2w_to_w2c(c2w: np.ndarray) -> np.ndarray:
    """Invert a ``4x4`` C2W transform to w2c (rotation-transpose closed form).

    Cheaper and more numerically stable than ``np.linalg.inv`` for a rigid
    transform: ``R_w2c = R_c2w^T``, ``t_w2c = -R_c2w^T @ t_c2w``.
    """
    R = c2w[:3, :3]
    t = c2w[:3, 3]

    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = R.T
    w2c[:3, 3] = -R.T @ t

    return w2c


def build_reference_result(
    cfg, dataset, trajectory: TrajectoryResult,
) -> TrajectoryResult | None:
    """Load evaluation-only poses for exactly the exported physical frames."""
    if cfg.dataset.kind in ("folder", "video"):
        return None

    trajectory.validate()
    from map2slam.datasets.loader import get_loader

    loader = get_loader(cfg.dataset.kind)
    truth = loader.load_reference(cfg.dataset, captured=dataset)
    if truth is None:
        return None

    truth = np.asarray(truth, dtype=np.float64)
    ids = np.asarray(trajectory.frame_ids)

    if truth.shape != (len(dataset), 4, 4) or np.any(ids >= len(truth)):
        raise ValueError("Reference population differs from captured inputs")

    selected = truth[ids]
    valid = np.isfinite(selected).all(axis=(1, 2))
    missing = np.isnan(selected).all(axis=(1, 2))

    if not np.all(valid | missing):
        raise ValueError("Reference poses must be entirely finite or entirely NaN")

    poses = np.full(selected.shape, np.nan, dtype=np.float64)
    poses[valid] = np.linalg.inv(selected[valid])

    result = TrajectoryResult(
        trajectory.frame_ids,
        trajectory.timestamps,
        poses,
        allow_missing=True,
    )

    result.validate()
    return result
