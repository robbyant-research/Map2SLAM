"""Shared trajectory values and immutable completion handoffs."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from map2slam.optimization.dense.observations import CompletedDenseState


def immutable_handoff(value: Any) -> Any:
    """Freeze EOS containers, sharing already owned readonly dense arrays."""
    if isinstance(value, np.ndarray):
        result = value
        if value.flags.writeable:
            result = np.array(value, copy=True, order="C")
            result.setflags(write=False)
        return result
    if isinstance(value, Mapping):
        return MappingProxyType(
            {key: immutable_handoff(item) for key, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(immutable_handoff(item) for item in value)
    if isinstance(value, set):
        return frozenset(immutable_handoff(item) for item in value)
    return value


@dataclass(frozen=True)
class OnlineTrajectoryResult:
    """Latest loop-free frontend poses and optimized keyframes after workers join."""

    frame_ids: tuple[int, ...]
    timestamps: np.ndarray
    causal_poses_c2w: np.ndarray
    anchor_ids: tuple[int, ...]
    anchor_poses_c2w: np.ndarray
    anchor_scales: np.ndarray
    final_graph: Mapping[str, Any]
    anchor_observations: Mapping[str, Any]
    dense: CompletedDenseState | None
    summary: Mapping[str, Any]
    timing: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            object.__setattr__(self, name, immutable_handoff(getattr(self, name)))

        count = len(self.frame_ids)
        anchors = self.anchor_ids
        frames_in_order = all(
            earlier < later
            for earlier, later in zip(self.frame_ids, self.frame_ids[1:])
        )
        anchors_in_order = all(
            earlier < later
            for earlier, later in zip(anchors, anchors[1:])
        )
        if (
            not count or not frames_in_order or not anchors or not anchors_in_order
            or not set(anchors) <= set(self.frame_ids)
        ):
            raise ValueError("EOS frame and anchor identities differ")

        if (
            self.timestamps.shape != (count,)
            or self.causal_poses_c2w.shape != (count, 4, 4)
        ):
            raise ValueError("EOS causal pose population differs")
        if (
            self.anchor_poses_c2w.shape != (len(anchors), 4, 4)
            or self.anchor_scales.shape != (len(anchors),)
        ):
            raise ValueError("EOS optimized anchor population differs")

        arrays = (
            self.timestamps,
            self.causal_poses_c2w,
            self.anchor_poses_c2w,
            self.anchor_scales,
        )
        if any(not np.isfinite(value).all() for value in arrays):
            raise ValueError("EOS geometry contains nonfinite values")
        if np.any(np.diff(self.timestamps) <= 0) or np.any(self.anchor_scales <= 0):
            raise ValueError("EOS timestamps must increase and anchor scales must be positive")

        validate_c2w(self.causal_poses_c2w)
        validate_c2w(self.anchor_poses_c2w)
        if self.dense is not None and (
            self.dense.frame_ids != self.frame_ids or self.dense.anchor_ids != anchors
        ):
            raise ValueError("EOS Prefix and trajectory identities differ")


def _frame_ids(values: np.ndarray) -> np.ndarray:
    ids = np.asarray(values)
    if (
        ids.ndim != 1
        or not len(ids)
        or not np.issubdtype(ids.dtype, np.integer)
        or np.any(ids < 0)
        or np.any(ids > np.iinfo(np.int64).max)
        or np.any(ids[1:] <= ids[:-1])
    ):
        raise ValueError("Frame IDs must be nonempty, increasing nonnegative int64 values")

    return ids


def _rotations(rotations: np.ndarray, role: str | None = None) -> None:
    if not np.allclose(
        rotations.transpose(0, 2, 1) @ rotations,
        np.eye(3),
        atol=1e-5,
        rtol=0,
    ) or not np.allclose(np.linalg.det(rotations), 1, atol=1e-5, rtol=0):
        if role is not None:
            raise ValueError(f"{role} C2W rotations must be proper orthonormal rotations")
        raise ValueError("Rotations must be proper orthonormal matrices")


def validate_c2w(poses: np.ndarray, role: str | None = None) -> None:
    """Check C2W geometry; callers validate Nx4x4 shape and finiteness first."""
    if not np.allclose(poses[:, 3, :], [0, 0, 0, 1], atol=1e-6, rtol=0):
        if role is not None:
            raise ValueError(f"{role} C2W homogeneous rows are malformed")
        raise ValueError("C2W homogeneous rows must be [0, 0, 0, 1]")

    _rotations(poses[:, :3, :3], role)


@dataclass(frozen=True)
class TrajectoryResult:
    """Ordered physical-frame C2W poses; missing reference poses are full NaN."""

    frame_ids: np.ndarray
    timestamps: np.ndarray
    poses_c2w: np.ndarray
    allow_missing: bool = False

    def validate(self) -> None:
        ids = _frame_ids(self.frame_ids)
        timestamps = np.asarray(self.timestamps)
        poses = np.asarray(self.poses_c2w)

        if (
            timestamps.shape != (len(ids),)
            or not np.isfinite(timestamps).all()
            or np.any(np.diff(timestamps) <= 0)
            or poses.shape != (len(ids), 4, 4)
        ):
            raise ValueError("Trajectory timestamp or pose population differs")

        finite = np.isfinite(poses).all(axis=(1, 2))
        missing = np.isnan(poses).all(axis=(1, 2))
        if not np.all(finite | (missing & self.allow_missing)):
            raise ValueError("Only complete reference poses may be missing as NaN")

        validate_c2w(poses[finite])


@dataclass(frozen=True)
class KeyframeResult:
    """Final scaled Sim(3), cameras and local dense observations in ID order.

    RGB is uint8 [K,H,W,3]. Depth and confidence are floating [K,H,W];
    confidence retains its computation precision until final serialization.
    """

    frame_ids: np.ndarray
    sim3: np.ndarray
    intrinsics: np.ndarray
    rgb: np.ndarray
    depth: np.ndarray
    confidence: np.ndarray

    def validate(self) -> None:
        ids = _frame_ids(self.frame_ids)
        sim3 = np.asarray(self.sim3)
        cameras = np.asarray(self.intrinsics)
        rgb = np.asarray(self.rgb)
        depth = np.asarray(self.depth)
        confidence = np.asarray(self.confidence)

        if (
            sim3.shape != (len(ids), 4, 4)
            or cameras.shape != (len(ids), 3, 3)
            or depth.ndim != 3
            or depth.shape[0] != len(ids)
            or min(depth.shape[1:]) <= 0
            or confidence.shape != depth.shape
            or rgb.shape != (*depth.shape, 3)
            or rgb.dtype != np.uint8
        ):
            raise ValueError("Keyframe geometry and RGB populations or rasters differ")

        for name, array in (("sim3", sim3), ("intrinsics", cameras)):
            if not np.isfinite(array).all():
                raise ValueError(f"Keyframe {name} must be finite")

        for name, array, dtype in (
            ("depth", depth, np.float32),
            ("confidence", confidence, np.float16),
        ):
            limits = np.finfo(dtype)
            smallest = float(np.nextafter(dtype(0), dtype(1))) / 2

            if (
                not np.issubdtype(array.dtype, np.floating)
                or not np.isfinite(array).all()
                or np.any(array <= smallest)
                or np.any(array > limits.max)
            ):
                raise ValueError(
                    f"Keyframe {name} must remain finite and positive in {dtype.__name__}"
                )

        if not np.allclose(sim3[:, 3], [0, 0, 0, 1], atol=1e-9, rtol=0):
            raise ValueError("Sim(3) homogeneous rows must be [0, 0, 0, 1]")

        scales = np.cbrt(np.linalg.det(sim3[:, :3, :3]))
        if not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError("Sim(3) scales must be finite and positive")

        _rotations(sim3[:, :3, :3] / scales[:, None, None])

        if (
            np.any(cameras[:, 0, 0] <= 0)
            or np.any(cameras[:, 1, 1] <= 0)
            or not np.allclose(cameras[:, 2], [0, 0, 1], atol=1e-9, rtol=0)
        ):
            raise ValueError("Intrinsics require positive focal lengths and row [0, 0, 1]")


@dataclass(frozen=True)
class TrajectorySnapshot:
    revision: int
    frame_count: int
    anchor_ids: tuple[int, ...]
    anchor_poses_c2w: np.ndarray
    anchor_scales: np.ndarray
    selection_revision: int = 0
    evaluated_loop_detection_revision: int = 0
    evaluated_loop_owners: tuple[str, ...] = ()
    active_loop_edges: tuple[tuple[str, int, int], ...] = ()
