"""Renderer-neutral scene state reconstructed from visualization events."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from map2slam.config import VisualizationConfig
from map2slam.scene.trajectory import KeyframeResult
from map2slam.scene.trajectory import TrajectoryResult
from map2slam.scene.geometry import CanonicalSimilarity3

from map2slam.io.recording.events import (
    AnchorObservationEvent,
    AnchorPoseEvent,
    AnchorPoseRevisionEvent,
    FrameDiagnosticsEvent,
    FrameLinkEvent,
    FrameStartedEvent,
    LoopDetectionEvent,
    PgoStateEvent,
    RuntimePhaseEvent,
    VisualizationEvent,
)
from map2slam.io.recording.events import OnlinePoseState, PoseEvent


def _readonly(value: np.ndarray, dtype: np.dtype) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True, order="C")
    result.setflags(write=False)
    return result


def _progressive_order(size: int, device: torch.device) -> torch.Tensor:
    """Order a fixed sample so every power-of-two prefix spans its domain."""
    if size <= 1:
        return torch.arange(size, dtype=torch.int64, device=device)

    width = 1
    order = torch.zeros(1, dtype=torch.int64, device=device)
    while width < size:
        order = torch.cat((order * 2, order * 2 + 1))
        width *= 2

    return order[order < size]


@dataclass(frozen=True)
class Bounds3D:
    """Finite axis-aligned bounds in one explicitly named coordinate chart."""

    minimum: np.ndarray
    maximum: np.ndarray

    def __post_init__(self) -> None:
        minimum = _readonly(self.minimum, np.float64)
        maximum = _readonly(self.maximum, np.float64)

        if minimum.shape != (3,) or maximum.shape != (3,):
            raise ValueError("3D bounds must contain two 3-vectors")

        if not np.isfinite(minimum).all() or not np.isfinite(maximum).all():
            raise ValueError("3D bounds must be finite")

        if np.any(minimum > maximum):
            raise ValueError("3D bounds minimum must not exceed maximum")

        object.__setattr__(self, "minimum", minimum)
        object.__setattr__(self, "maximum", maximum)

    @property
    def corners(self) -> np.ndarray:
        return np.array(
            [
                [x, y, z]
                for x in (self.minimum[0], self.maximum[0])
                for y in (self.minimum[1], self.maximum[1])
                for z in (self.minimum[2], self.maximum[2])
            ],
            dtype=np.float64,
        )


def _point_bounds(points: np.ndarray | torch.Tensor) -> Bounds3D:
    if isinstance(points, torch.Tensor):
        extrema = torch.stack((points.amin(dim=0), points.amax(dim=0)))
        minimum, maximum = extrema.cpu().numpy()
    else:
        minimum, maximum = points.min(axis=0), points.max(axis=0)

    return Bounds3D(minimum, maximum)


@dataclass(frozen=True)
class AnchorCloud:
    """Deterministically sampled points in one immutable anchor camera chart."""

    anchor_id: int
    points: np.ndarray | torch.Tensor
    colors: np.ndarray | torch.Tensor
    local_bounds: Bounds3D | None = None

    def __post_init__(self) -> None:
        tensor_geometry = isinstance(self.points, torch.Tensor)
        points = self.points if tensor_geometry else np.asarray(self.points)
        colors = self.colors if tensor_geometry else np.asarray(self.colors)

        if points.ndim != 2 or points.shape[1:] != (3,):
            raise ValueError("anchor points must be [N,3]")

        if colors.shape != points.shape:
            raise ValueError("anchor colors must match points")

        if tensor_geometry:
            if not isinstance(colors, torch.Tensor) or colors.device != points.device:
                raise ValueError("anchor tensors must share a device")

            if not bool(torch.isfinite(points).all()):
                raise ValueError("anchor points must be finite")

            owned_points = points.detach().to(torch.float32).clone()
            owned_colors = colors.detach().to(torch.uint8).clone()
        else:
            if not np.isfinite(points).all():
                raise ValueError("anchor points must be finite")

            owned_points = _readonly(points, np.float32)
            owned_colors = _readonly(colors, np.uint8)

        bounds = self.local_bounds
        if len(owned_points):
            expected = _point_bounds(owned_points)
            if bounds is not None and (
                not np.array_equal(bounds.minimum, expected.minimum)
                or not np.array_equal(bounds.maximum, expected.maximum)
            ):
                raise ValueError("anchor local bounds must match its points")
            bounds = expected
        elif bounds is not None:
            raise ValueError("an empty anchor cloud cannot have local bounds")

        object.__setattr__(self, "anchor_id", int(self.anchor_id))
        object.__setattr__(self, "points", owned_points)
        object.__setattr__(self, "colors", owned_colors)
        object.__setattr__(self, "local_bounds", bounds)


@dataclass(frozen=True)
class GeometryAddition:
    """One immutable anchor-local point geometry, added exactly once."""

    anchor_id: int
    points: np.ndarray | torch.Tensor
    colors: np.ndarray | torch.Tensor
    local_bounds: Bounds3D
    version: int = 1

    def __post_init__(self) -> None:
        tensor_geometry = isinstance(self.points, torch.Tensor)
        points = self.points if tensor_geometry else np.asarray(self.points)
        colors = self.colors if tensor_geometry else np.asarray(self.colors)

        if points.ndim != 2 or points.shape[1:] != (3,):
            raise ValueError("renderer points must be [N,3]")

        if colors.shape != points.shape:
            raise ValueError("renderer colors must match points")

        if not len(points):
            raise ValueError("renderer geometry must contain at least one point")

        if tensor_geometry:
            if (
                not isinstance(colors, torch.Tensor)
                or points.dtype != torch.float32
                or colors.dtype != torch.uint8
                or colors.device != points.device
                or points.requires_grad
                or colors.requires_grad
            ):
                raise ValueError("renderer geometry requires detached float32/uint8 tensors")
        else:
            if points.dtype != np.float32 or colors.dtype != np.uint8:
                raise ValueError("renderer geometry must reuse sampled point/color dtypes")

            if points.flags.writeable or colors.flags.writeable:
                raise ValueError("renderer geometry must reuse immutable anchor arrays")

        expected = _point_bounds(points)

        if (
            not np.array_equal(self.local_bounds.minimum, expected.minimum)
            or not np.array_equal(self.local_bounds.maximum, expected.maximum)
        ):
            raise ValueError("renderer local bounds must match its points")

        object.__setattr__(self, "anchor_id", int(self.anchor_id))
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "colors", colors)
        object.__setattr__(self, "version", int(self.version))

    @property
    def key(self) -> str:
        return f"anchor:{self.anchor_id}"


@dataclass(frozen=True)
class TransformUpdate:
    """One absolute anchor-local to world Sim(3) transform revision."""

    anchor_id: int
    matrix: np.ndarray
    version: int
    trajectory_revision: int

    def __post_init__(self) -> None:
        matrix = _readonly(self.matrix, np.float64)

        if matrix.shape != (4, 4):
            raise ValueError("anchor transform must be [4,4]")

        CanonicalSimilarity3.from_matrix(matrix)

        object.__setattr__(self, "anchor_id", int(self.anchor_id))
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "version", int(self.version))
        object.__setattr__(self, "trajectory_revision", int(self.trajectory_revision))

    @property
    def key(self) -> str:
        return f"anchor:{self.anchor_id}"


@dataclass(frozen=True)
class ResidentGeometry:
    """Complete renderer-neutral state for one resident anchor."""

    geometry: GeometryAddition
    transform: TransformUpdate

    def __post_init__(self) -> None:
        if self.geometry.anchor_id != self.transform.anchor_id:
            raise ValueError("resident geometry and transform anchor ids must match")

    @property
    def key(self) -> str:
        return self.geometry.key


@dataclass(frozen=True)
class SceneStats:
    revision: int
    observation_events: int
    unique_anchors: int
    nonempty_anchors: int
    geometry_additions: int
    transform_updates: int
    duplicate_observations: int
    conflicting_observations: int
    reupload_attempts: int
    resident_anchors: int
    resident_points: int
    dense_panel_bytes: int
    ignored_revisions: int
    pending_loops: int
    active_loops: int


@dataclass(frozen=True)
class SceneDelta:
    """Incremental changes plus complete state after one visualization event."""

    revision: int
    geometry_additions: tuple[GeometryAddition, ...]
    transform_updates: tuple[TransformUpdate, ...]
    resident_geometries: tuple[ResidentGeometry, ...]
    world_bounds: Bounds3D | None
    trajectory_points: np.ndarray
    trajectory_poses_c2w: np.ndarray
    current_pose_c2w: np.ndarray | None
    loop_segments: np.ndarray
    frame_diagnostics: FrameDiagnosticsEvent | None
    anchor_observation: AnchorObservationEvent | None
    stats: SceneStats
    ignored_revision: bool = False


def sample_cloud(
    anchor_id: int,
    intrinsics: np.ndarray,
    rgb: np.ndarray,
    depth: np.ndarray,
    confidence: np.ndarray,
    *,
    raw_conf_threshold: float,
    point_limit: int,
    device: str | None = None,
) -> AnchorCloud:
    """Sample on one Torch device; None exposes owned NumPy geometry to callers."""
    fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
    cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError("anchor intrinsics require positive fx and fy")

    selected = torch.device(device or "cpu")
    # Own each raster once, including read-only recording arrays on CPU.
    depth_tensor = torch.tensor(depth, device=selected)
    confidence_tensor = torch.tensor(confidence, device=selected)
    rgb_tensor = torch.tensor(rgb, device=selected)

    valid = (
        torch.isfinite(depth_tensor)
        & torch.isfinite(confidence_tensor)
        & (depth_tensor > 0.0)
        & (confidence_tensor > raw_conf_threshold)
    )

    flat = torch.nonzero(valid.flatten(), as_tuple=False).flatten()

    if len(flat) > point_limit:
        # Match NumPy's endpoint-inclusive linspace followed by integer truncation.
        selection = torch.arange(point_limit, dtype=torch.float64, device=selected)
        if point_limit > 1:
            selection.mul_((len(flat) - 1) / (point_limit - 1))
            selection[-1] = len(flat) - 1

        flat = flat[selection.to(torch.int64)]

    if len(flat):
        flat = flat[_progressive_order(len(flat), selected)]

    width = depth.shape[1]
    rows = torch.div(flat, width, rounding_mode="floor").to(torch.float64)
    columns = flat.remainder(width).to(torch.float64)
    z = depth_tensor.flatten()[flat].to(torch.float64)

    points = torch.stack(
        ((columns - cx) * z / fx, (rows - cy) * z / fy, z),
        dim=1,
    )

    colors = rgb_tensor.reshape(-1, 3)[flat]

    if device is None:
        return AnchorCloud(anchor_id, points.numpy(), colors.numpy())
    return AnchorCloud(anchor_id, points, colors)


def sample_anchor_cloud(
    event: AnchorObservationEvent,
    *,
    raw_conf_threshold: float,
    point_limit: int,
    device: str | None = None,
) -> AnchorCloud:
    """Unproject one recorded observation without changing its source data."""
    return sample_cloud(
        event.anchor_id,
        event.intrinsics,
        event.rgb,
        event.depth,
        event.confidence,
        raw_conf_threshold=raw_conf_threshold,
        point_limit=point_limit,
        device=device,
    )


@dataclass(frozen=True)
class DenseScene:
    """Canonical final geometry, deliberately separate from online events."""

    resident_geometries: tuple[ResidentGeometry, ...]
    world_bounds: Bounds3D | None
    trajectory_points: np.ndarray
    trajectory_poses_c2w: np.ndarray
    anchor_count: int
    point_count: int

    @property
    def current_pose_c2w(self) -> np.ndarray:
        return self.trajectory_poses_c2w[-1]

    @property
    def loop_segments(self) -> np.ndarray:
        return np.empty((0, 2, 3), dtype=np.float32)


def build_dense_scene(
    keyframes: KeyframeResult,
    trajectory: TrajectoryResult,
    config: VisualizationConfig,
    *,
    device: str | None = None,
) -> DenseScene:
    """Use final Sim(3) and local rasters, without inventing recording events."""
    residents = []
    bounds = []
    point_count = 0
    for slot, frame_id in enumerate(keyframes.frame_ids):
        anchor_id = int(frame_id)
        cloud = sample_cloud(
            anchor_id,
            keyframes.intrinsics[slot],
            keyframes.rgb[slot],
            keyframes.depth[slot],
            keyframes.confidence[slot],
            raw_conf_threshold=config.raw_conf_threshold,
            point_limit=config.points_per_anchor,
            device=device,
        )

        if cloud.local_bounds is None:
            continue

        geometry = GeometryAddition(
            anchor_id,
            cloud.points,
            cloud.colors,
            cloud.local_bounds,
        )

        transform = TransformUpdate(anchor_id, keyframes.sim3[slot], 1, 0)

        residents.append(ResidentGeometry(geometry, transform))

        bounds.append(_world_bounds(cloud, transform.matrix))
        point_count += len(cloud.points)

    world_bounds = None
    if bounds:
        world_bounds = Bounds3D(
            np.min([item.minimum for item in bounds], axis=0),
            np.max([item.maximum for item in bounds], axis=0),
        )

    poses = _readonly(trajectory.poses_c2w, np.float64)

    return DenseScene(
        tuple(residents),
        world_bounds,
        _readonly(poses[:, :3, 3], np.float64),
        poses,
        len(keyframes.frame_ids),
        point_count,
    )


def _world_bounds(cloud: AnchorCloud, matrix: np.ndarray) -> Bounds3D:
    if cloud.local_bounds is None:
        raise ValueError("empty clouds do not have world bounds")

    transformed = CanonicalSimilarity3.from_matrix(matrix).transform_points(
        cloud.local_bounds.corners
    )
    return Bounds3D(transformed.min(axis=0), transformed.max(axis=0))


class SceneModel:
    """Apply event-ordered observations and PGO revisions to one scene state."""

    def __init__(
        self,
        config: VisualizationConfig,
        *,
        materialize_resident_geometries: bool = True,
        device: str | None = None,
    ) -> None:
        self.config = config
        self.device = device
        self._materialize_resident_geometries = bool(materialize_resident_geometries)

        self._clouds: dict[int, AnchorCloud] = {}
        # Accepted anchor observations are immutable; repeats reuse the anchor.
        self._anchor_timestamps: dict[int, float] = {}
        self._geometry_additions: dict[int, GeometryAddition] = {}
        self._transforms: dict[int, np.ndarray] = {}
        self._transform_versions: dict[int, int] = {}
        self._transform_revisions: dict[int, int] = {}
        self._resident_transforms: dict[int, TransformUpdate] = {}

        self._world_bounds_by_anchor: dict[int, Bounds3D] = {}
        self._world_bounds: Bounds3D | None = None
        self._anchor_order: list[int] = []
        self._frame_order: list[int] = []

        self._revision = -1
        self._pgo_revision = 0
        self._selection_revision = 0
        self._loop_detection_revision = 0
        self._evaluated_loop_detection_revision = 0
        self._evaluated_loop_owners: set[str] = set()
        self._detected_loops: dict[str, tuple[int, int, int]] = {}
        self._active_loop_owners: set[str] = set()

        self._ignored_revisions = 0
        self._observation_events = 0
        self._geometry_addition_count = 0
        self._transform_update_count = 0
        self._duplicate_observations = 0
        self._conflicting_observations = 0
        self._reupload_attempts = 0
        self._nonempty_anchor_count = 0
        self._resident_point_count = 0

        self._trajectory_pose_buffer = np.empty((0, 4, 4), dtype=np.float64)
        self._trajectory_point_buffer = np.empty((0, 3), dtype=np.float32)
        self._trajectory_count = 0
        self._trajectory_points = self._readonly_trajectory_view(
            self._trajectory_point_buffer
        )
        self._trajectory_poses = self._readonly_trajectory_view(
            self._trajectory_pose_buffer
        )
        self._loop_segments = _readonly(np.empty((0, 2, 3)), np.float32)
        self._trajectory_pose_by_frame: dict[int, np.ndarray] = {}

        self._frame_diagnostics: FrameDiagnosticsEvent | None = None
        self._pending_diagnostics: FrameDiagnosticsEvent | None = None
        self._latest_anchor: AnchorObservationEvent | None = None
        self._current_pose: np.ndarray | None = None
        self._pose_state = OnlinePoseState()

    @property
    def resident_geometries(self) -> tuple[ResidentGeometry, ...]:
        ordered = [
            anchor_id
            for anchor_id in self._anchor_order
            if anchor_id in self._geometry_additions
        ]
        pending = sorted(set(self._geometry_additions) - set(ordered))

        return tuple(
            ResidentGeometry(
                self._geometry_additions[anchor_id],
                self._resident_transforms[anchor_id],
            )
            for anchor_id in (*ordered, *pending)
        )

    @property
    def world_bounds(self) -> Bounds3D | None:
        return self._world_bounds

    def snapshot(self) -> SceneDelta:
        """Expose the current scene, including the empty startup state."""
        return self._delta((), (), False)

    def apply(self, event: VisualizationEvent) -> SceneDelta | None:
        additions: list[GeometryAddition] = []
        updates: list[TransformUpdate] = []
        ignored = False

        if isinstance(event, (FrameStartedEvent, RuntimePhaseEvent)):
            ignored = True
        elif isinstance(event, FrameDiagnosticsEvent):
            latest_diagnostics_id = max(
                -1,
                -1
                if self._frame_diagnostics is None
                else self._frame_diagnostics.frame_id,
                -1
                if self._pending_diagnostics is None
                else self._pending_diagnostics.frame_id,
            )
            if event.frame_id < latest_diagnostics_id:
                ignored = True
            elif event.frame_id in self._trajectory_pose_by_frame:
                self._frame_diagnostics = event
                self._pending_diagnostics = None
                self._current_pose = self._trajectory_pose_by_frame[event.frame_id]
            else:
                self._frame_diagnostics = event
                self._pending_diagnostics = event
                self._current_pose = None
        elif isinstance(event, AnchorObservationEvent):
            self._observation_events += 1
            previous_timestamp = self._anchor_timestamps.get(event.anchor_id)
            if previous_timestamp is not None:
                if previous_timestamp == event.timestamp:
                    self._duplicate_observations += 1
                else:
                    self._conflicting_observations += 1
                    self._reupload_attempts += 1
                    raise ValueError(
                        f"conflicting observation for anchor {event.anchor_id}"
                    )
            else:
                self._anchor_timestamps[event.anchor_id] = event.timestamp

                cloud = sample_anchor_cloud(
                    event,
                    raw_conf_threshold=self.config.raw_conf_threshold,
                    point_limit=self.config.points_per_anchor,
                    device=self.device,
                )

                self._clouds[event.anchor_id] = cloud
                self._nonempty_anchor_count += int(bool(len(cloud.points)))
                self._latest_anchor = event

                self._make_resident(event.anchor_id, additions, updates)
        elif isinstance(event, LoopDetectionEvent):
            if event.detection_revision <= self._loop_detection_revision:
                ignored = True
            elif event.owner in self._detected_loops:
                raise ValueError("loop detection owner is duplicated")
            else:
                self._loop_detection_revision = event.detection_revision
                self._detected_loops[event.owner] = (
                    event.first_frame_id,
                    event.second_frame_id,
                    event.detection_revision,
                )

                self._refresh_loop_segments()
        elif isinstance(
            event,
            (
                AnchorPoseEvent,
                FrameLinkEvent,
                AnchorPoseRevisionEvent,
                PgoStateEvent,
            ),
        ):
            if event.revision <= self._revision:
                self._ignored_revisions += 1
                ignored = True
            else:
                changed = self._apply_pose_event(event)

                for anchor_id in changed:
                    self._make_resident(anchor_id, additions, updates)

                for anchor_id in changed:
                    if anchor_id in self._geometry_additions and all(
                        update.anchor_id != anchor_id for update in updates
                    ):
                        updates.append(self._refresh_resident_transform(anchor_id))
        else:  # pragma: no cover - the closed union is guarded above.
            raise TypeError(
                f"unsupported visualization event: {type(event).__name__}"
            )

        if additions or updates:
            self._refresh_world_bounds()

        self._geometry_addition_count += len(additions)
        self._transform_update_count += len(updates)

        return self._delta(tuple(additions), tuple(updates), ignored)

    def _make_resident(
        self,
        anchor_id: int,
        additions: list[GeometryAddition],
        updates: list[TransformUpdate],
    ) -> None:
        if anchor_id in self._geometry_additions:
            return

        cloud = self._clouds.get(anchor_id)
        if (
            cloud is None
            or cloud.local_bounds is None
            or anchor_id not in self._transforms
        ):
            return

        addition = GeometryAddition(
            anchor_id,
            cloud.points,
            cloud.colors,
            cloud.local_bounds,
        )
        self._geometry_additions[anchor_id] = addition
        self._resident_point_count += len(addition.points)
        additions.append(addition)

        updates.append(self._refresh_resident_transform(anchor_id))

    @staticmethod
    def _readonly_trajectory_view(value: np.ndarray) -> np.ndarray:
        view = value.view()
        view.setflags(write=False)
        return view

    def _ensure_trajectory_capacity(self, required: int) -> None:
        if required <= len(self._trajectory_pose_buffer):
            return

        capacity = max(required, max(8, len(self._trajectory_pose_buffer) * 2))
        poses = np.empty((capacity, 4, 4), dtype=np.float64)
        points = np.empty((capacity, 3), dtype=np.float32)

        if self._trajectory_count:
            poses[: self._trajectory_count] = self._trajectory_poses
            points[: self._trajectory_count] = self._trajectory_points

        self._trajectory_pose_buffer = poses
        self._trajectory_point_buffer = points

    def _refresh_trajectory_views(self) -> None:
        self._trajectory_poses = self._readonly_trajectory_view(
            self._trajectory_pose_buffer[: self._trajectory_count]
        )
        self._trajectory_points = self._readonly_trajectory_view(
            self._trajectory_point_buffer[: self._trajectory_count]
        )

    def _replace_trajectory(self, poses_c2w: np.ndarray) -> None:
        poses = np.asarray(poses_c2w, dtype=np.float64)
        count = len(poses)
        capacity = max(8, 1 << max(0, count - 1).bit_length())

        self._trajectory_pose_buffer = np.empty(
            (capacity, 4, 4), dtype=np.float64
        )
        self._trajectory_point_buffer = np.empty(
            (capacity, 3), dtype=np.float32
        )

        if count:
            self._trajectory_pose_buffer[:count] = poses
            self._trajectory_point_buffer[:count] = poses[:, :3, 3]

        self._trajectory_count = count
        self._refresh_trajectory_views()

    def _append_trajectory(self, poses_c2w: np.ndarray) -> slice:
        poses = np.asarray(poses_c2w, dtype=np.float64)
        start = self._trajectory_count
        stop = start + len(poses)

        self._ensure_trajectory_capacity(stop)

        if len(poses):
            self._trajectory_pose_buffer[start:stop] = poses
            self._trajectory_point_buffer[start:stop] = poses[:, :3, 3]

        self._trajectory_count = stop
        self._refresh_trajectory_views()

        return slice(start, stop)

    def _refresh_resident_transform(self, anchor_id: int) -> TransformUpdate:
        update = TransformUpdate(
            anchor_id,
            self._transforms[anchor_id],
            self._transform_versions[anchor_id],
            self._transform_revisions[anchor_id],
        )
        self._resident_transforms[anchor_id] = update

        self._world_bounds_by_anchor[anchor_id] = _world_bounds(
            self._clouds[anchor_id], update.matrix
        )

        return update

    def _refresh_world_bounds(self) -> None:
        if not self._world_bounds_by_anchor:
            self._world_bounds = None
            return

        bounds = tuple(self._world_bounds_by_anchor.values())
        self._world_bounds = Bounds3D(
            np.min([item.minimum for item in bounds], axis=0),
            np.max([item.maximum for item in bounds], axis=0),
        )

    def _apply_pose_event(self, event: PoseEvent) -> tuple[int, ...]:
        change = self._pose_state.apply(event)
        changed = change.changed_anchor_ids

        transforms = dict(self._transforms)
        versions = dict(self._transform_versions)
        transform_revisions = dict(self._transform_revisions)
        for anchor_id in changed:
            matrix = _readonly(
                self._pose_state.anchor_matrix(anchor_id),
                np.float64,
            )

            CanonicalSimilarity3.from_matrix(matrix)

            transforms[anchor_id] = matrix
            versions[anchor_id] = versions.get(anchor_id, 0) + 1
            transform_revisions[anchor_id] = event.revision

        if isinstance(event, PgoStateEvent):
            active_loop_owners = set()
            for owner, first, second in event.active_loop_edges:
                detected = self._detected_loops.get(owner)
                if detected is None or detected[:2] != (first, second):
                    raise ValueError(
                        "active loop identity differs from its detection"
                    )

                active_loop_owners.add(owner)

            if not set(event.evaluated_loop_owners) <= set(self._detected_loops):
                raise ValueError("PGO state evaluates an unknown loop detection")

            if (
                event.evaluated_loop_detection_revision
                > self._loop_detection_revision
            ):
                raise ValueError("PGO state evaluates a future loop detection")

            self._selection_revision = event.selection_revision
            self._evaluated_loop_detection_revision = (
                event.evaluated_loop_detection_revision
            )
            self._evaluated_loop_owners = set(event.evaluated_loop_owners)
            self._active_loop_owners = active_loop_owners

        self._transforms = transforms
        self._transform_versions = versions
        self._transform_revisions = transform_revisions
        self._revision = event.revision
        self._pgo_revision = change.pgo_revision

        if change.appended_frame_id is not None:
            frame_id = change.appended_frame_id
            appended_slice = self._append_trajectory(
                self._pose_state.poses_c2w[-1:]
            )
            self._frame_order.append(frame_id)
            if isinstance(event, AnchorPoseEvent):
                self._anchor_order.append(frame_id)
            self._trajectory_pose_by_frame[frame_id] = (
                self._trajectory_poses[appended_slice][0]
            )
        else:
            self._replace_trajectory(self._pose_state.poses_c2w)
            self._trajectory_pose_by_frame = {
                frame_id: pose
                for frame_id, pose in zip(
                    self._frame_order,
                    self._trajectory_poses,
                    strict=True,
                )
            }

        self._refresh_loop_segments()

        self._reconcile_diagnostics_after_pose()

        return changed

    def _refresh_loop_segments(self) -> None:
        visible = []
        for owner, (first, second, detection_revision) in sorted(
            self._detected_loops.items(), key=lambda item: item[1][2]
        ):
            is_pending = (
                detection_revision > self._evaluated_loop_detection_revision
                or owner not in self._evaluated_loop_owners
            )
            if not is_pending and owner not in self._active_loop_owners:
                continue

            first_pose = self._trajectory_pose_by_frame.get(first)
            second_pose = self._trajectory_pose_by_frame.get(second)
            if first_pose is None or second_pose is None:
                continue

            visible.append((first_pose[:3, 3], second_pose[:3, 3]))

        self._loop_segments = _readonly(
            np.asarray(visible, dtype=np.float32).reshape(-1, 2, 3),
            np.float32,
        )

    def _reconcile_diagnostics_after_pose(self) -> None:
        if (
            self._pending_diagnostics is not None
            and self._pending_diagnostics.frame_id in self._trajectory_pose_by_frame
        ):
            self._frame_diagnostics = self._pending_diagnostics
            self._pending_diagnostics = None

        if self._frame_diagnostics is None:
            self._current_pose = None
        else:
            self._current_pose = self._trajectory_pose_by_frame.get(
                self._frame_diagnostics.frame_id
            )

    def _delta(
        self,
        additions: tuple[GeometryAddition, ...],
        updates: tuple[TransformUpdate, ...],
        ignored: bool,
    ) -> SceneDelta:
        dense_panel_bytes = 0
        if self._latest_anchor is not None:
            dense_panel_bytes = sum(
                value.nbytes
                for value in (
                    self._latest_anchor.intrinsics,
                    self._latest_anchor.rgb,
                    self._latest_anchor.depth,
                    self._latest_anchor.confidence,
                )
            )

        current_pose = (
            None
            if self._current_pose is None
            else _readonly(self._current_pose, np.float64)
        )

        if self._frame_diagnostics is None:
            if current_pose is not None:
                raise RuntimeError("current camera requires displayed diagnostics")
        else:
            expected_pose = self._trajectory_pose_by_frame.get(
                self._frame_diagnostics.frame_id
            )
            if expected_pose is None:
                if current_pose is not None:
                    raise RuntimeError("pending diagnostics cannot show an older camera")
            elif current_pose is None or not np.array_equal(current_pose, expected_pose):
                raise RuntimeError("displayed diagnostics and current camera are not atomic")

        residents = (
            self.resident_geometries
            if self._materialize_resident_geometries
            else ()
        )

        stats = SceneStats(
            revision=max(self._revision, 0),
            observation_events=self._observation_events,
            unique_anchors=len(self._anchor_timestamps),
            nonempty_anchors=self._nonempty_anchor_count,
            geometry_additions=self._geometry_addition_count,
            transform_updates=self._transform_update_count,
            duplicate_observations=self._duplicate_observations,
            conflicting_observations=self._conflicting_observations,
            reupload_attempts=self._reupload_attempts,
            resident_anchors=len(self._geometry_additions),
            resident_points=self._resident_point_count,
            dense_panel_bytes=dense_panel_bytes,
            ignored_revisions=self._ignored_revisions,
            pending_loops=sum(
                revision > self._evaluated_loop_detection_revision
                or owner not in self._evaluated_loop_owners
                for owner, (_first, _second, revision) in self._detected_loops.items()
            ),
            active_loops=len(self._active_loop_owners),
        )

        return SceneDelta(
            revision=max(self._revision, 0),
            geometry_additions=additions,
            transform_updates=updates,
            resident_geometries=residents,
            world_bounds=self._world_bounds,
            trajectory_points=self._trajectory_points,
            trajectory_poses_c2w=self._trajectory_poses,
            current_pose_c2w=current_pose,
            loop_segments=self._loop_segments,
            frame_diagnostics=self._frame_diagnostics,
            anchor_observation=self._latest_anchor,
            stats=stats,
            ignored_revision=ignored,
        )
