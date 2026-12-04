"""Immutable recording events, backend state messages and pose-state reduction."""

from __future__ import annotations

import numpy as np


from dataclasses import dataclass
from typing import Literal, TypeAlias
from map2slam.scene.geometry import CanonicalSimilarity3, absolute_owner_similarity


def _owned_array(
    name: str,
    value: np.ndarray,
    *,
    dtype: np.dtype,
    shape: tuple[int | None, ...],
    finite: bool = True,
) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True, order="C")

    if result.ndim != len(shape) or any(
        expected is not None and actual != expected
        for actual, expected in zip(result.shape, shape, strict=True)
    ):
        expected = "x".join("*" if item is None else str(item) for item in shape)
        raise ValueError(f"{name} must have shape [{expected}]")

    if finite and not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite")

    result.setflags(write=False)
    return result


def _frame_identity(frame_id: int, timestamp: float) -> tuple[int, float]:
    frame_id = int(frame_id)
    timestamp = float(timestamp)

    if frame_id < 0:
        raise ValueError("frame_id must be non-negative")

    if not np.isfinite(timestamp):
        raise ValueError("timestamp must be finite")

    return frame_id, timestamp


@dataclass(frozen=True)
class FrameDiagnosticsEvent:
    """Display-sized RGB, depth, and confidence for one physical frame."""

    frame_id: int
    timestamp: float
    rgb: np.ndarray
    depth: np.ndarray
    confidence: np.ndarray

    def __post_init__(self) -> None:
        frame_id, timestamp = _frame_identity(self.frame_id, self.timestamp)

        rgb = _owned_array(
            "rgb", self.rgb, dtype=np.uint8, shape=(None, None, 3), finite=False
        )

        depth = _owned_array(
            "depth", self.depth, dtype=np.float16, shape=(None, None), finite=False
        )

        confidence = _owned_array(
            "confidence",
            self.confidence,
            dtype=np.float16,
            shape=depth.shape,
            finite=False,
        )

        if rgb.shape[:2] != depth.shape:
            raise ValueError("rgb, depth, and confidence must share image shape")

        object.__setattr__(self, "frame_id", frame_id)
        object.__setattr__(self, "timestamp", timestamp)
        object.__setattr__(self, "rgb", rgb)
        object.__setattr__(self, "depth", depth)
        object.__setattr__(self, "confidence", confidence)


@dataclass(frozen=True)
class FrameStartedEvent:
    """Start of processing for one physical input frame."""

    frame_id: int
    timestamp: float

    def __post_init__(self) -> None:
        frame_id, timestamp = _frame_identity(self.frame_id, self.timestamp)

        object.__setattr__(self, "frame_id", frame_id)
        object.__setattr__(self, "timestamp", timestamp)


@dataclass(frozen=True)
class AnchorObservationEvent:
    """Dense observation for one accepted anchor in its camera chart."""

    anchor_id: int
    timestamp: float
    intrinsics: np.ndarray
    rgb: np.ndarray
    depth: np.ndarray
    confidence: np.ndarray

    def __post_init__(self) -> None:
        anchor_id, timestamp = _frame_identity(self.anchor_id, self.timestamp)

        intrinsics = _owned_array(
            "intrinsics", self.intrinsics, dtype=np.float64, shape=(3, 3)
        )

        rgb = _owned_array(
            "rgb", self.rgb, dtype=np.uint8, shape=(None, None, 3), finite=False
        )

        depth = _owned_array(
            "depth",
            self.depth,
            dtype=np.float32,
            shape=(None, None),
            finite=False,
        )

        confidence = _owned_array(
            "confidence",
            self.confidence,
            dtype=np.float32,
            shape=depth.shape,
            finite=False,
        )

        if rgb.shape[:2] != depth.shape:
            raise ValueError("rgb, depth, and confidence must share image shape")

        object.__setattr__(self, "anchor_id", anchor_id)
        object.__setattr__(self, "timestamp", timestamp)
        object.__setattr__(self, "intrinsics", intrinsics)
        object.__setattr__(self, "rgb", rgb)
        object.__setattr__(self, "depth", depth)
        object.__setattr__(self, "confidence", confidence)


@dataclass(frozen=True)
class AnchorPoseEvent:
    """One newly published anchor and its raw tracking pose."""

    revision: int
    anchor_id: int
    timestamp: float
    raw_pose_c2w: np.ndarray

    def __post_init__(self) -> None:
        revision = int(self.revision)
        anchor_id, timestamp = _frame_identity(self.anchor_id, self.timestamp)

        if revision <= 0:
            raise ValueError("anchor pose revision must be positive")

        pose = _owned_array(
            "raw_pose_c2w",
            self.raw_pose_c2w,
            dtype=np.float64,
            shape=(4, 4),
        )

        object.__setattr__(self, "revision", revision)
        object.__setattr__(self, "anchor_id", anchor_id)
        object.__setattr__(self, "timestamp", timestamp)
        object.__setattr__(self, "raw_pose_c2w", pose)

    @classmethod
    def from_append(cls, append: VisualizationAnchorAppend) -> "AnchorPoseEvent":
        return cls(
            append.state_revision,
            append.anchor_id,
            append.timestamp,
            append.raw_pose_c2w,
        )


@dataclass(frozen=True)
class FrameLinkEvent:
    """One non-anchor frame in an immutable anchor-local chart."""

    revision: int
    frame_id: int
    timestamp: float
    anchor_id: int
    pose_c2a: np.ndarray

    def __post_init__(self) -> None:
        revision = int(self.revision)
        frame_id, timestamp = _frame_identity(self.frame_id, self.timestamp)
        anchor_id = int(self.anchor_id)

        if revision <= 0 or anchor_id < 0 or frame_id == anchor_id:
            raise ValueError("frame link identity is invalid")

        pose = _owned_array(
            "pose_c2a",
            self.pose_c2a,
            dtype=np.float64,
            shape=(4, 4),
        )

        object.__setattr__(self, "revision", revision)
        object.__setattr__(self, "frame_id", frame_id)
        object.__setattr__(self, "timestamp", timestamp)
        object.__setattr__(self, "anchor_id", anchor_id)
        object.__setattr__(self, "pose_c2a", pose)

    @classmethod
    def from_append(cls, append: VisualizationFrameAppend) -> "FrameLinkEvent":
        return cls(
            append.state_revision,
            append.frame_id,
            append.timestamp,
            append.anchor_id,
            append.pose_c2a,
        )


@dataclass(frozen=True)
class AnchorPoseRevisionEvent:
    """Raw tracking-pose revisions for existing provisional anchors."""

    revision: int
    anchor_ids: tuple[int, ...]
    raw_poses_c2w: np.ndarray

    def __post_init__(self) -> None:
        revision = int(self.revision)
        anchor_ids = tuple(int(item) for item in self.anchor_ids)

        if revision <= 0 or not anchor_ids:
            raise ValueError("anchor pose revision is invalid")

        if anchor_ids != tuple(sorted(set(anchor_ids))):
            raise ValueError("revised anchors must be ordered and unique")

        poses = _owned_array(
            "raw_poses_c2w",
            self.raw_poses_c2w,
            dtype=np.float64,
            shape=(len(anchor_ids), 4, 4),
        )

        object.__setattr__(self, "revision", revision)
        object.__setattr__(self, "anchor_ids", anchor_ids)
        object.__setattr__(self, "raw_poses_c2w", poses)

    @classmethod
    def from_revision(
        cls,
        revision: VisualizationAnchorRevision,
    ) -> "AnchorPoseRevisionEvent":
        return cls(
            revision.state_revision,
            revision.anchor_ids,
            revision.raw_poses_c2w,
        )


@dataclass(frozen=True)
class PgoStateEvent:
    """One optimized anchor state and its Loop Closure lifecycle."""

    revision: int
    pgo_revision: int
    frame_count: int
    anchor_ids: tuple[int, ...]
    anchor_matrices: np.ndarray
    active_loop_edges: tuple[tuple[str, int, int], ...] = ()
    selection_revision: int = 0
    evaluated_loop_detection_revision: int = 0
    evaluated_loop_owners: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        revision = int(self.revision)
        pgo_revision = int(self.pgo_revision)
        frame_count = int(self.frame_count)
        selection_revision = int(self.selection_revision)
        evaluated_revision = int(self.evaluated_loop_detection_revision)

        if (
            revision <= 0
            or pgo_revision <= 0
            or frame_count <= 0
            or min(selection_revision, evaluated_revision) < 0
        ):
            raise ValueError("PGO state revisions are invalid")

        anchor_ids = tuple(int(item) for item in self.anchor_ids)
        if not anchor_ids or anchor_ids != tuple(sorted(set(anchor_ids))):
            raise ValueError("PGO anchors must be nonempty, ordered, and unique")

        matrices = _owned_array(
            "anchor_matrices",
            self.anchor_matrices,
            dtype=np.float64,
            shape=(len(anchor_ids), 4, 4),
        )

        loops = tuple(
            (str(owner), int(first), int(second))
            for owner, first, second in self.active_loop_edges
        )
        active_owners = tuple(owner for owner, _first, _second in loops)

        evaluated_owners = tuple(str(owner) for owner in self.evaluated_loop_owners)

        if (
            any(not owner for owner in (*active_owners, *evaluated_owners))
            or len(set(active_owners)) != len(active_owners)
            or len(set(evaluated_owners)) != len(evaluated_owners)
            or any(
                min(first, second) < 0 or first == second
                for _owner, first, second in loops
            )
        ):
            raise ValueError("PGO loop lifecycle is invalid")

        object.__setattr__(self, "revision", revision)
        object.__setattr__(self, "pgo_revision", pgo_revision)
        object.__setattr__(self, "frame_count", frame_count)
        object.__setattr__(self, "anchor_ids", anchor_ids)
        object.__setattr__(self, "anchor_matrices", matrices)
        object.__setattr__(self, "active_loop_edges", loops)
        object.__setattr__(self, "selection_revision", selection_revision)
        object.__setattr__(self, "evaluated_loop_detection_revision", evaluated_revision)
        object.__setattr__(self, "evaluated_loop_owners", evaluated_owners)

    @classmethod
    def from_state(cls, state: VisualizationPgoState) -> "PgoStateEvent":
        return cls(
            revision=state.state_revision,
            pgo_revision=state.pgo_revision,
            frame_count=state.frame_count,
            anchor_ids=state.anchor_ids,
            anchor_matrices=state.anchor_matrices,
            active_loop_edges=state.active_loop_edges,
            selection_revision=state.selection_revision,
            evaluated_loop_detection_revision=(
                state.evaluated_loop_detection_revision
            ),
            evaluated_loop_owners=state.evaluated_loop_owners,
        )


@dataclass(frozen=True)
class LoopDetectionEvent:
    """One geometrically verified loop awaiting selector/PGO resolution."""

    detection_revision: int
    owner: str
    first_frame_id: int
    second_frame_id: int

    def __post_init__(self) -> None:
        revision = int(self.detection_revision)
        owner = str(self.owner)
        first = int(self.first_frame_id)
        second = int(self.second_frame_id)

        if revision <= 0 or not owner or min(first, second) < 0 or first == second:
            raise ValueError("loop detection identity is invalid")

        object.__setattr__(self, "detection_revision", revision)
        object.__setattr__(self, "owner", owner)
        object.__setattr__(self, "first_frame_id", first)
        object.__setattr__(self, "second_frame_id", second)

    @classmethod
    def from_detection(cls, detection: VisualizationLoopDetection) -> "LoopDetectionEvent":
        return cls(
            detection.detection_revision,
            detection.owner,
            detection.first_frame_id,
            detection.second_frame_id,
        )


@dataclass(frozen=True)
class RecordingEndEvent:
    """Terminal control message for a visualization stream."""

    reason: Literal["completed", "cancelled", "error"] = "completed"
    detail: str = ""
    expected_state_events: int = 0
    expected_geometry_events: int = 0

    def __post_init__(self) -> None:
        state = int(self.expected_state_events)
        geometry = int(self.expected_geometry_events)

        if state < 0 or geometry < 0:
            raise ValueError("recording event counters must be non-negative")

        object.__setattr__(self, "expected_state_events", state)
        object.__setattr__(self, "expected_geometry_events", geometry)

    @property
    def expected_data_events(self) -> int:
        return self.expected_state_events + self.expected_geometry_events


@dataclass(frozen=True)
class RuntimePhaseEvent:
    """One public phase transition on the record run's monotonic clock."""

    phase: Literal[
        "initialization",
        "tracking",
        "dense_optimization",
        "complete",
    ]

    def __post_init__(self) -> None:
        if self.phase not in (
            "initialization",
            "tracking",
            "dense_optimization",
            "complete",
        ):
            raise ValueError(f"unsupported runtime phase: {self.phase!r}")


@dataclass(frozen=True)
class DenseProgressEvent:
    """Completed Dense solver attempt budget on the run's monotonic clock."""

    percent: int

    def __post_init__(self) -> None:
        if type(self.percent) is not int or not 0 <= self.percent <= 100:
            raise ValueError("dense progress must be an integer from 0 to 100")


VisualizationEvent: TypeAlias = (
    FrameStartedEvent
    | FrameDiagnosticsEvent
    | AnchorObservationEvent
    | AnchorPoseEvent
    | FrameLinkEvent
    | AnchorPoseRevisionEvent
    | PgoStateEvent
    | LoopDetectionEvent
    | RuntimePhaseEvent
    | DenseProgressEvent
)


PoseEvent = (
    AnchorPoseEvent
    | FrameLinkEvent
    | AnchorPoseRevisionEvent
    | PgoStateEvent
)


@dataclass(frozen=True)
class PoseStateChange:
    """The externally visible changes caused by one compact pose event."""

    revision: int
    pgo_revision: int
    appended_frame_id: int | None
    changed_anchor_ids: tuple[int, ...]
    active_loop_owners: tuple[str, ...] | None


class OnlinePoseState:
    """Apply append and anchor-state events using the runtime pose convention."""

    def __init__(self) -> None:
        self.revision = 0
        self.pgo_revision = 0
        self.selection_revision = 0
        self.evaluated_loop_detection_revision = 0
        self.evaluated_loop_owners: tuple[str, ...] = ()
        self.active_loop_edges: tuple[tuple[str, int, int], ...] = ()
        self._pgo_frame_count = 0

        self._frame_ids: list[int] = []
        self._timestamps: list[float] = []
        self._frame_index: dict[int, int] = {}
        self._anchor_order: list[int] = []
        self._raw_anchors: dict[int, CanonicalSimilarity3] = {}
        self._optimized_anchors: dict[int, CanonicalSimilarity3] = {}
        self._display_anchors: dict[int, CanonicalSimilarity3] = {}
        self._links: dict[int, tuple[int, np.ndarray]] = {}
        self._correction = CanonicalSimilarity3.identity()

        self._pose_buffer = np.empty((0, 4, 4), dtype=np.float64)
        self._pose_count = 0
        self._poses_c2w = self._readonly_view(self._pose_buffer)

    @staticmethod
    def _readonly_view(value: np.ndarray) -> np.ndarray:
        view = value.view()
        view.setflags(write=False)
        return view

    @property
    def frame_ids(self) -> tuple[int, ...]:
        return tuple(self._frame_ids)

    @property
    def timestamps(self) -> np.ndarray:
        result = np.asarray(self._timestamps, dtype=np.float64)
        result.setflags(write=False)
        return result

    @property
    def anchor_ids(self) -> tuple[int, ...]:
        return tuple(self._anchor_order)

    @property
    def poses_c2w(self) -> np.ndarray:
        return self._poses_c2w

    @property
    def trajectory_points(self) -> np.ndarray:
        view = self._poses_c2w[:, :3, 3]
        view.setflags(write=False)
        return view

    def pose_for_frame(self, frame_id: int) -> np.ndarray | None:
        index = self._frame_index.get(int(frame_id))
        return None if index is None else self._poses_c2w[index]

    def anchor_matrix(self, anchor_id: int) -> np.ndarray:
        return self._display_anchors[int(anchor_id)].matrix()

    def apply(self, event: PoseEvent) -> PoseStateChange:
        if event.revision != self.revision + 1:
            raise ValueError("pose-state revision is not contiguous")

        if isinstance(event, AnchorPoseEvent):
            change = self._append_anchor(event)
        elif isinstance(event, FrameLinkEvent):
            change = self._append_frame(event)
        elif isinstance(event, AnchorPoseRevisionEvent):
            change = self._revise_anchors(event)
        elif isinstance(event, PgoStateEvent):
            change = self._apply_pgo(event)
        else:  # pragma: no cover - guarded by the closed union.
            raise TypeError(f"unsupported pose event: {type(event).__name__}")

        self.revision = event.revision
        return change

    def _ensure_pose_capacity(self, required: int) -> None:
        if required <= len(self._pose_buffer):
            return

        capacity = max(required, max(16, 2 * len(self._pose_buffer)))
        poses = np.empty((capacity, 4, 4), dtype=np.float64)
        if self._pose_count:
            poses[: self._pose_count] = self._poses_c2w

        self._pose_buffer = poses
        self._refresh_pose_view()

    def _refresh_pose_view(self) -> None:
        self._poses_c2w = self._readonly_view(
            self._pose_buffer[: self._pose_count]
        )

    def _append_pose(self, frame_id: int, timestamp: float, pose: np.ndarray) -> None:
        if frame_id in self._frame_index:
            raise ValueError("pose frame identity is duplicated")

        if self._frame_ids and frame_id <= self._frame_ids[-1]:
            raise ValueError("pose frame population is not ordered")

        self._ensure_pose_capacity(self._pose_count + 1)
        self._pose_buffer[self._pose_count] = pose
        self._frame_index[frame_id] = self._pose_count
        self._frame_ids.append(frame_id)
        self._timestamps.append(timestamp)
        self._pose_count += 1
        self._refresh_pose_view()

    def _append_anchor(self, event: AnchorPoseEvent) -> PoseStateChange:
        anchor_id = event.anchor_id
        if anchor_id in self._raw_anchors:
            raise ValueError("pose anchor identity is duplicated")

        raw = absolute_owner_similarity(event.raw_pose_c2w, 1.0)
        display = self._correction.compose(raw)

        self._anchor_order.append(anchor_id)
        self._raw_anchors[anchor_id] = raw
        self._display_anchors[anchor_id] = display
        self._append_pose(
            anchor_id,
            event.timestamp,
            display.transform_pose(np.eye(4)),
        )

        return PoseStateChange(
            event.revision,
            self.pgo_revision,
            anchor_id,
            (anchor_id,),
            None,
        )

    def _append_frame(self, event: FrameLinkEvent) -> PoseStateChange:
        owner = self._display_anchors.get(event.anchor_id)
        if owner is None:
            raise ValueError("pose frame references an unknown anchor")

        self._links[event.frame_id] = (event.anchor_id, event.pose_c2a)
        self._append_pose(
            event.frame_id,
            event.timestamp,
            owner.transform_pose(event.pose_c2a),
        )

        return PoseStateChange(
            event.revision,
            self.pgo_revision,
            event.frame_id,
            (),
            None,
        )

    def _revise_anchors(
        self,
        event: AnchorPoseRevisionEvent,
    ) -> PoseStateChange:
        for anchor_id, pose in zip(
            event.anchor_ids,
            event.raw_poses_c2w,
            strict=True,
        ):
            if anchor_id not in self._raw_anchors:
                raise ValueError("pose revision references an unknown anchor")

            if anchor_id in self._optimized_anchors:
                raise ValueError("optimized anchor cannot receive a raw pose revision")

            self._raw_anchors[anchor_id] = absolute_owner_similarity(pose, 1.0)

        changed = self._recompose()

        return PoseStateChange(
            event.revision,
            self.pgo_revision,
            None,
            changed,
            None,
        )

    def _apply_pgo(self, event: PgoStateEvent) -> PoseStateChange:
        if event.pgo_revision <= self.pgo_revision:
            raise ValueError("PGO revision is stale or duplicated")

        if not self._pgo_frame_count <= event.frame_count <= len(self._frame_ids):
            raise ValueError("PGO frame prefix exceeds the published population")

        expected_anchors = tuple(
            anchor_id
            for anchor_id in self._anchor_order
            if self._frame_index[anchor_id] < event.frame_count
        )
        if tuple(event.anchor_ids) != expected_anchors:
            raise ValueError("PGO anchors differ from the finalized-frame prefix")

        self._optimized_anchors = {
            anchor_id: CanonicalSimilarity3.from_matrix(matrix)
            for anchor_id, matrix in zip(
                event.anchor_ids,
                event.anchor_matrices,
                strict=True,
            )
        }
        self.pgo_revision = event.pgo_revision
        self._pgo_frame_count = event.frame_count
        self.selection_revision = event.selection_revision
        self.evaluated_loop_detection_revision = (
            event.evaluated_loop_detection_revision
        )
        self.evaluated_loop_owners = event.evaluated_loop_owners
        self.active_loop_edges = event.active_loop_edges

        changed = self._recompose()

        return PoseStateChange(
            event.revision,
            event.pgo_revision,
            None,
            changed,
            tuple(owner for owner, _first, _second in event.active_loop_edges),
        )

    def _recompose(self) -> tuple[int, ...]:
        previous = {
            anchor_id: state.matrix()
            for anchor_id, state in self._display_anchors.items()
        }

        if self._optimized_anchors:
            common_anchor = next(reversed(self._optimized_anchors))
            self._correction = self._optimized_anchors[common_anchor].compose(
                self._raw_anchors[common_anchor].inverse()
            )
        else:
            self._correction = CanonicalSimilarity3.identity()

        display = dict(self._optimized_anchors)
        for anchor_id in self._anchor_order:
            if anchor_id not in display:
                display[anchor_id] = self._correction.compose(
                    self._raw_anchors[anchor_id]
                )

        self._display_anchors = display

        changed = tuple(
            anchor_id
            for anchor_id in self._anchor_order
            if anchor_id not in previous
            or not np.array_equal(previous[anchor_id], display[anchor_id].matrix())
        )

        for frame_id, index in self._frame_index.items():
            if frame_id in display:
                pose = display[frame_id].transform_pose(np.eye(4))
            else:
                anchor_id, pose_c2a = self._links[frame_id]
                pose = display[anchor_id].transform_pose(pose_c2a)
            self._pose_buffer[index] = pose

        self._refresh_pose_view()

        return changed


def _owned_pose_state_array(
    value,
    *,
    dtype,
    shape: tuple[int | None, ...],
) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True, order="C")

    if result.ndim != len(shape) or any(
        expected is not None and actual != expected
        for actual, expected in zip(result.shape, shape, strict=True)
    ):
        expected = "x".join("*" if item is None else str(item) for item in shape)
        raise ValueError(f"pose-state array must have shape [{expected}]")

    if not np.isfinite(result).all():
        raise ValueError("pose-state arrays must be finite")

    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class VisualizationAnchorAppend:
    """One newly published anchor and its raw tracking pose."""

    state_revision: int
    anchor_id: int
    timestamp: float
    raw_pose_c2w: np.ndarray

    def __post_init__(self) -> None:
        revision = int(self.state_revision)
        anchor_id = int(self.anchor_id)
        timestamp = float(self.timestamp)

        if revision <= 0 or anchor_id < 0 or not np.isfinite(timestamp):
            raise ValueError("anchor append identity is invalid")

        pose = _owned_pose_state_array(
            self.raw_pose_c2w,
            dtype=np.float64,
            shape=(4, 4),
        )

        object.__setattr__(self, "state_revision", revision)
        object.__setattr__(self, "anchor_id", anchor_id)
        object.__setattr__(self, "timestamp", timestamp)
        object.__setattr__(self, "raw_pose_c2w", pose)


@dataclass(frozen=True)
class VisualizationFrameAppend:
    """One non-anchor frame in its immutable causal anchor chart."""

    state_revision: int
    frame_id: int
    timestamp: float
    anchor_id: int
    pose_c2a: np.ndarray

    def __post_init__(self) -> None:
        revision = int(self.state_revision)
        frame_id = int(self.frame_id)
        anchor_id = int(self.anchor_id)
        timestamp = float(self.timestamp)

        if (
            revision <= 0
            or min(frame_id, anchor_id) < 0
            or frame_id == anchor_id
            or not np.isfinite(timestamp)
        ):
            raise ValueError("frame append identity is invalid")

        pose = _owned_pose_state_array(
            self.pose_c2a,
            dtype=np.float64,
            shape=(4, 4),
        )

        object.__setattr__(self, "state_revision", revision)
        object.__setattr__(self, "frame_id", frame_id)
        object.__setattr__(self, "timestamp", timestamp)
        object.__setattr__(self, "anchor_id", anchor_id)
        object.__setattr__(self, "pose_c2a", pose)


@dataclass(frozen=True)
class VisualizationAnchorRevision:
    """Raw tracking-pose revisions for still-provisional anchors."""

    state_revision: int
    anchor_ids: tuple[int, ...]
    raw_poses_c2w: np.ndarray

    def __post_init__(self) -> None:
        revision = int(self.state_revision)
        anchor_ids = tuple(int(value) for value in self.anchor_ids)

        if revision <= 0 or not anchor_ids:
            raise ValueError("anchor revision identity is invalid")

        if anchor_ids != tuple(sorted(set(anchor_ids))):
            raise ValueError("revised anchors must be ordered and unique")

        poses = _owned_pose_state_array(
            self.raw_poses_c2w,
            dtype=np.float64,
            shape=(len(anchor_ids), 4, 4),
        )

        object.__setattr__(self, "state_revision", revision)
        object.__setattr__(self, "anchor_ids", anchor_ids)
        object.__setattr__(self, "raw_poses_c2w", poses)


@dataclass(frozen=True)
class VisualizationPgoState:
    """One optimized anchor state and its Loop Closure lifecycle."""

    state_revision: int
    pgo_revision: int
    frame_count: int
    anchor_ids: tuple[int, ...]
    anchor_matrices: np.ndarray
    selection_revision: int = 0
    evaluated_loop_detection_revision: int = 0
    evaluated_loop_owners: tuple[str, ...] = ()
    active_loop_edges: tuple[tuple[str, int, int], ...] = ()

    def __post_init__(self) -> None:
        state_revision = int(self.state_revision)
        pgo_revision = int(self.pgo_revision)
        frame_count = int(self.frame_count)
        selection_revision = int(self.selection_revision)
        evaluated_revision = int(self.evaluated_loop_detection_revision)

        if (
            state_revision <= 0
            or pgo_revision <= 0
            or frame_count <= 0
            or min(selection_revision, evaluated_revision) < 0
        ):
            raise ValueError("PGO state revisions are invalid")

        anchor_ids = tuple(int(value) for value in self.anchor_ids)
        if not anchor_ids or anchor_ids != tuple(sorted(set(anchor_ids))):
            raise ValueError("PGO anchors must be nonempty, ordered, and unique")

        matrices = _owned_pose_state_array(
            self.anchor_matrices,
            dtype=np.float64,
            shape=(len(anchor_ids), 4, 4),
        )

        evaluated_owners = tuple(str(owner) for owner in self.evaluated_loop_owners)
        loops = tuple(
            (str(owner), int(first), int(second))
            for owner, first, second in self.active_loop_edges
        )
        active_owners = tuple(owner for owner, _first, _second in loops)

        if (
            any(not owner for owner in (*evaluated_owners, *active_owners))
            or len(set(evaluated_owners)) != len(evaluated_owners)
            or len(set(active_owners)) != len(active_owners)
            or any(
                min(first, second) < 0 or first == second
                for _owner, first, second in loops
            )
        ):
            raise ValueError("PGO loop lifecycle is invalid")

        object.__setattr__(self, "state_revision", state_revision)
        object.__setattr__(self, "pgo_revision", pgo_revision)
        object.__setattr__(self, "frame_count", frame_count)
        object.__setattr__(self, "anchor_ids", anchor_ids)
        object.__setattr__(self, "anchor_matrices", matrices)
        object.__setattr__(self, "selection_revision", selection_revision)
        object.__setattr__(self, "evaluated_loop_detection_revision", evaluated_revision)
        object.__setattr__(self, "evaluated_loop_owners", evaluated_owners)
        object.__setattr__(self, "active_loop_edges", loops)


@dataclass(frozen=True)
class VisualizationLoopDetection:
    """One geometrically verified loop before selector/PGO resolution."""

    detection_revision: int
    owner: str
    first_frame_id: int
    second_frame_id: int

    def __post_init__(self) -> None:
        revision = int(self.detection_revision)
        owner = str(self.owner)
        first = int(self.first_frame_id)
        second = int(self.second_frame_id)

        if revision <= 0 or not owner or min(first, second) < 0 or first == second:
            raise ValueError("loop detection identity is invalid")

        object.__setattr__(self, "detection_revision", revision)
        object.__setattr__(self, "owner", owner)
        object.__setattr__(self, "first_frame_id", first)
        object.__setattr__(self, "second_frame_id", second)

VisualizationState: TypeAlias = (
    VisualizationAnchorAppend
    | VisualizationFrameAppend
    | VisualizationAnchorRevision
    | VisualizationPgoState
    | VisualizationLoopDetection
)
