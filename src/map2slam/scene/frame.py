"""Frame values and immutable accepted-keyframe observation storage."""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
from typing import Optional
import numpy as np


@dataclass(frozen=True)
class Frame:
    """One canonical global state snapshot for one physical input frame.

    Construction copies pose, intrinsics and any dense arrays into contiguous
    readonly NumPy ownership. ``with_pose`` copies the replacement global C2W
    pose and shares the other already owned readonly arrays.

    Frontend and asynchronous completion retain depth/confidence in their
    LMap observation chart, not necessarily the current pose gauge. A record
    must not be interpreted as a current-gauge dense-map observation.
    Pose-only non-anchors may omit both dense arrays.
    """

    frame_id: int
    timestamp: float
    is_anchor: bool
    pose_c2w: np.ndarray  # [4, 4] float64, global camera-to-world SE(3)
    intrinsics: np.ndarray  # [3, 3] float64
    depth: np.ndarray | None  # [H, W] floating, or absent for pose-only non-anchors
    confidence: np.ndarray | None  # [H, W] floating, or absent with depth

    def __post_init__(self) -> None:
        if int(self.frame_id) < 0:
            raise ValueError(f"frame_id must be non-negative, got {self.frame_id}")

        if not np.isfinite(float(self.timestamp)):
            raise ValueError(f"timestamp must be finite, got {self.timestamp}")

        pose = np.array(self.pose_c2w, dtype=np.float64, copy=True, order="C")

        if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
            raise ValueError("pose_c2w must be a finite [4, 4] array")

        intrinsics = np.array(self.intrinsics, dtype=np.float64, copy=True, order="C")

        if intrinsics.shape != (3, 3) or not np.all(np.isfinite(intrinsics)):
            raise ValueError("intrinsics must be a finite [3, 3] array")

        pose_only = self.depth is None and self.confidence is None
        if pose_only and self.is_anchor:
            raise ValueError("anchor depth and confidence are required")

        if not pose_only:
            if self.depth is None or self.confidence is None:
                raise ValueError("depth and confidence must both be present or absent")

            depth = np.asarray(self.depth)
            confidence = np.asarray(self.confidence)

            if depth.ndim != 2 or not np.issubdtype(depth.dtype, np.floating):
                raise ValueError("depth must be a floating [H, W] array")

            if confidence.shape != depth.shape or not np.issubdtype(
                confidence.dtype, np.floating
            ):
                raise ValueError("confidence must be floating and match depth shape")

        object.__setattr__(self, "frame_id", int(self.frame_id))
        object.__setattr__(self, "timestamp", float(self.timestamp))
        object.__setattr__(self, "is_anchor", bool(self.is_anchor))

        owned_depth = None if pose_only else np.array(depth, copy=True, order="C")
        owned_confidence = None if pose_only else np.array(confidence, copy=True, order="C")

        for value in (pose, intrinsics, owned_depth, owned_confidence):
            if value is None:
                continue
            value.setflags(write=False)

        object.__setattr__(self, "pose_c2w", pose)
        object.__setattr__(self, "intrinsics", intrinsics)
        object.__setattr__(self, "depth", owned_depth)
        object.__setattr__(self, "confidence", owned_confidence)

    def with_pose(self, pose_c2w: np.ndarray) -> Frame:
        """Replace only the pose, sharing the already owned immutable arrays."""
        pose = np.array(pose_c2w, dtype=np.float64, copy=True, order="C")

        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError("pose_c2w must be a finite [4, 4] array")

        pose.setflags(write=False)

        result = object.__new__(Frame)
        for name in self.__dataclass_fields__:
            object.__setattr__(
                result, name, pose if name == "pose_c2w" else getattr(self, name)
            )

        return result


@dataclass(frozen=True)
class AnchorLink:
    """Immutable non-anchor observation relative to one causal anchor.

    ``pose_c2a`` maps points from the non-anchor camera coordinates into the
    referenced anchor camera coordinates.  It is a measurement, not another
    global pose state.
    """

    frame_id: int
    anchor_id: int
    pose_c2a: np.ndarray  # [4, 4] float64, camera-to-anchor SE(3)

    def __post_init__(self) -> None:
        frame_id = int(self.frame_id)
        anchor_id = int(self.anchor_id)
        if frame_id < 0 or anchor_id < 0:
            raise ValueError("frame_id and anchor_id must be non-negative")

        if frame_id == anchor_id:
            raise ValueError("a frame cannot link to itself")

        pose = np.array(self.pose_c2a, dtype=np.float64, copy=True, order="C")

        if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
            raise ValueError("pose_c2a must be a finite [4, 4] array")

        object.__setattr__(self, "frame_id", frame_id)
        object.__setattr__(self, "anchor_id", anchor_id)
        pose.setflags(write=False)
        object.__setattr__(self, "pose_c2a", pose)


@dataclass(frozen=True)
class LCFrameObservation:
    """One accepted SLAM keyframe published directly to loop closure.

    This payload is available as soon as the producer forward commits the
    keyframe. It deliberately does not wait for a :class:`Window` boundary.
    ``frame_id`` is the canonical physical-frame identity.  The separate
    ``accepted_ordinal`` is only the dense causal clock used by retrieval
    maturity, query cadence, and pool masking.

    ``LCFrameStore`` detaches these arrays into its immutable CPU ownership.
    No image is read or decoded again. The canonical asynchronous handoff may
    carry normalized L17 CLS/patch tokens until its LC worker aggregates them;
    the ordinary LCFrameStore accepts only the completed descriptor.
    """

    accepted_ordinal: int
    frame_id: int
    raw_frame_idx: int
    timestamp: float
    frontend_window_id: int
    frontend_local_idx: int
    salad_descriptor: np.ndarray  # [D] float32
    preprocessed_image: np.ndarray  # [3, H, W] float32 [0, 1]
    intrinsics: np.ndarray  # [3, 3] float64, derived from producer pose FOV
    salad_tokens: np.ndarray | None = field(default=None, repr=False)


class LCFrameStore:
    """Append-only observations keyed by canonical physical ``frame_id``.

    Accepted ordinal is retained only as a dense causal clock.  A separate
    index preserves causal iteration without making the ordinal an endpoint
    identity.
    """

    def __init__(self, *, array_storage=None) -> None:
        self.array_storage = array_storage
        self._data: dict[int, LCFrameObservation] = {}
        self._frame_id_by_ordinal: dict[int, int] = {}
        self._last_ordinal: Optional[int] = None
        self._lock = threading.Lock()

    def put(self, observation: LCFrameObservation) -> None:
        """Append one observation, enforcing unique ids and causal order."""
        _validate_observation(observation)

        owned = _owned_observation(observation, array_storage=self.array_storage)

        with self._lock:
            if (
                self._last_ordinal is not None
                and owned.accepted_ordinal <= self._last_ordinal
            ):
                raise ValueError(
                    "LC observations must be strictly ordered by accepted "
                    f"ordinal: last={self._last_ordinal}, "
                    f"current={owned.accepted_ordinal}"
                )

            if owned.accepted_ordinal in self._frame_id_by_ordinal:
                raise ValueError(
                    "duplicate LC observation for accepted_ordinal="
                    f"{owned.accepted_ordinal}"
                )

            if owned.frame_id in self._data:
                raise ValueError(
                    "duplicate LC observation for frame_id="
                    f"{owned.frame_id}"
                )

            self._data[owned.frame_id] = owned
            self._frame_id_by_ordinal[owned.accepted_ordinal] = (
                owned.frame_id
            )
            self._last_ordinal = owned.accepted_ordinal

    def get(self, frame_id: int) -> LCFrameObservation:
        with self._lock:
            observation = self._data[int(frame_id)]
        if self.array_storage is not None:
            self.array_storage.prefetch(observation.preprocessed_image)
        return observation

    def get_optional(
        self, frame_id: int
    ) -> Optional[LCFrameObservation]:
        with self._lock:
            return self._data.get(int(frame_id))

    def frame_ids(self) -> list[int]:
        with self._lock:
            return [
                self._frame_id_by_ordinal[ordinal]
                for ordinal in sorted(self._frame_id_by_ordinal)
            ]

    def observations(self) -> list[LCFrameObservation]:
        with self._lock:
            return [
                self._data[self._frame_id_by_ordinal[ordinal]]
                for ordinal in sorted(self._frame_id_by_ordinal)
            ]

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


def _validate_observation(observation: LCFrameObservation) -> None:
    descriptor = np.asarray(observation.salad_descriptor)
    image = np.asarray(observation.preprocessed_image)
    intrinsics = np.asarray(observation.intrinsics)

    if observation.accepted_ordinal < 0:
        raise ValueError("accepted_ordinal must be non-negative")

    if observation.frame_id < 0:
        raise ValueError("frame_id must be non-negative")

    if descriptor.ndim != 1 or descriptor.size == 0:
        raise ValueError(
            f"salad_descriptor must be a non-empty vector, got {descriptor.shape}"
        )

    if descriptor.dtype != np.float32:
        raise ValueError(
            f"salad_descriptor must be float32, got {descriptor.dtype}"
        )

    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError(
            f"preprocessed_image must be [3,H,W], got {image.shape}"
        )

    if image.dtype != np.float32:
        raise ValueError(
            f"preprocessed_image must be float32, got {image.dtype}"
        )

    if intrinsics.shape != (3, 3):
        raise ValueError(
            f"intrinsics must be [3,3], got {intrinsics.shape}"
        )

    if not np.isfinite(intrinsics).all():
        raise ValueError("intrinsics must be finite")


def _owned_observation(observation: LCFrameObservation, *, array_storage=None) -> LCFrameObservation:
    """Detach accepted-anchor state from producer aliases and make it read-only."""
    descriptor = np.array(observation.salad_descriptor, copy=True, order="C")
    image = (
        np.array(observation.preprocessed_image, copy=True, order="C")
        if array_storage is None
        else array_storage.copy(observation.preprocessed_image)
    )
    intrinsics = np.array(observation.intrinsics, copy=True, order="C")

    for value in (descriptor, image, intrinsics):
        value.setflags(write=False)

    return LCFrameObservation(
        accepted_ordinal=int(observation.accepted_ordinal),
        frame_id=int(observation.frame_id),
        raw_frame_idx=int(observation.raw_frame_idx),
        timestamp=float(observation.timestamp),
        frontend_window_id=int(observation.frontend_window_id),
        frontend_local_idx=int(observation.frontend_local_idx),
        salad_descriptor=descriptor,
        preprocessed_image=image,
        intrinsics=intrinsics,
    )
