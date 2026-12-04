"""Run-local, finalized event recordings for post-run visualization."""

from __future__ import annotations

import io
import json
import math
import struct
import threading
import time
import zipfile

import numpy as np


from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Callable,
    Iterable,
    TypeAlias,
)
from map2slam.io.recording.events import (
    AnchorObservationEvent,
    AnchorPoseEvent,
    AnchorPoseRevisionEvent,
    DenseProgressEvent,
    FrameDiagnosticsEvent,
    FrameLinkEvent,
    FrameStartedEvent,
    LoopDetectionEvent,
    PgoStateEvent,
    RecordingEndEvent,
    RuntimePhaseEvent,
    VisualizationEvent,
)


_MAGIC = b"M2SLAMR1"
_SPOOL_MAGIC = b"M2SPOOL1"
_LENGTH = struct.Struct("<Q")
_SPOOL_HEADER_LIMIT = 1024 * 1024
_SPOOL_ARRAY_LIMIT = 16
_RECORDING_QUEUE_ITEMS = 64
_RECORDING_QUEUE_BYTES = 128 * 1024 * 1024
RecordedEvent: TypeAlias = tuple[int, float, VisualizationEvent]


@dataclass(frozen=True)
class RecordingStats:
    """Parent-side evidence for the bounded non-coalescing recording FIFO."""

    accepted: int
    written: int
    rejected: int
    pending: int
    pending_high_water: int
    in_flight: int
    queued_bytes: int
    queued_bytes_high_water: int
    queue_capacity_items: int
    queue_capacity_bytes: int
    producer_wait_count: int
    producer_wait_seconds: float
    oversize_events: int
    max_event_bytes: int
    spool_bytes: int
    spool_seconds: float
    package_bytes: int
    package_seconds: float
    terminal_accepted: bool
    terminal_written: bool
    writer_error: str | None
    writer_alive: bool
    closed: bool


@dataclass
class _RecordingStreamAudit:
    pose_revision: int = 0
    pgo_revision: int = 0
    pose_frame_ids: list[int] = field(default_factory=list)
    pose_frame_id_set: set[int] = field(default_factory=set)
    pose_frame_ordinal: dict[int, int] = field(default_factory=dict)
    pose_timestamps: list[float] = field(default_factory=list)
    pose_anchor_ids: list[int] = field(default_factory=list)
    pose_anchor_id_set: set[int] = field(default_factory=set)
    last_pgo_frame_count: int = 0
    diagnostic_frame_ids: list[int] = field(default_factory=list)
    diagnostic_frame_id_set: set[int] = field(default_factory=set)
    diagnostic_timestamps: list[float] = field(default_factory=list)
    diagnostic_elapsed_by_id: dict[int, float] = field(default_factory=dict)
    started_frame_ids: list[int] = field(default_factory=list)
    started_frame_id_set: set[int] = field(default_factory=set)
    started_timestamps: list[float] = field(default_factory=list)
    started_elapsed_by_id: dict[int, float] = field(default_factory=dict)
    anchor_observation_ids: list[int] = field(default_factory=list)
    anchor_observation_id_set: set[int] = field(default_factory=set)
    loop_detection_revision: int = 0
    loop_detection_owners: dict[str, int] = field(default_factory=dict)
    runtime_phases: list[str] = field(default_factory=list)
    runtime_phase_elapsed: list[float] = field(default_factory=list)
    dense_progress: int | None = None
    dense_progress_elapsed: float | None = None

    def observe(self, event: VisualizationEvent, occurred_at: float) -> list[str]:
        issues: list[str] = []

        if isinstance(event, AnchorPoseEvent):
            if event.revision != self.pose_revision + 1:
                issues.append("anchor pose revision is not contiguous")

            if event.anchor_id in self.pose_frame_id_set:
                issues.append("anchor pose frame is duplicated")
            elif self.pose_frame_ids and event.anchor_id <= self.pose_frame_ids[-1]:
                issues.append("anchor pose frame population is not ordered")

            self.pose_revision = event.revision
            self.pose_frame_ordinal[event.anchor_id] = len(self.pose_frame_ids)
            self.pose_frame_ids.append(event.anchor_id)
            self.pose_frame_id_set.add(event.anchor_id)
            self.pose_timestamps.append(event.timestamp)
            self.pose_anchor_ids.append(event.anchor_id)
            self.pose_anchor_id_set.add(event.anchor_id)
        elif isinstance(event, FrameLinkEvent):
            if event.revision != self.pose_revision + 1:
                issues.append("frame link revision is not contiguous")

            if event.frame_id in self.pose_frame_id_set:
                issues.append("frame link identity is duplicated")
            elif self.pose_frame_ids and event.frame_id <= self.pose_frame_ids[-1]:
                issues.append("frame link population is not ordered")

            if event.anchor_id not in self.pose_anchor_id_set:
                issues.append("frame link references an unknown anchor")

            self.pose_revision = event.revision
            self.pose_frame_ordinal[event.frame_id] = len(self.pose_frame_ids)
            self.pose_frame_ids.append(event.frame_id)
            self.pose_frame_id_set.add(event.frame_id)
            self.pose_timestamps.append(event.timestamp)
        elif isinstance(event, AnchorPoseRevisionEvent):
            if event.revision != self.pose_revision + 1:
                issues.append("anchor pose revision is not contiguous")

            if not set(event.anchor_ids) <= self.pose_anchor_id_set:
                issues.append("anchor pose revision references an unknown anchor")

            self.pose_revision = event.revision
        elif isinstance(event, PgoStateEvent):
            if event.revision != self.pose_revision + 1:
                issues.append("PGO state revision is not contiguous")

            if event.pgo_revision <= self.pgo_revision:
                issues.append("PGO revision is stale or duplicated")

            if not (
                self.last_pgo_frame_count
                <= event.frame_count
                <= len(self.pose_frame_ids)
            ):
                issues.append("PGO finalized-frame prefix is invalid")

            expected_anchors = [
                anchor_id
                for anchor_id in self.pose_anchor_ids
                if self.pose_frame_ordinal[anchor_id] < event.frame_count
            ]
            if list(event.anchor_ids) != expected_anchors:
                issues.append("PGO anchors differ from the finalized-frame prefix")

            active_owners = {
                owner for owner, _first, _second in event.active_loop_edges
            }
            if not active_owners <= set(self.loop_detection_owners):
                issues.append("PGO state activates an unknown loop detection")

            if not set(event.evaluated_loop_owners) <= set(
                self.loop_detection_owners
            ):
                issues.append("PGO state evaluates an unknown loop detection")

            if event.evaluated_loop_detection_revision > self.loop_detection_revision:
                issues.append("PGO state evaluates a future loop detection")

            self.pose_revision = event.revision
            self.pgo_revision = event.pgo_revision
            self.last_pgo_frame_count = event.frame_count
        elif isinstance(event, FrameStartedEvent):
            if event.frame_id in self.started_frame_id_set:
                issues.append(f"duplicate frame start for frame {event.frame_id}")

            self.started_frame_ids.append(event.frame_id)
            self.started_frame_id_set.add(event.frame_id)
            self.started_timestamps.append(event.timestamp)
            self.started_elapsed_by_id[event.frame_id] = occurred_at
        elif isinstance(event, FrameDiagnosticsEvent):
            if event.frame_id in self.diagnostic_frame_id_set:
                issues.append(f"duplicate diagnostics for frame {event.frame_id}")

            self.diagnostic_frame_ids.append(event.frame_id)
            self.diagnostic_frame_id_set.add(event.frame_id)
            self.diagnostic_timestamps.append(event.timestamp)
            self.diagnostic_elapsed_by_id[event.frame_id] = occurred_at
        elif isinstance(event, AnchorObservationEvent):
            if event.anchor_id in self.anchor_observation_id_set:
                issues.append(f"duplicate observation for keyframe {event.anchor_id}")

            self.anchor_observation_ids.append(event.anchor_id)
            self.anchor_observation_id_set.add(event.anchor_id)
        elif isinstance(event, LoopDetectionEvent):
            if (
                event.detection_revision <= self.loop_detection_revision
                or event.owner in self.loop_detection_owners
            ):
                issues.append("loop detection identity is stale or duplicated")

            self.loop_detection_revision = event.detection_revision
            self.loop_detection_owners[event.owner] = event.detection_revision
        elif isinstance(event, RuntimePhaseEvent):
            self.runtime_phases.append(event.phase)
            self.runtime_phase_elapsed.append(occurred_at)
        elif isinstance(event, DenseProgressEvent):
            if not self.runtime_phases or self.runtime_phases[-1] != "dense_optimization":
                issues.append("dense progress is outside the Dense phase")
            elif occurred_at < self.runtime_phase_elapsed[-1]:
                issues.append("dense progress precedes the Dense phase")

            if self.dense_progress is None:
                if event.percent != 0:
                    issues.append("dense progress must start at zero")
            elif event.percent < self.dense_progress:
                issues.append("dense progress moved backwards")

            if (
                self.dense_progress_elapsed is not None
                and occurred_at < self.dense_progress_elapsed
            ):
                issues.append("dense progress clock moved backwards")

            self.dense_progress = event.percent
            self.dense_progress_elapsed = occurred_at

        return issues

    def terminal_issues(self) -> list[str]:
        issues: list[str] = []
        expected_phases = (
            "initialization",
            "tracking",
            "dense_optimization",
            "complete",
        )
        online_phases = ("initialization", "tracking", "complete")

        if tuple(self.runtime_phases) not in (expected_phases, online_phases):
            issues.append("runtime phase sequence is incomplete or invalid")

        if any(
            later < earlier
            for earlier, later in zip(
                self.runtime_phase_elapsed,
                self.runtime_phase_elapsed[1:],
            )
        ):
            issues.append("runtime phase clock moved backwards")

        if self.runtime_phase_elapsed and self.runtime_phase_elapsed[0] != 0.0:
            issues.append("initialization phase must start at wall-clock zero")

        if self.dense_progress is not None:
            if self.dense_progress != 100:
                issues.append("dense progress did not finish at 100")
            if (
                self.runtime_phases[-1:] == ["complete"]
                and self.dense_progress_elapsed > self.runtime_phase_elapsed[-1]
            ):
                issues.append("dense progress follows completion")

        if self.last_pgo_frame_count != len(self.pose_frame_ids):
            issues.append("terminal PGO state does not cover every published frame")

        if tuple(self.started_frame_ids) != tuple(self.diagnostic_frame_ids):
            issues.append("frame-start population does not exactly match diagnostics")

        if not np.array_equal(
            self.started_timestamps,
            self.diagnostic_timestamps,
        ):
            issues.append("frame-start timestamps do not exactly match diagnostics")

        if any(
            self.diagnostic_elapsed_by_id.get(frame_id, -1.0) < started_at
            for frame_id, started_at in self.started_elapsed_by_id.items()
        ):
            issues.append("frame diagnostics precede their processing start")

        if tuple(self.diagnostic_frame_ids) != tuple(self.pose_frame_ids):
            issues.append("diagnostics population does not exactly match pose frames")

        if not np.array_equal(
            self.diagnostic_timestamps,
            self.pose_timestamps,
        ):
            issues.append("diagnostics timestamps do not exactly match pose timestamps")

        if self.anchor_observation_ids != self.pose_anchor_ids:
            issues.append("observations population does not exactly match pose anchors")

        return issues


def _metadata_array(value: dict[str, Any]) -> np.ndarray:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return np.frombuffer(payload, dtype=np.uint8)


def _json_int(value: Any, name: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    return value


def _json_float(value: Any, name: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a number")

    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be finite")

    return result


def _json_string(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


def _json_int_list(value: Any, name: str) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")

    return tuple(_json_int(item, f"{name} item") for item in value)


def _json_string_list(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")

    return tuple(_json_string(item, f"{name} item") for item in value)


def _json_edges(
    value: Any,
    name: str,
    *,
    width: int,
) -> tuple[tuple[Any, ...], ...]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")

    edges = []
    for edge in value:
        if not isinstance(edge, list) or len(edge) != width:
            raise ValueError(f"{name} entries must contain {width} values")

        owner = _json_string(edge[0], f"{name} owner")
        integers = tuple(_json_int(item, f"{name} integer") for item in edge[1:])
        edges.append((owner, *integers))

    return tuple(edges)


def _validate_npz_members(payload: bytes) -> None:
    """Reject array headers that do not match their ZIP member sizes."""
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = archive.namelist()
        if not names or len(names) != len(set(names)):
            raise ValueError("recording event archive has duplicate or missing members")

        for info in archive.infolist():
            if not info.filename.endswith(".npy") or "/" in info.filename:
                raise ValueError("recording event archive contains an invalid member")

            with archive.open(info) as member:
                version = np.lib.format.read_magic(member)
                if version == (1, 0):
                    shape, _fortran_order, dtype = np.lib.format.read_array_header_1_0(
                        member
                    )
                elif version == (2, 0):
                    shape, _fortran_order, dtype = np.lib.format.read_array_header_2_0(
                        member
                    )
                else:
                    raise ValueError(f"unsupported NPY header version: {version}")

                dtype = np.dtype(dtype)
                if dtype.hasobject:
                    raise ValueError("recording arrays cannot contain Python objects")

                expected_size = member.tell() + math.prod(shape) * dtype.itemsize
                if expected_size != info.file_size:
                    raise ValueError(
                        f"recording array size does not match its header: {info.filename}"
                    )


def _event_parts(
    event: VisualizationEvent,
    sequence: int,
    occurred_at: float,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    if type(sequence) is not int or sequence < 1:
        raise ValueError("recording sequence must be a positive integer")

    occurred_at = float(occurred_at)
    if not np.isfinite(occurred_at) or occurred_at < 0:
        raise ValueError("event occurrence time must be finite and non-negative")

    metadata: dict[str, Any] = {
        "sequence": int(sequence),
        "occurred_at": occurred_at,
    }
    arrays: dict[str, np.ndarray] = {}

    if isinstance(event, FrameStartedEvent):
        metadata.update(
            type="frame_started",
            frame_id=event.frame_id,
            timestamp=event.timestamp,
        )
    elif isinstance(event, FrameDiagnosticsEvent):
        metadata.update(
            type="frame",
            frame_id=event.frame_id,
            timestamp=event.timestamp,
        )
        arrays.update(
            rgb=event.rgb,
            depth=event.depth,
            confidence=event.confidence,
        )
    elif isinstance(event, AnchorObservationEvent):
        metadata.update(
            type="anchor",
            anchor_id=event.anchor_id,
            timestamp=event.timestamp,
        )
        arrays.update(
            intrinsics=event.intrinsics,
            rgb=event.rgb,
            depth=event.depth,
            confidence=event.confidence,
        )
    elif isinstance(event, AnchorPoseEvent):
        metadata.update(
            type="anchor_pose",
            revision=event.revision,
            anchor_id=event.anchor_id,
            timestamp=event.timestamp,
        )
        arrays.update(raw_pose_c2w=event.raw_pose_c2w)
    elif isinstance(event, FrameLinkEvent):
        metadata.update(
            type="frame_link",
            revision=event.revision,
            frame_id=event.frame_id,
            timestamp=event.timestamp,
            anchor_id=event.anchor_id,
        )
        arrays.update(pose_c2a=event.pose_c2a)
    elif isinstance(event, AnchorPoseRevisionEvent):
        metadata.update(
            type="anchor_pose_revision",
            revision=event.revision,
            anchor_ids=event.anchor_ids,
        )
        arrays.update(raw_poses_c2w=event.raw_poses_c2w)
    elif isinstance(event, PgoStateEvent):
        metadata.update(
            type="pgo_state",
            revision=event.revision,
            pgo_revision=event.pgo_revision,
            frame_count=event.frame_count,
            anchor_ids=event.anchor_ids,
            active_loop_edges=event.active_loop_edges,
            selection_revision=event.selection_revision,
            evaluated_loop_detection_revision=(
                event.evaluated_loop_detection_revision
            ),
            evaluated_loop_owners=event.evaluated_loop_owners,
        )
        arrays.update(anchor_matrices=event.anchor_matrices)
    elif isinstance(event, LoopDetectionEvent):
        metadata.update(
            type="loop_detection",
            detection_revision=event.detection_revision,
            owner=event.owner,
            first_frame_id=event.first_frame_id,
            second_frame_id=event.second_frame_id,
        )
    elif isinstance(event, RuntimePhaseEvent):
        metadata.update(type="runtime_phase", phase=event.phase)
    elif isinstance(event, DenseProgressEvent):
        metadata.update(type="dense_progress", percent=event.percent)
    else:
        raise TypeError("terminal events are control messages")

    return metadata, arrays


def _encode_event_parts(
    metadata: dict[str, Any],
    arrays: dict[str, np.ndarray],
) -> bytes:
    stream = io.BytesIO()
    values = {"metadata": _metadata_array(metadata), **arrays}

    with zipfile.ZipFile(
        stream,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=1,
        allowZip64=True,
    ) as archive:
        for name, value in values.items():
            member = io.BytesIO()
            np.lib.format.write_array(member, np.asarray(value), allow_pickle=False)
            archive.writestr(f"{name}.npy", member.getbuffer())

    return stream.getvalue()


def _encode_event(
    event: VisualizationEvent,
    sequence: int,
    occurred_at: float,
) -> bytes:
    metadata, arrays = _event_parts(event, sequence, occurred_at)
    return _encode_event_parts(metadata, arrays)


def _event_size_bytes(event: VisualizationEvent) -> int:
    """Estimate owned payload bytes without copying event arrays."""
    metadata, arrays = _event_parts(event, 1, 0.0)
    metadata_bytes = len(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )

    return metadata_bytes + sum(int(array.nbytes) for array in arrays.values())


def _write_all(stream, payload: bytes | memoryview) -> None:
    """Write one complete block or fail without reporting success."""
    view = memoryview(payload).cast("B")

    while view:
        written = stream.write(view)
        if written is None or written <= 0:
            raise OSError("recording stream write made no progress")

        view = view[written:]


def _write_spool_event(
    stream,
    metadata: dict[str, Any],
    arrays: dict[str, np.ndarray],
) -> int:
    descriptors = []
    contiguous: list[np.ndarray] = []
    for name, value in arrays.items():
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise ValueError("recording spool arrays cannot contain Python objects")

        if not array.flags.c_contiguous:
            array = np.ascontiguousarray(array)

        descriptors.append(
            {
                "name": name,
                "dtype": array.dtype.str,
                "shape": list(array.shape),
                "nbytes": int(array.nbytes),
            }
        )
        contiguous.append(array)

    header = json.dumps(
        {"metadata": metadata, "arrays": descriptors},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    if not header or len(header) > _SPOOL_HEADER_LIMIT:
        raise ValueError("recording spool header is invalid")

    _write_all(stream, _LENGTH.pack(len(header)))
    _write_all(stream, header)
    written = _LENGTH.size + len(header)
    for array in contiguous:
        if array.nbytes == 0:
            continue

        payload = memoryview(array).cast("B")
        _write_all(stream, payload)
        written += len(payload)

    return written


def _iter_spool(path: Path) -> Iterable[tuple[dict[str, Any], dict[str, np.ndarray]]]:
    size = path.stat().st_size
    with path.open("rb") as stream:
        if stream.read(len(_SPOOL_MAGIC)) != _SPOOL_MAGIC:
            raise ValueError("invalid recording spool header")

        while True:
            prefix = stream.read(_LENGTH.size)
            if not prefix:
                return
            if len(prefix) != _LENGTH.size:
                raise ValueError("truncated recording spool length")

            header_length = _LENGTH.unpack(prefix)[0]
            remaining = size - stream.tell()
            if (
                header_length == 0
                or header_length > _SPOOL_HEADER_LIMIT
                or header_length > remaining
            ):
                raise ValueError("invalid recording spool header length")

            header = stream.read(header_length)

            if len(header) != header_length:
                raise ValueError("truncated recording spool header")

            value = json.loads(header.decode("utf-8"))

            if not isinstance(value, dict) or set(value) != {"metadata", "arrays"}:
                raise ValueError("recording spool header fields are invalid")

            metadata = value["metadata"]
            descriptors = value["arrays"]

            if not isinstance(metadata, dict) or not isinstance(descriptors, list):
                raise ValueError("recording spool metadata is invalid")

            if len(descriptors) > _SPOOL_ARRAY_LIMIT:
                raise ValueError("recording spool has too many arrays")

            arrays: dict[str, np.ndarray] = {}
            for descriptor in descriptors:
                if not isinstance(descriptor, dict) or set(descriptor) != {
                    "name",
                    "dtype",
                    "shape",
                    "nbytes",
                }:
                    raise ValueError("recording spool array descriptor is invalid")

                name = descriptor["name"]
                dtype_name = descriptor["dtype"]
                shape = descriptor["shape"]
                nbytes = descriptor["nbytes"]

                if (
                    not isinstance(name, str)
                    or not name
                    or name in arrays
                    or not isinstance(dtype_name, str)
                    or not isinstance(shape, list)
                    or any(type(item) is not int or item < 0 for item in shape)
                    or type(nbytes) is not int
                    or nbytes < 0
                ):
                    raise ValueError("recording spool array identity is invalid")

                dtype = np.dtype(dtype_name)
                if dtype.hasobject:
                    raise ValueError("recording spool arrays cannot contain objects")

                expected = math.prod(shape) * dtype.itemsize
                remaining = size - stream.tell()
                if nbytes != expected or nbytes > remaining:
                    raise ValueError("recording spool array length is invalid")

                array = np.empty(tuple(shape), dtype=dtype, order="C")
                if nbytes:
                    payload = memoryview(array).cast("B")
                    if stream.readinto(payload) != nbytes:
                        raise ValueError("truncated recording spool array")

                arrays[name] = array

            yield metadata, arrays


def _decode_event(payload: bytes) -> RecordedEvent:
    _validate_npz_members(payload)

    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].tobytes().decode("utf-8"))

        if not isinstance(metadata, dict):
            raise ValueError("recording event metadata must be an object")

        sequence = _json_int(metadata.get("sequence"), "sequence")
        occurred_at = _json_float(metadata.get("occurred_at"), "occurred_at")
        kind = _json_string(metadata.get("type"), "type")
        common = {"sequence", "occurred_at", "type"}

        if kind == "frame_started":
            if set(metadata) != common | {"frame_id", "timestamp"}:
                raise ValueError("frame-start event metadata fields are invalid")

            expected_arrays = {"metadata"}

            event: VisualizationEvent = FrameStartedEvent(
                _json_int(metadata["frame_id"], "frame_id"),
                _json_float(metadata["timestamp"], "timestamp"),
            )
        elif kind == "frame":
            if set(metadata) != common | {"frame_id", "timestamp"}:
                raise ValueError("frame event metadata fields are invalid")

            expected_arrays = {"metadata", "rgb", "depth", "confidence"}

            event = FrameDiagnosticsEvent(
                _json_int(metadata["frame_id"], "frame_id"),
                _json_float(metadata["timestamp"], "timestamp"),
                archive["rgb"],
                archive["depth"],
                archive["confidence"],
            )
        elif kind == "anchor":
            if set(metadata) != common | {"anchor_id", "timestamp"}:
                raise ValueError("anchor event metadata fields are invalid")

            expected_arrays = {
                "metadata",
                "intrinsics",
                "rgb",
                "depth",
                "confidence",
            }

            event = AnchorObservationEvent(
                _json_int(metadata["anchor_id"], "anchor_id"),
                _json_float(metadata["timestamp"], "timestamp"),
                archive["intrinsics"],
                archive["rgb"],
                archive["depth"],
                archive["confidence"],
            )
        elif kind == "anchor_pose":
            if set(metadata) != common | {
                "revision",
                "anchor_id",
                "timestamp",
            }:
                raise ValueError("anchor pose event metadata fields are invalid")

            expected_arrays = {"metadata", "raw_pose_c2w"}

            event = AnchorPoseEvent(
                _json_int(metadata["revision"], "revision"),
                _json_int(metadata["anchor_id"], "anchor_id"),
                _json_float(metadata["timestamp"], "timestamp"),
                archive["raw_pose_c2w"],
            )
        elif kind == "frame_link":
            if set(metadata) != common | {
                "revision",
                "frame_id",
                "timestamp",
                "anchor_id",
            }:
                raise ValueError("frame link event metadata fields are invalid")

            expected_arrays = {"metadata", "pose_c2a"}

            event = FrameLinkEvent(
                _json_int(metadata["revision"], "revision"),
                _json_int(metadata["frame_id"], "frame_id"),
                _json_float(metadata["timestamp"], "timestamp"),
                _json_int(metadata["anchor_id"], "anchor_id"),
                archive["pose_c2a"],
            )
        elif kind == "anchor_pose_revision":
            if set(metadata) != common | {"revision", "anchor_ids"}:
                raise ValueError(
                    "anchor pose revision event metadata fields are invalid"
                )

            expected_arrays = {"metadata", "raw_poses_c2w"}

            event = AnchorPoseRevisionEvent(
                _json_int(metadata["revision"], "revision"),
                _json_int_list(metadata["anchor_ids"], "anchor_ids"),
                archive["raw_poses_c2w"],
            )
        elif kind == "pgo_state":
            if set(metadata) != common | {
                "revision",
                "pgo_revision",
                "frame_count",
                "anchor_ids",
                "active_loop_edges",
                "selection_revision",
                "evaluated_loop_detection_revision",
                "evaluated_loop_owners",
            }:
                raise ValueError("PGO state event metadata fields are invalid")

            expected_arrays = {"metadata", "anchor_matrices"}

            event = PgoStateEvent(
                revision=_json_int(metadata["revision"], "revision"),
                pgo_revision=_json_int(
                    metadata["pgo_revision"],
                    "pgo_revision",
                ),
                frame_count=_json_int(metadata["frame_count"], "frame_count"),
                anchor_ids=_json_int_list(metadata["anchor_ids"], "anchor_ids"),
                anchor_matrices=archive["anchor_matrices"],
                active_loop_edges=_json_edges(
                    metadata["active_loop_edges"],
                    "active_loop_edges",
                    width=3,
                ),
                selection_revision=_json_int(
                    metadata["selection_revision"],
                    "selection_revision",
                ),
                evaluated_loop_detection_revision=_json_int(
                    metadata["evaluated_loop_detection_revision"],
                    "evaluated_loop_detection_revision",
                ),
                evaluated_loop_owners=_json_string_list(
                    metadata["evaluated_loop_owners"],
                    "evaluated_loop_owners",
                ),
            )
        elif kind == "loop_detection":
            if set(metadata) != common | {
                "detection_revision",
                "owner",
                "first_frame_id",
                "second_frame_id",
            }:
                raise ValueError("loop detection metadata fields are invalid")

            expected_arrays = {"metadata"}

            event = LoopDetectionEvent(
                _json_int(metadata["detection_revision"], "detection_revision"),
                _json_string(metadata["owner"], "owner"),
                _json_int(metadata["first_frame_id"], "first_frame_id"),
                _json_int(metadata["second_frame_id"], "second_frame_id"),
            )
        elif kind == "dense_progress":
            if set(metadata) != common | {"percent"}:
                raise ValueError("dense progress metadata fields are invalid")

            expected_arrays = {"metadata"}
            event = DenseProgressEvent(_json_int(metadata["percent"], "percent"))
        elif kind == "runtime_phase":
            if set(metadata) != common | {"phase"}:
                raise ValueError("runtime phase metadata fields are invalid")

            expected_arrays = {"metadata"}

            event = RuntimePhaseEvent(_json_string(metadata["phase"], "phase"))
        else:
            raise ValueError(f"unsupported recording event type: {kind!r}")

        if set(archive.files) != expected_arrays:
            raise ValueError(f"{kind} event array fields are invalid")

    return sequence, occurred_at, event


class RecordingWriter:
    """Spool raw events during runtime and package them only after capture."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=False)

        self._events_path = self.path / "events.bin"
        self._events_temporary = self.path / "events.bin.tmp"
        self._spool_path = self.path / ".events.raw"

        self._stream = self._spool_path.open("xb")
        _write_all(self._stream, _SPOOL_MAGIC)

        self._count = 0
        self._closed = False
        self._finalized = False
        self._lock = threading.Lock()
        self._audit = _RecordingStreamAudit()
        self._stream_issues: list[str] = []
        self._spool_bytes = len(_SPOOL_MAGIC)
        self._spool_seconds = 0.0

        self._package_bytes = 0
        self._package_seconds = 0.0

    @property
    def event_count(self) -> int:
        with self._lock:
            return self._count

    def write_event(
        self,
        event: VisualizationEvent,
        sequence: int,
        occurred_at: float,
    ) -> None:
        occurred_at = float(occurred_at)
        metadata, arrays = _event_parts(event, sequence, occurred_at)
        started = time.perf_counter()

        with self._lock:
            if self._closed:
                raise RuntimeError("recording is already finalized")

            expected = self._count + 1
            if int(sequence) != expected:
                raise ValueError(
                    f"recording sequence gap: expected {expected}, got {sequence}"
                )

            written = _write_spool_event(self._stream, metadata, arrays)
            self._count = expected
            self._spool_bytes += written
            self._spool_seconds += time.perf_counter() - started

            self._stream_issues.extend(self._audit.observe(event, occurred_at))

    def finalize(
        self,
        terminal: RecordingEndEvent,
        recording: RecordingStats,
    ) -> dict[str, Any]:
        with self._lock:
            if self._finalized:
                return json.loads((self.path / "recording.json").read_text())

            if self._closed:
                raise RuntimeError("recording spool was closed without finalization")

            self._stream.flush()
            self._stream.close()
            self._closed = True
            count = self._count

        expected = terminal.expected_data_events
        issues: list[str] = []
        if terminal.reason != "completed":
            issues.append(f"terminal reason is {terminal.reason!r}")

        if expected != count:
            issues.append(f"terminal fence expected {expected} events, recording has {count}")

        if recording.accepted != expected or recording.written != count:
            issues.append("recording FIFO counters do not match the terminal fence")

        if recording.rejected:
            issues.append(f"recording FIFO rejected {recording.rejected} events")

        if recording.writer_error is not None:
            issues.append(f"recording writer failed: {recording.writer_error}")

        if recording.writer_alive:
            issues.append("recording writer did not stop")

        if not recording.terminal_written or not recording.terminal_accepted:
            issues.append("recording terminal fence was not written")

        if recording.pending or recording.in_flight or not recording.closed:
            issues.append("recording FIFO is not fully drained and closed")

        issues.extend(self._stream_issues)
        issues.extend(self._audit.terminal_issues())

        if issues:
            raise ValueError("Recording finalization failed: " + "; ".join(issues))

        package_started = time.perf_counter()
        packaged = 0
        try:
            with self._events_temporary.open("xb") as stream:
                _write_all(stream, _MAGIC)
                for metadata, arrays in _iter_spool(self._spool_path):
                    payload = _encode_event_parts(metadata, arrays)
                    _validate_npz_members(payload)

                    sequence = _json_int(metadata.get("sequence"), "sequence")
                    packaged += 1
                    if sequence != packaged:
                        raise ValueError("recording spool sequence is not contiguous")

                    _write_all(stream, _LENGTH.pack(len(payload)))
                    _write_all(stream, payload)

                stream.flush()

            if packaged != count:
                raise ValueError("recording spool event count differs from capture")

            self._events_temporary.replace(self._events_path)
            self._package_bytes = self._events_path.stat().st_size
            self._package_seconds = time.perf_counter() - package_started
        except BaseException:
            self._events_temporary.unlink(missing_ok=True)
            self._events_path.unlink(missing_ok=True)
            raise

        completion = {"event_count": count}
        target = self.path / "recording.json"
        temporary = self.path / "recording.json.tmp"
        try:
            temporary.write_text(json.dumps(completion, indent=2) + "\n")
            temporary.replace(target)
            self._spool_path.unlink()
        except BaseException:
            temporary.unlink(missing_ok=True)
            target.unlink(missing_ok=True)
            self._events_path.unlink(missing_ok=True)
            raise

        with self._lock:
            self._finalized = True

        return completion

    def abort(self, detail: str) -> None:
        """Close an unsuccessful stream and remove all writer-owned files."""
        del detail
        with self._lock:
            if not self._closed:
                self._stream.close()
                self._closed = True

        for path in (
            self._spool_path,
            self._events_temporary,
            self._events_path,
            self.path / "recording.json.tmp",
            self.path / "recording.json",
        ):
            path.unlink(missing_ok=True)

    def telemetry(self) -> dict[str, float | int]:
        with self._lock:
            return {
                "spool_bytes": self._spool_bytes,
                "spool_seconds": self._spool_seconds,
                "package_bytes": self._package_bytes,
                "package_seconds": self._package_seconds,
            }


class RecordingDispatcher:
    """Write every event through a bounded, backpressured FIFO."""

    def __init__(
        self,
        writer: RecordingWriter,
        *,
        capacity_items: int = _RECORDING_QUEUE_ITEMS,
        capacity_bytes: int = _RECORDING_QUEUE_BYTES,
    ) -> None:
        if capacity_items < 1 or capacity_bytes < 1:
            raise ValueError("recording queue capacities must be positive")

        self.writer = writer
        self._capacity_items = int(capacity_items)
        self._capacity_bytes = int(capacity_bytes)
        self._condition = threading.Condition()
        self._pending: deque[tuple[VisualizationEvent, int, float, int]] = deque()
        self._pending_bytes = 0
        self._in_flight = 0
        self._in_flight_bytes = 0
        self._accepted = 0
        self._accepted_state = 0
        self._accepted_geometry = 0
        self._written = 0
        self._rejected = 0
        self._pending_high_water = 0
        self._queued_bytes_high_water = 0
        self._producer_wait_count = 0
        self._producer_wait_seconds = 0.0
        self._oversize_events = 0
        self._max_event_bytes = 0
        self._terminal_accepted = False
        self._terminal_written = False
        self._writer_error: str | None = None
        self._closed = False
        self._terminal: RecordingEndEvent | None = None
        self._thread = threading.Thread(
            target=self._writer_main,
            name="visualization-recording-writer",
            daemon=True,
        )

        self._thread.start()

    def submit(self, event: VisualizationEvent, *, occurred_at: float) -> bool:
        """Accept an event, applying observable backpressure at fixed bounds."""
        if isinstance(event, RecordingEndEvent):
            raise TypeError("recording terminal fences are created by close()")

        occurred_at = float(occurred_at)
        if not np.isfinite(occurred_at) or occurred_at < 0:
            raise ValueError("event occurrence time must be finite and non-negative")

        event_bytes = _event_size_bytes(event)

        waited = False
        wait_started = time.perf_counter()
        with self._condition:
            while (
                not self._closed
                and self._writer_error is None
                and not self._has_capacity(event_bytes)
            ):
                waited = True
                self._condition.wait(timeout=0.1)

            if waited:
                self._producer_wait_count += 1
                self._producer_wait_seconds += time.perf_counter() - wait_started

            if self._closed or self._writer_error is not None:
                self._rejected += 1
                return False

            self._accepted += 1
            if isinstance(event, AnchorObservationEvent):
                self._accepted_geometry += 1
            else:
                self._accepted_state += 1
            self._pending.append(
                (event, self._accepted, occurred_at, event_bytes)
            )
            self._pending_bytes += event_bytes
            if event_bytes > self._capacity_bytes:
                self._oversize_events += 1
            self._max_event_bytes = max(self._max_event_bytes, event_bytes)

            queued_items = len(self._pending) + self._in_flight
            queued_bytes = self._pending_bytes + self._in_flight_bytes
            self._pending_high_water = max(
                self._pending_high_water, queued_items
            )
            self._queued_bytes_high_water = max(
                self._queued_bytes_high_water,
                queued_bytes,
            )

            self._condition.notify()
            return True

    def _has_capacity(self, event_bytes: int) -> bool:
        queued_items = len(self._pending) + self._in_flight
        queued_bytes = self._pending_bytes + self._in_flight_bytes
        if event_bytes > self._capacity_bytes:
            return queued_items == 0
        return (
            queued_items < self._capacity_items
            and queued_bytes + event_bytes <= self._capacity_bytes
        )

    def close(
        self,
        *,
        reason: str,
        detail: str,
        timeout: float | None,
    ) -> RecordingEndEvent:
        """Fence accepted records and wait for the requested shutdown mode."""
        with self._condition:
            if not self._terminal_accepted:
                self._closed = True
                self._terminal_accepted = True
                self._terminal = RecordingEndEvent(
                    reason=reason,
                    detail=detail,
                    expected_state_events=self._accepted_state,
                    expected_geometry_events=self._accepted_geometry,
                )
                self._condition.notify_all()
            terminal = self._terminal

        assert terminal is not None

        if timeout is None:
            self._thread.join()
        else:
            self._thread.join(timeout=max(0.0, float(timeout)))

        with self._condition:
            if self._thread.is_alive() and self._writer_error is None:
                self._writer_error = "recording writer drain timed out"

        return terminal

    def snapshot(self) -> RecordingStats:
        writer_telemetry = (
            self.writer.telemetry()
            if hasattr(self.writer, "telemetry")
            else {
                "spool_bytes": 0,
                "spool_seconds": 0.0,
                "package_bytes": 0,
                "package_seconds": 0.0,
            }
        )

        with self._condition:
            return RecordingStats(
                accepted=self._accepted,
                written=self._written,
                rejected=self._rejected,
                pending=len(self._pending),
                pending_high_water=self._pending_high_water,
                in_flight=self._in_flight,
                queued_bytes=self._pending_bytes + self._in_flight_bytes,
                queued_bytes_high_water=self._queued_bytes_high_water,
                queue_capacity_items=self._capacity_items,
                queue_capacity_bytes=self._capacity_bytes,
                producer_wait_count=self._producer_wait_count,
                producer_wait_seconds=self._producer_wait_seconds,
                oversize_events=self._oversize_events,
                max_event_bytes=self._max_event_bytes,
                spool_bytes=int(writer_telemetry["spool_bytes"]),
                spool_seconds=float(writer_telemetry["spool_seconds"]),
                package_bytes=int(writer_telemetry["package_bytes"]),
                package_seconds=float(writer_telemetry["package_seconds"]),
                terminal_accepted=self._terminal_accepted,
                terminal_written=self._terminal_written,
                writer_error=self._writer_error,
                writer_alive=self._thread.is_alive(),
                closed=self._closed,
            )

    def _writer_main(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._pending or self._closed)
                if self._pending:
                    item = self._pending.popleft()
                    event_bytes = item[3]
                    self._pending_bytes -= event_bytes
                    self._in_flight += 1
                    self._in_flight_bytes += event_bytes
                elif self._closed:
                    self._terminal_written = self._writer_error is None
                    return
                else:  # pragma: no cover - guarded by wait_for.
                    continue

            event, sequence, occurred_at, event_bytes = item

            try:
                self.writer.write_event(event, sequence, occurred_at)
            except BaseException as exc:
                with self._condition:
                    if self._writer_error is None:
                        self._writer_error = f"{type(exc).__name__}: {exc}"

                    self._pending.clear()
                    self._pending_bytes = 0
                    self._in_flight -= 1
                    self._in_flight_bytes -= event_bytes
                    self._closed = True
                    self._condition.notify_all()

                return

            with self._condition:
                self._in_flight -= 1
                self._in_flight_bytes -= event_bytes
                self._written += 1
                self._condition.notify_all()


class VisualizationRecording:
    """Fully validated event stream, optionally decoded again for lazy playback."""

    def __init__(
        self,
        path: Path,
        events: Iterable[RecordedEvent] | None,
        completion: dict[str, Any],
        audit: _RecordingStreamAudit,
    ) -> None:
        self.path = path
        self._events = None if events is None else tuple(events)
        self.completion = completion
        self.decoded_event_count = completion["event_count"]
        self._audit = audit
        self.complete = True

    @property
    def events(self) -> tuple[RecordedEvent, ...]:
        """Materialize events for small recordings."""
        if self._events is None:
            self._events = tuple(self.iter_events())
        return self._events

    def iter_events(self) -> Iterable[RecordedEvent]:
        """Stream every payload when the recording was opened in lazy mode."""
        if self._events is not None:
            return iter(self._events)
        return _iter_event_stream(self.path)


def audit_recording(
    recording: VisualizationRecording,
    trajectory: Any,
    keyframes: Any,
) -> None:
    """Require exact final-result populations after dense results are available.

    Result objects supply frame_ids and timestamps; no online pipeline imports
    or pose equality is required because final dense poses may differ.
    """
    audit = recording._audit

    if not np.array_equal(audit.diagnostic_frame_ids, trajectory.frame_ids):
        raise ValueError("Recording diagnostics frame IDs differ from final trajectory")

    if not np.array_equal(audit.diagnostic_timestamps, trajectory.timestamps):
        raise ValueError("Recording diagnostics timestamps differ from final trajectory")

    if not np.array_equal(audit.anchor_observation_ids, keyframes.frame_ids):
        raise ValueError("Recording observation IDs differ from final keyframes")


def _iter_event_stream(root: Path) -> Iterable[RecordedEvent]:
    with (root / "events.bin").open("rb") as stream:
        if stream.read(len(_MAGIC)) != _MAGIC:
            raise ValueError("invalid recording header")

        while True:
            prefix = stream.read(_LENGTH.size)
            if not prefix:
                return
            if len(prefix) != _LENGTH.size:
                raise ValueError("truncated event length")

            length = _LENGTH.unpack(prefix)[0]
            remaining = (root / "events.bin").stat().st_size - stream.tell()
            if length == 0 or length > remaining:
                raise ValueError("invalid or truncated event payload length")

            payload = stream.read(length)

            if len(payload) != length:
                raise ValueError("truncated event payload")

            yield _decode_event(payload)


def read_recording(
    path: str | Path,
    *,
    lazy: bool = False,
    observer: Callable[[RecordedEvent], None] | None = None,
) -> VisualizationRecording:
    """Audit every event, optionally collecting derived state in the same pass.

    Observers must not publish results until this function succeeds. Lazy mode
    retains audit metadata only, so image payloads can be released immediately.
    """
    root = Path(path)

    try:
        completion = json.loads((root / "recording.json").read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"Recording completion record unavailable: {exc}") from exc

    if (
        not isinstance(completion, dict)
        or set(completion) != {"event_count"}
        or type(completion["event_count"]) is not int
        or completion["event_count"] < 1
    ):
        raise ValueError("Invalid recording completion record")

    events: list[RecordedEvent] | None = [] if not lazy else None
    audit = _RecordingStreamAudit()
    count = 0
    issues: list[str] = []
    try:
        for sequence, occurred_at, event in _iter_event_stream(root):
            count += 1
            if sequence != count:
                issues.append("event sequence is not contiguous")

            if not np.isfinite(occurred_at) or occurred_at < 0:
                issues.append("event occurrence time is invalid")

            issues.extend(audit.observe(event, occurred_at))

            if observer is not None:
                observer((sequence, occurred_at, event))

            if events is not None:
                events.append((sequence, occurred_at, event))
    except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile) as exc:
        raise ValueError(f"Invalid recording event stream: {exc}") from exc

    if completion["event_count"] != count:
        issues.append("completion event count does not match decoded events")

    issues.extend(audit.terminal_issues())

    if issues:
        raise ValueError("Invalid recording: " + "; ".join(dict.fromkeys(issues)))

    return VisualizationRecording(root, events, completion, audit)
