from __future__ import annotations

import os
import tempfile
import numpy as np


from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator
from map2slam.io.recording.events import (
    VisualizationEvent,
    AnchorPoseEvent,
    AnchorPoseRevisionEvent,
    FrameDiagnosticsEvent,
    FrameLinkEvent,
    PgoStateEvent,
    RuntimePhaseEvent,
    OnlinePoseState,
    PoseEvent,
)
from map2slam.io.recording.storage import (
    VisualizationRecording,
    RecordedEvent,
    audit_recording,
    read_recording,
)
from types import SimpleNamespace
from map2slam.scene.trajectory import TrajectoryResult
from map2slam.io.run import (
    load_keyframe_ids,
    read_run_summary,
    read_trajectory_csv,
    run_artifact,
)


_PHASE_ORDER = (
    "initialization",
    "tracking",
    "dense_optimization",
    "complete",
)


def _readonly(value: np.ndarray, dtype: np.dtype) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True, order="C")
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class PlaybackTimeline:
    """Lightweight index of one completed recording's occurrence clock."""

    occurred_at: np.ndarray
    phase_sequences: tuple[int, ...]
    phase_names: tuple[str, ...]
    phase_times: np.ndarray

    def __post_init__(self) -> None:
        occurred_at = _readonly(self.occurred_at, np.float64)
        phase_times = _readonly(self.phase_times, np.float64)

        if occurred_at.ndim != 1 or not len(occurred_at):
            raise ValueError("playback timeline requires recorded events")

        if not np.isfinite(occurred_at).all() or np.any(occurred_at < 0.0):
            raise ValueError("recorded event times must be finite and nonnegative")

        online_phases = ("initialization", "tracking", "complete")
        if self.phase_names not in (_PHASE_ORDER, online_phases):
            raise ValueError("recording runtime phase sequence is incomplete")

        if (
            len(self.phase_sequences) != len(self.phase_names)
            or phase_times.shape != (len(self.phase_names),)
        ):
            raise ValueError("recording runtime phase index is incomplete")

        if self.phase_sequences[0] < 1 or any(
            later <= earlier
            for earlier, later in zip(
                self.phase_sequences,
                self.phase_sequences[1:],
            )
        ):
            raise ValueError("recording runtime phase sequences must advance")

        if phase_times[0] != 0.0 or np.any(np.diff(phase_times) < 0.0):
            raise ValueError("recording runtime phase clock is invalid")

        if np.any(occurred_at > phase_times[-1]):
            raise ValueError("recording contains an event after runtime completion")

        object.__setattr__(self, "occurred_at", occurred_at)
        object.__setattr__(self, "phase_times", phase_times)

    @property
    def event_count(self) -> int:
        return len(self.occurred_at)

    @property
    def started_at(self) -> float:
        return float(self.phase_times[0])

    @property
    def completed_at(self) -> float:
        return float(self.phase_times[-1])

    @property
    def runtime_duration(self) -> float:
        return self.completed_at - self.started_at

    def phase_at(self, elapsed: float) -> str:
        """Return the runtime phase active at one sampled occurrence time."""
        elapsed = float(elapsed)
        if not np.isfinite(elapsed) or elapsed < self.started_at:
            raise ValueError("playback phase time precedes the recorded runtime")

        index = int(np.searchsorted(self.phase_times, elapsed, side="right") - 1)
        return self.phase_names[min(index, len(self.phase_names) - 1)]


@dataclass(frozen=True)
class WallClockSchedule:
    """Constant-FPS samples of one recording wall clock."""

    source_times: np.ndarray
    read_fences: np.ndarray
    runtime_duration: float
    multiplier: float
    fps: int

    def __post_init__(self) -> None:
        source_times = _readonly(self.source_times, np.float64)
        read_fences = _readonly(self.read_fences, np.int64)

        if source_times.ndim != 1 or not len(source_times):
            raise ValueError("wall-clock schedule requires at least one sample")

        if read_fences.shape != source_times.shape:
            raise ValueError("wall-clock schedule fences must match its samples")

        if np.any(np.diff(source_times) < 0.0) or np.any(np.diff(read_fences) < 0):
            raise ValueError("wall-clock schedule must be monotone")

        object.__setattr__(self, "source_times", source_times)
        object.__setattr__(self, "read_fences", read_fences)

    @property
    def frame_count(self) -> int:
        return len(self.source_times)


def sample_wall_clock(
    timeline: PlaybackTimeline,
    fps: int,
    speed: float,
) -> WallClockSchedule:
    """Sample runtime occurrence time; output FPS never changes source duration."""
    if fps < 1:
        raise ValueError("output fps must be positive")

    if not np.isfinite(speed) or speed < 0.0:
        raise ValueError("speed must be finite and nonnegative; 0 means original speed")

    multiplier = float(speed) if speed else 1.0
    output_duration = timeline.runtime_duration / multiplier
    intervals = int(np.ceil(output_duration * fps))
    frame_count = max(1, intervals + 1)

    output_times = np.arange(frame_count, dtype=np.float64) / float(fps)
    source_times = np.minimum(
        timeline.started_at + output_times * multiplier,
        timeline.completed_at,
    )
    source_times[-1] = timeline.completed_at

    sequences = np.arange(1, timeline.event_count + 1, dtype=np.int64)

    chronological = np.lexsort((sequences, timeline.occurred_at))
    ordered_times = timeline.occurred_at[chronological]
    prefix_fences = np.maximum.accumulate(sequences[chronological])
    eligible = np.searchsorted(ordered_times, source_times, side="right")

    read_fences = np.zeros(frame_count, dtype=np.int64)
    present = eligible > 0
    read_fences[present] = prefix_fences[eligible[present] - 1]
    read_fences[-1] = timeline.event_count

    return WallClockSchedule(
        source_times,
        read_fences,
        timeline.runtime_duration,
        multiplier,
        int(fps),
    )


def hold_frame_count(hold_seconds: float, fps: int) -> int:
    """Return presentation-only hold frames using one shared rounding rule."""
    if fps < 1:
        raise ValueError("output fps must be positive")

    if not np.isfinite(hold_seconds) or hold_seconds < 0.0:
        raise ValueError("hold seconds must be finite and nonnegative")

    return int(np.ceil(float(hold_seconds) * fps))


class RecordedEventCursor:
    """Dispatch due events by occurrence time while preserving sequence order."""

    def __init__(
        self,
        recording: VisualizationRecording,
        timeline: PlaybackTimeline,
    ) -> None:
        if recording.decoded_event_count != timeline.event_count:
            raise ValueError("recording and playback timeline event counts differ")

        self._iterator = iter(recording.iter_events())
        self._timeline = timeline
        self._pending: list[tuple[int, float, VisualizationEvent]] = []
        self._read = 0
        self._applied = 0
        self._elapsed = -np.inf

    def advance(
        self,
        elapsed: float,
        read_fence: int,
    ) -> Iterator[tuple[int, float, VisualizationEvent]]:
        """Read through one fence and yield every event due at this sample."""
        elapsed = float(elapsed)
        read_fence = int(read_fence)
        if elapsed < self._elapsed:
            raise ValueError("playback wall clock cannot regress")

        if read_fence < self._read or read_fence > self._timeline.event_count:
            raise ValueError("playback event fence is invalid")

        while self._read < read_fence:
            item = next(self._iterator, None)
            if item is None:
                raise ValueError("recording ended before the playback event fence")

            sequence, occurred_at, event = item
            expected = self._read + 1
            if sequence != expected or occurred_at != self._timeline.occurred_at[self._read]:
                raise ValueError("recording differs from its playback timeline")

            self._pending.append((sequence, occurred_at, event))
            self._read = expected

        ready = []
        future = []
        for item in self._pending:
            if item[1] <= elapsed:
                ready.append(item)
            else:
                future.append(item)

        self._pending = future
        ready.sort(key=lambda item: item[0])
        self._elapsed = elapsed

        for item in ready:
            self._applied += 1
            yield item

    def require_complete(self) -> None:
        """Require the final runtime sample to consume the complete recording."""
        if (
            self._pending
            or self._read != self._timeline.event_count
            or self._applied != self._timeline.event_count
            or next(self._iterator, None) is not None
        ):
            raise ValueError("playback did not consume the complete recording")


class ActiveLoopTracker:
    """Detect membership changes between published corrected states."""

    def __init__(self) -> None:
        self._owners: tuple[str, ...] = ()

    def observe(self, owners: tuple[str, ...]) -> bool:
        current = tuple(sorted(str(owner) for owner in owners))
        if len(set(current)) != len(current) or any(not owner for owner in current):
            raise ValueError("active loop owners must be unique and nonempty")

        changed = current != self._owners
        self._owners = current
        return changed


def publish_mp4(output: Path, encode: Callable[[Path], None]) -> None:
    """Publish one exact new MP4 using same-parent staging and an atomic link."""
    output = Path(output).expanduser()
    if output.suffix != ".mp4":
        raise ValueError("--output must have the exact .mp4 extension")

    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")

    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as temporary:
        staged = Path(temporary) / "video.mp4"
        encode(staged)

        os.link(staged, output)


@dataclass(frozen=True)
class Update:
    sequence: int
    occurred_at: float
    frame_id: int
    event: PoseEvent


@dataclass(frozen=True)
class History:
    name: str
    frame_ids: np.ndarray
    timestamps: np.ndarray
    updates: tuple[Update, ...]
    timeline: PlaybackTimeline
    recording: VisualizationRecording
    final: TrajectoryResult
    reference: TrajectoryResult | None


class Cursor:
    """Apply every compact pose event, including revisions between displays."""

    def __init__(self, history: History):
        self.history = history
        self.index = 0
        self.active_loops = ActiveLoopTracker()
        self.state = OnlinePoseState()

    @property
    def frame_ids(self) -> np.ndarray:
        return np.asarray(self.state.frame_ids, dtype=np.int64)

    @property
    def xyz(self) -> np.ndarray:
        return self.state.trajectory_points

    def apply_next(self) -> bool:
        update = self.history.updates[self.index]

        change = self.state.apply(update.event)

        ipgo_triggered = (
            self.active_loops.observe(change.active_loop_owners)
            if change.active_loop_owners is not None
            else False
        )

        self.index += 1
        return ipgo_triggered

    def apply_sequence(self, sequence: int) -> bool:
        """Apply the pose update carried by one due recording event."""
        if self.index >= len(self.history.updates):
            raise ValueError(f"{self.history.name}: unexpected pose event")

        update = self.history.updates[self.index]
        if update.sequence != sequence:
            raise ValueError(f"{self.history.name}: pose event sequence differs")

        return self.apply_next()

    def advance_sequence(self, sequence: int) -> bool:
        changed = False
        while (
            self.index < len(self.history.updates)
            and self.history.updates[self.index].sequence <= sequence
        ):
            changed = self.apply_next() or changed

        return changed


def load_run(
    run: Path,
    name: str,
    *,
    observer: Callable[[RecordedEvent], None] | None = None,
) -> History:
    """Validate completion, final populations and the entire recording first."""
    root = Path(run).expanduser().resolve()

    try:
        summary = read_run_summary(run_artifact(root, "run.json"))
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid completed run {root}: {error}") from error

    if summary.mode != "record":
        raise ValueError(f"{root}: trajectory playback requires a completed record run")

    final = read_trajectory_csv(run_artifact(root, "trajectory.csv"))
    ids_path = run_artifact(root, "keyframes/frame_ids.npy")

    try:
        keyframe_ids = load_keyframe_ids(root)
    except ValueError as error:
        raise ValueError(f"{root}: invalid final keyframe IDs: {ids_path}") from error

    if (
        not np.isin(keyframe_ids, final.frame_ids).all()
        or summary.raw_frames != len(final.frame_ids)
        or summary.anchors != len(keyframe_ids)
    ):
        raise ValueError(f"{root}: invalid final keyframe IDs or run populations")

    for relative in ("recording/events.bin", "recording/recording.json"):
        run_artifact(root, relative)

    reference = None
    reference_path = run_artifact(root, "reference.csv")
    if reference_path.exists() or reference_path.is_symlink():
        reference = read_trajectory_csv(reference_path, allow_missing=True)

        if not np.array_equal(reference.frame_ids, final.frame_ids) or not np.array_equal(
            reference.timestamps, final.timestamps
        ):
            raise ValueError(f"{root}: reference IDs/timestamps differ from final trajectory")

    diagnostic_ids = []
    diagnostic_timestamps = []
    updates = []
    occurred_at = []
    phase_sequences = []
    phase_names = []
    phase_times = []
    last_pose_frame_id = None

    def collect(recorded: RecordedEvent) -> None:
        nonlocal last_pose_frame_id
        sequence, elapsed, event = recorded

        occurred_at.append(elapsed)
        if isinstance(event, FrameDiagnosticsEvent):
            diagnostic_ids.append(event.frame_id)
            diagnostic_timestamps.append(event.timestamp)
        elif isinstance(event, (AnchorPoseEvent, FrameLinkEvent)):
            last_pose_frame_id = (
                event.anchor_id
                if isinstance(event, AnchorPoseEvent)
                else event.frame_id
            )
            updates.append(
                Update(
                    sequence=sequence,
                    occurred_at=elapsed,
                    frame_id=last_pose_frame_id,
                    event=event,
                )
            )
        elif isinstance(event, (AnchorPoseRevisionEvent, PgoStateEvent)):
            if last_pose_frame_id is None:
                raise ValueError(f"{root}: pose revision precedes frame publication")

            updates.append(
                Update(
                    sequence=sequence,
                    occurred_at=elapsed,
                    frame_id=last_pose_frame_id,
                    event=event,
                )
            )
        elif isinstance(event, RuntimePhaseEvent):
            phase_sequences.append(sequence)
            phase_names.append(event.phase)
            phase_times.append(elapsed)

        if observer is not None:
            observer(recorded)

    recording = read_recording(
        run_artifact(root, "recording"), lazy=True, observer=collect
    )

    audit_recording(recording, final, SimpleNamespace(frame_ids=keyframe_ids))

    timeline = PlaybackTimeline(
        np.asarray(occurred_at, dtype=np.float64),
        tuple(phase_sequences),
        tuple(phase_names),
        np.asarray(phase_times, dtype=np.float64),
    )

    history = History(
        name,
        np.asarray(diagnostic_ids, dtype=np.int64),
        np.asarray(diagnostic_timestamps, dtype=np.float64),
        tuple(updates),
        timeline,
        recording,
        final,
        reference,
    )

    cursor = Cursor(history)
    cursor.advance_sequence(timeline.event_count)

    if (
        not np.array_equal(cursor.frame_ids, final.frame_ids)
        or cursor.index != len(updates)
    ):
        raise ValueError(f"{root}: final online state differs from recorded population")

    return history
