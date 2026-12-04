"""Estimator-safe capture of visualization events for post-run rendering."""

from __future__ import annotations

import threading
import time

import numpy as np
import torch
from map2slam import get_logger

logger = get_logger("recording")

# Failure cleanup is best-effort; successful recordings always drain fully.

from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from queue import (
    Empty,
    Full,
    Queue,
)
from typing import Any, Literal
from map2slam.config import VisualizationConfig
from map2slam.scene.frame import Frame
from map2slam.io.recording.events import (
    VisualizationAnchorAppend,
    VisualizationAnchorRevision,
    VisualizationFrameAppend,
    VisualizationLoopDetection,
    VisualizationPgoState,
    VisualizationState,
    AnchorObservationEvent,
    AnchorPoseEvent,
    AnchorPoseRevisionEvent,
    DenseProgressEvent,
    FrameDiagnosticsEvent,
    FrameLinkEvent,
    FrameStartedEvent,
    LoopDetectionEvent,
    PgoStateEvent,
    RuntimePhaseEvent,
)
from map2slam.io.recording.storage import RecordingDispatcher, RecordingWriter


_FAILURE_CLEANUP_TIMEOUT_SECONDS = 8.0
_DIAGNOSTIC_BUFFER_CAPACITY = 4
_PHASE_ORDER = (
    "initialization",
    "tracking",
    "dense_optimization",
    "complete",
)


class RuntimeEventClock:
    """One monotonic time origin shared by tracking and dense recording."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started_at: float | None = None

    def start(self, started_at: float | None = None) -> None:
        value = time.perf_counter() if started_at is None else float(started_at)
        if not np.isfinite(value):
            raise ValueError("runtime clock origin must be finite")

        with self._lock:
            if self._started_at is not None:
                raise RuntimeError("runtime clock is already started")
            self._started_at = value

    def now(self) -> float:
        return self.elapsed_at(time.perf_counter())

    def elapsed_at(self, monotonic_time: float) -> float:
        """Convert an absolute monotonic timestamp to this run's elapsed time."""
        with self._lock:
            started_at = self._started_at

        if started_at is None:
            raise RuntimeError("runtime clock has not started")

        elapsed = float(monotonic_time) - started_at
        if elapsed < 0 or not np.isfinite(elapsed):
            raise RuntimeError("runtime clock produced an invalid elapsed time")
        return elapsed


@dataclass(frozen=True)
class VisualizationRecorderStats:
    """JSON-safe recording lifecycle evidence."""

    enabled: bool
    started: bool
    recording_path: str | None
    recording_error: str | None
    recording_completion: dict[str, Any] | None
    recording: dict[str, Any] | None
    diagnostics: dict[str, Any] | None


@dataclass(frozen=True)
class _StagedDiagnostics:
    frame_id: int
    timestamp: float
    occurred_at: float
    target_hw: tuple[int, int]
    buffer: "_DiagnosticBuffer"
    ready_events: tuple[torch.cuda.Event, ...]
    cuda_sources: tuple[torch.Tensor, ...]


@dataclass(frozen=True)
class _DiagnosticBuffer:
    """One fixed-size reusable host slot for compact diagnostic rasters."""

    slot_id: int
    rgb_storage: torch.Tensor
    depth_storage: torch.Tensor
    confidence_storage: torch.Tensor

    def views(
        self,
        target_hw: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        height, width = map(int, target_hw)
        pixels = height * width

        rgb = self.rgb_storage[: pixels * 3].view(height, width, 3)
        depth = self.depth_storage[:pixels].view(height, width)
        confidence = self.confidence_storage[:pixels].view(height, width)
        return rgb, depth, confidence


class _DiagnosticBufferPool:
    """Bound diagnostic D2H ownership and expose producer backpressure."""

    def __init__(self, *, capacity: int, max_side: int) -> None:
        if capacity < 1 or max_side < 1:
            raise ValueError("diagnostic buffer pool dimensions must be positive")

        max_pixels = int(max_side) ** 2
        pin_memory = torch.cuda.is_available()
        self._buffers = tuple(
            _DiagnosticBuffer(
                slot_id=index,
                rgb_storage=torch.empty(
                    max_pixels * 3,
                    dtype=torch.uint8,
                    pin_memory=pin_memory,
                ),
                depth_storage=torch.empty(
                    max_pixels,
                    dtype=torch.float16,
                    pin_memory=pin_memory,
                ),
                confidence_storage=torch.empty(
                    max_pixels,
                    dtype=torch.float16,
                    pin_memory=pin_memory,
                ),
            )
            for index in range(int(capacity))
        )

        self._available = deque(self._buffers)
        self._condition = threading.Condition()
        self._in_use: set[int] = set()
        self._in_use_high_water = 0
        self._wait_count = 0
        self._wait_seconds = 0.0
        self._closed = False
        self._error: str | None = None

        self._host_bytes = sum(
            buffer.rgb_storage.numel() * buffer.rgb_storage.element_size()
            + buffer.depth_storage.numel() * buffer.depth_storage.element_size()
            + buffer.confidence_storage.numel()
            * buffer.confidence_storage.element_size()
            for buffer in self._buffers
        )

    def acquire(self) -> _DiagnosticBuffer:
        wait_started = time.perf_counter()
        waited = False
        with self._condition:
            while not self._available and not self._closed:
                waited = True
                self._condition.wait(timeout=0.1)

            if waited:
                self._wait_count += 1
                self._wait_seconds += time.perf_counter() - wait_started

            if self._error is not None:
                raise RuntimeError(f"diagnostic buffer pool failed: {self._error}")
            if self._closed:
                raise RuntimeError("diagnostic buffer pool is closed")

            buffer = self._available.popleft()
            self._in_use.add(buffer.slot_id)
            self._in_use_high_water = max(
                self._in_use_high_water,
                len(self._in_use),
            )
            return buffer

    def release(self, buffer: _DiagnosticBuffer) -> None:
        with self._condition:
            if buffer.slot_id not in self._in_use:
                raise RuntimeError("diagnostic buffer was released twice")

            self._in_use.remove(buffer.slot_id)
            if not self._closed:
                self._available.append(buffer)
            self._condition.notify_all()

    def fail(self, detail: str) -> None:
        """Stop new acquisition and wake every blocked producer."""
        with self._condition:
            if self._error is None:
                self._error = str(detail)
            self._closed = True
            self._condition.notify_all()

    def close(self) -> None:
        """Stop new acquisition after the producer has finished."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def snapshot(self) -> dict[str, Any]:
        with self._condition:
            return {
                "capacity": len(self._buffers),
                "in_use": len(self._in_use),
                "in_use_high_water": self._in_use_high_water,
                "host_bytes": self._host_bytes,
                "wait_count": self._wait_count,
                "wait_seconds": self._wait_seconds,
                "closed": self._closed,
                "error": self._error,
            }


class _DiagnosticsDispatcher:
    """Finish diagnostic D2H copies away from the tracking thread."""

    def __init__(
        self,
        owner: "VisualizationRecorder",
        pool: _DiagnosticBufferPool,
    ) -> None:
        self._owner = owner
        self._pool = pool
        self._queue: Queue[_StagedDiagnostics] = Queue(
            maxsize=_DIAGNOSTIC_BUFFER_CAPACITY
        )
        self._lock = threading.Lock()
        self._submitted = 0
        self._published = 0
        self._copied_bytes = 0
        self._pending = 0
        self._pending_high_water = 0
        self._error: str | None = None
        self._closed = False

        self._thread = threading.Thread(
            target=self._run,
            name="visualization-recording-diagnostics",
            daemon=True,
        )

        self._thread.start()

    def submit(self, item: _StagedDiagnostics) -> bool:
        with self._lock:
            if self._closed or self._error is not None:
                return False

            try:
                self._queue.put_nowait(item)
            except Full as exc:  # pragma: no cover - guarded by the buffer pool.
                raise RuntimeError("diagnostics queue exceeded its buffer pool") from exc
            self._submitted += 1
            self._copied_bytes += item.target_hw[0] * item.target_hw[1] * 7
            self._pending += 1
            self._pending_high_water = max(
                self._pending_high_water, self._pending
            )

        return True

    def close(self, timeout: float | None) -> bool:
        with self._lock:
            self._closed = True

        self._pool.close()
        if timeout is None:
            self._thread.join()
        else:
            self._thread.join(timeout=max(0.0, float(timeout)))

        return not self._thread.is_alive()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "submitted": self._submitted,
                "published": self._published,
                "copied_bytes": self._copied_bytes,
                "pending": self._pending,
                "pending_high_water": self._pending_high_water,
                "error": self._error,
                "alive": self._thread.is_alive(),
                "closed": self._closed,
                "queue_capacity": self._queue.maxsize,
                "buffers": self._pool.snapshot(),
            }

    def _run(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=0.1)
            except Empty:
                with self._lock:
                    if self._closed:
                        return
                continue

            buffer_released = False
            fatal_error = False
            try:
                for event in item.ready_events:
                    event.synchronize()

                rgb, depth, confidence = item.buffer.views(item.target_hw)
                diagnostic = self._owner._build_diagnostics_event(
                    item.frame_id,
                    item.timestamp,
                    rgb,
                    depth,
                    confidence,
                )

                published = self._owner._publish_event(
                    diagnostic,
                    occurred_at=item.occurred_at,
                )

                self._pool.release(item.buffer)
                buffer_released = True

                with self._lock:
                    if published:
                        self._published += 1
            except BaseException as exc:
                detail = f"{type(exc).__name__}: {exc}"
                with self._lock:
                    self._error = detail
                    self._closed = True

                self._pool.fail(detail)
                self._owner._record_error(exc)
                fatal_error = True
            finally:
                if not buffer_released:
                    self._pool.release(item.buffer)

                with self._lock:
                    self._pending -= 1

            if fatal_error:
                self._discard_queued()
                return

    def _discard_queued(self) -> None:
        """Release ownership after a fatal CUDA or recording failure."""
        while True:
            try:
                item = self._queue.get_nowait()
            except Empty:
                return

            self._pool.release(item.buffer)

            with self._lock:
                self._pending -= 1


def rgb_from_preprocessed(
    image: torch.Tensor | np.ndarray,
    *,
    max_side: int | None = None,
    target_hw: tuple[int, int] | None = None,
) -> np.ndarray:
    """Convert a decoded CHW tensor or array to RGB8, optionally resizing it."""
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError(f"expected [3,H,W] image, got {tuple(image.shape)}")

    if isinstance(image, torch.Tensor):
        value = image.detach()
        if value.device.type == "cpu":
            value = value.to(dtype=torch.float32).numpy()
        else:
            rgb = (
                value.to(dtype=torch.float32)
                .clamp(0.0, 1.0)
                .permute(1, 2, 0)
                .mul(255.0)
                .round()
                .to(torch.uint8)
                .cpu()
                .numpy()
            )
            value = None
    else:
        value = np.asarray(image, dtype=np.float32)

    if value is not None:
        rgb = np.clip(value, 0.0, 1.0).transpose(1, 2, 0)
        rgb = np.rint(rgb * 255.0).astype(np.uint8)

    if target_hw is not None:
        height, width = map(int, target_hw)
    elif max_side is not None and max(rgb.shape[:2]) > max_side:
        scale = float(max_side) / max(rgb.shape[:2])
        height = max(1, round(rgb.shape[0] * scale))
        width = max(1, round(rgb.shape[1] * scale))
    else:
        return np.ascontiguousarray(rgb)

    rows = np.minimum(
        (np.arange(height, dtype=np.float64) * rgb.shape[0] / height).astype(np.int64),
        rgb.shape[0] - 1,
    )
    columns = np.minimum(
        (np.arange(width, dtype=np.float64) * rgb.shape[1] / width).astype(np.int64),
        rgb.shape[1] - 1,
    )

    return np.ascontiguousarray(rgb[rows[:, None], columns[None, :]])


def _cpu_raster(
    value: torch.Tensor | np.ndarray,
    *,
    dtype: np.dtype,
) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        array = value.detach().to(device="cpu").numpy()
    else:
        array = np.asarray(value)

    if array.ndim != 2:
        raise ValueError(f"expected [H,W] diagnostic raster, got {array.shape}")

    return np.ascontiguousarray(array, dtype=dtype)


def _bounded_hw(image_hw: tuple[int, int], *, max_side: int) -> tuple[int, int]:
    height, width = map(int, image_hw)
    if height < 1 or width < 1 or max_side < 1:
        raise ValueError("diagnostic image dimensions must be positive")

    if max(height, width) <= max_side:
        return height, width

    scale = float(max_side) / max(height, width)
    return max(1, round(height * scale)), max(1, round(width * scale))


def _resize_raster(value: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    height, width = map(int, target_hw)
    if value.shape == (height, width):
        return np.ascontiguousarray(value)

    rows = np.minimum(
        (np.arange(height, dtype=np.float64) * value.shape[0] / height).astype(
            np.int64
        ),
        value.shape[0] - 1,
    )
    columns = np.minimum(
        (np.arange(width, dtype=np.float64) * value.shape[1] / width).astype(
            np.int64
        ),
        value.shape[1] - 1,
    )

    return np.ascontiguousarray(value[rows[:, None], columns[None, :]])


def _resize_rgb(rgb: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    value = np.asarray(rgb)
    if value.ndim != 3 or value.shape[2] != 3:
        raise ValueError(f"expected [H,W,3] RGB image, got {value.shape}")

    height, width = map(int, target_hw)
    if height < 1 or width < 1:
        raise ValueError("target RGB size must be positive")

    if value.shape[:2] == (height, width):
        return np.ascontiguousarray(value, dtype=np.uint8)

    rows = np.minimum(
        (np.arange(height, dtype=np.float64) * value.shape[0] / height).astype(
            np.int64
        ),
        value.shape[0] - 1,
    )
    columns = np.minimum(
        (np.arange(width, dtype=np.float64) * value.shape[1] / width).astype(
            np.int64
        ),
        value.shape[1] - 1,
    )
    return np.ascontiguousarray(value[rows[:, None], columns[None, :]], dtype=np.uint8)


class VisualizationRecorder:
    """Record visualization events without rendering during inference."""

    def __init__(
        self,
        config: VisualizationConfig,
        *,
        recording_path: str | Path | None = None,
    ) -> None:
        self.config = config

        self._recording_path = (
            None
            if recording_path is None
            else Path(recording_path).expanduser().resolve()
        )

        self._started = False
        self._closed = False
        self._recording_error: str | None = None
        self._recording: RecordingWriter | None = None
        self._recording_dispatcher: RecordingDispatcher | None = None
        self._diagnostic_pool: _DiagnosticBufferPool | None = None
        self._diagnostics_dispatcher: _DiagnosticsDispatcher | None = None
        self._diagnostics_cuda_streams: dict[int, torch.cuda.Stream] = {}
        self._recording_completion: dict[str, Any] | None = None

        self._clock = (
            RuntimeEventClock()
            if self._recording_path is not None
            else None
        )
        self._phase_index = -1
        self._dense_progress: int | None = None

    @property
    def enabled(self) -> bool:
        return self._recording_path is not None

    @property
    def started(self) -> bool:
        return self._started

    def start(self) -> bool:
        """Start the configured recording sink once."""
        if not self.enabled or self._started or self._closed:
            return self._started

        recording: RecordingWriter | None = None
        recording_dispatcher: RecordingDispatcher | None = None

        try:
            recording = RecordingWriter(self._recording_path)
            recording_dispatcher = RecordingDispatcher(recording)

            diagnostic_pool = _DiagnosticBufferPool(
                capacity=_DIAGNOSTIC_BUFFER_CAPACITY,
                max_side=int(self.config.preview_max_side),
            )

            diagnostics_dispatcher = _DiagnosticsDispatcher(
                self,
                diagnostic_pool,
            )
        except BaseException as exc:
            self._recording_error = f"{type(exc).__name__}: {exc}"
            if recording_dispatcher is not None:
                recording_dispatcher.close(
                    reason="error",
                    detail=self._recording_error,
                    timeout=_FAILURE_CLEANUP_TIMEOUT_SECONDS,
                )

            if recording is not None:
                recording.abort(self._recording_error)
            return False

        self._recording = recording
        self._recording_dispatcher = recording_dispatcher
        self._diagnostic_pool = diagnostic_pool
        self._diagnostics_dispatcher = diagnostics_dispatcher
        self._started = True
        return True

    def publish(self, event, *, occurred_at: float | None = None) -> bool:
        """Submit one event and retain writer failures for lifecycle checks."""
        if occurred_at is None:
            occurred_at = self._event_elapsed()

        return self._publish_event(event, occurred_at=occurred_at)

    def begin_run(self, started_at: float) -> bool:
        """Start the shared wall clock at the outer input-loop boundary."""
        if not self.enabled:
            return False
        if not self._ready():
            raise RuntimeError("recording must start before the runtime clock")

        clock = self._clock
        if clock is None:
            raise RuntimeError("recording clock is unavailable")

        clock.start(started_at)

        return self.publish_phase("initialization", occurred_at=0.0)

    def publish_phase(
        self,
        phase: Literal[
            "initialization",
            "tracking",
            "dense_optimization",
            "complete",
        ],
        *,
        occurred_at: float | None = None,
    ) -> bool:
        """Publish one ordered run phase on the shared wall clock."""
        if not self.enabled:
            return False
        if self._recording_error is not None:
            raise RuntimeError(f"Recording failed: {self._recording_error}")

        expected_index = self._phase_index + 1
        if phase == "complete" and self._phase_index == _PHASE_ORDER.index("tracking"):
            expected_index = _PHASE_ORDER.index("complete")
        if expected_index >= len(_PHASE_ORDER) or phase != _PHASE_ORDER[expected_index]:
            expected = (
                "no further phase"
                if expected_index >= len(_PHASE_ORDER)
                else _PHASE_ORDER[expected_index]
            )
            raise RuntimeError(f"runtime phase must be {expected}, got {phase}")

        accepted = self.publish(RuntimePhaseEvent(phase), occurred_at=occurred_at)
        if not accepted:
            detail = self._recording_error or "recording rejected a runtime phase"
            raise RuntimeError(f"Recording failed: {detail}")

        self._phase_index = expected_index
        return True

    def publish_dense_progress(self, percent: int) -> bool:
        """Record changed percentages without touching solver tensors or clocks."""
        if not self.enabled:
            return False
        if self._recording_error is not None:
            raise RuntimeError(f"Recording failed: {self._recording_error}")
        if self._phase_index != _PHASE_ORDER.index("dense_optimization"):
            raise RuntimeError("dense progress requires the Dense phase")

        event = DenseProgressEvent(percent)
        previous = self._dense_progress
        if previous is None and percent != 0:
            raise ValueError("dense progress must start at zero")
        if previous is not None and percent < previous:
            raise ValueError("dense progress cannot move backwards")
        if percent == previous:
            return True

        accepted = self.publish(event)
        if not accepted:
            detail = self._recording_error or "recording rejected dense progress"
            raise RuntimeError(f"Recording failed: {detail}")

        self._dense_progress = percent
        return True

    def publish_frame_started(self, frame_id: int, timestamp: float) -> bool:
        """Record when processing begins for one physical frame."""
        if not self._ready():
            return False

        occurred_at = self._event_elapsed()

        return self.publish(
            FrameStartedEvent(frame_id, timestamp),
            occurred_at=occurred_at,
        )

    def require_started(self) -> None:
        """Fail a requested record invocation when its sink could not start."""
        if not self.enabled or not self._started or self._recording_error:
            detail = self._recording_error or "recording sink did not start"
            raise RuntimeError(f"Recording failed: {detail}")

    def require_completed(self) -> None:
        """Require fully drained diagnostics and a successfully finalized stream."""
        self.require_started()

        if not self._closed or self._recording_completion is None:
            raise RuntimeError("Recording failed: completion record was not published")

        diagnostics = self._diagnostics_dispatcher
        if diagnostics is None:
            raise RuntimeError("Recording failed: diagnostics capture did not start")

        stats = diagnostics.snapshot()

        if (
            stats["error"]
            or stats["alive"]
            or not stats["closed"]
            or stats["pending"]
            or stats["submitted"] != stats["published"]
        ):
            raise RuntimeError("Recording failed: diagnostics were not fully captured")

    def _publish_event(self, event, *, occurred_at: float) -> bool:
        if not self._started or self._closed:
            return False

        try:
            dispatcher = self._recording_dispatcher
            if dispatcher is None:
                return False

            recorded = dispatcher.submit(event, occurred_at=occurred_at)
            if not recorded:
                self._recording_error = (
                    dispatcher.snapshot().writer_error
                    or "recording FIFO rejected an event"
                )
            return recorded
        except BaseException as exc:
            self._record_error(exc)
            return False

    def publish_pose_state(
        self,
        state: VisualizationState,
        monotonic_time: float | None = None,
    ) -> bool:
        if not self._ready():
            return False

        occurred_at = self._event_elapsed(monotonic_time)

        try:
            if isinstance(state, VisualizationAnchorAppend):
                event = AnchorPoseEvent.from_append(state)
            elif isinstance(state, VisualizationFrameAppend):
                event = FrameLinkEvent.from_append(state)
            elif isinstance(state, VisualizationAnchorRevision):
                event = AnchorPoseRevisionEvent.from_revision(state)
            elif isinstance(state, VisualizationPgoState):
                event = PgoStateEvent.from_state(state)
            elif isinstance(state, VisualizationLoopDetection):
                event = LoopDetectionEvent.from_detection(state)
            else:  # pragma: no cover - guarded by the closed runtime union.
                raise TypeError(f"unsupported pose state: {type(state).__name__}")

            accepted = self.publish(event, occurred_at=occurred_at)
            if not accepted and self._recording_error is None:
                self._recording_error = (
                    "visualization recorder rejected state event "
                    f"{type(event).__name__}"
                )
            return accepted
        except BaseException as exc:
            self._record_error(exc)
            return False

    def publish_diagnostics(
        self,
        frame_id: int,
        timestamp: float,
        image: torch.Tensor | np.ndarray,
        depth: torch.Tensor | np.ndarray,
        confidence: torch.Tensor | np.ndarray,
        *,
        retain_rgb: bool = False,
    ) -> np.ndarray | None:
        if not self._ready():
            return None

        occurred_at = self._event_elapsed()
        pool = self._diagnostic_pool
        if pool is None:
            return None

        buffer: _DiagnosticBuffer | None = None
        ready_events: list[torch.cuda.Event] = []
        cuda_sources: list[torch.Tensor] = []

        try:
            buffer = pool.acquire()

            depth_shape = tuple(map(int, depth.shape))
            confidence_shape = tuple(map(int, confidence.shape))
            if len(depth_shape) != 2 or confidence_shape != depth_shape:
                raise ValueError("diagnostic depth and confidence shapes differ")

            target_hw = _bounded_hw(
                depth_shape,
                max_side=int(self.config.preview_max_side),
            )

            rgb_target, depth_target, confidence_target = buffer.views(target_hw)

            retained_rgb = None
            if retain_rgb:
                retained_rgb = rgb_from_preprocessed(image)
                compact_rgb = _resize_rgb(retained_rgb, target_hw)
                np.copyto(rgb_target.numpy(), compact_rgb, casting="no")
            else:
                image_ready, image_source = self._stage_diagnostic_value(
                    image,
                    target=rgb_target,
                    target_hw=target_hw,
                    kind="rgb",
                )
                if image_ready is not None:
                    ready_events.append(image_ready)
                if image_source is not None:
                    cuda_sources.append(image_source)

            depth_ready, depth_source = self._stage_diagnostic_value(
                depth,
                target=depth_target,
                target_hw=target_hw,
                kind="raster",
            )
            if depth_ready is not None:
                ready_events.append(depth_ready)
            if depth_source is not None:
                cuda_sources.append(depth_source)

            confidence_ready, confidence_source = self._stage_diagnostic_value(
                confidence,
                target=confidence_target,
                target_hw=target_hw,
                kind="raster",
            )
            if confidence_ready is not None:
                ready_events.append(confidence_ready)
            if confidence_source is not None:
                cuda_sources.append(confidence_source)

            dispatcher = self._diagnostics_dispatcher
            if dispatcher is None:
                for ready in ready_events:
                    ready.synchronize()

                pool.release(buffer)
                buffer = None
                return None

            accepted = dispatcher.submit(
                _StagedDiagnostics(
                    frame_id=int(frame_id),
                    timestamp=float(timestamp),
                    occurred_at=occurred_at,
                    target_hw=target_hw,
                    buffer=buffer,
                    ready_events=tuple(ready_events),
                    cuda_sources=tuple(cuda_sources),
                )
            )

            if not accepted:
                for ready in ready_events:
                    ready.synchronize()

                pool.release(buffer)
                buffer = None

            return retained_rgb if accepted else None
        except BaseException as exc:
            synchronization_error: BaseException | None = None
            for ready in ready_events:
                try:
                    ready.synchronize()
                except BaseException as synchronization_exc:
                    synchronization_error = synchronization_exc
                    break

            if synchronization_error is not None:
                pool.fail(
                    f"{type(synchronization_error).__name__}: "
                    f"{synchronization_error}"
                )

            if buffer is not None:
                pool.release(buffer)

            self._record_error(synchronization_error or exc)
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            if isinstance(synchronization_error, (KeyboardInterrupt, SystemExit)):
                raise synchronization_error
            return None

    def _stage_diagnostic_value(
        self,
        value: torch.Tensor | np.ndarray,
        *,
        target: torch.Tensor,
        target_hw: tuple[int, int],
        kind: Literal["rgb", "raster"],
    ) -> tuple[torch.cuda.Event | None, torch.Tensor | None]:
        """Compact one diagnostic value before bounded host transfer."""
        if isinstance(value, torch.Tensor):
            detached = value.detach()
            if detached.device.type == "cuda":
                source = self._compact_cuda_diagnostic(
                    detached,
                    target_hw=target_hw,
                    kind=kind,
                )

                device_index = detached.device.index
                if device_index is None:
                    device_index = torch.cuda.current_device()

                copy_stream = self._diagnostics_cuda_streams.get(device_index)
                if copy_stream is None:
                    copy_stream = torch.cuda.Stream(device=detached.device)
                    self._diagnostics_cuda_streams[device_index] = copy_stream

                source_ready = torch.cuda.Event()
                source_ready.record(torch.cuda.current_stream(detached.device))

                try:
                    with torch.cuda.stream(copy_stream):
                        copy_stream.wait_event(source_ready)
                        target.copy_(source, non_blocking=True)
                        copied = torch.cuda.Event()
                        copied.record(copy_stream)
                except BaseException:
                    copy_stream.synchronize()
                    raise

                source.record_stream(copy_stream)
                return copied, source

        if kind == "rgb":
            compact = rgb_from_preprocessed(value, target_hw=target_hw)
        else:
            compact = _resize_raster(
                _cpu_raster(value, dtype=np.float16),
                target_hw,
            )

        np.copyto(target.numpy(), compact, casting="no")

        return None, None

    @staticmethod
    def _compact_cuda_diagnostic(
        value: torch.Tensor,
        *,
        target_hw: tuple[int, int],
        kind: Literal["rgb", "raster"],
    ) -> torch.Tensor:
        height, width = target_hw
        if kind == "rgb":
            if value.ndim != 3 or value.shape[0] != 3:
                raise ValueError(
                    f"expected [3,H,W] image, got {tuple(value.shape)}"
                )

            compact = value
            if tuple(value.shape[-2:]) != target_hw:
                rows = torch.arange(height, device=value.device) * value.shape[-2]
                rows = torch.div(rows, height, rounding_mode="floor")
                columns = torch.arange(width, device=value.device) * value.shape[-1]
                columns = torch.div(columns, width, rounding_mode="floor")
                compact = compact.index_select(1, rows).index_select(2, columns)

            return (
                compact.to(dtype=torch.float32)
                .clamp(0.0, 1.0)
                .permute(1, 2, 0)
                .mul(255.0)
                .round()
                .to(torch.uint8)
                .contiguous()
            )

        if value.ndim != 2:
            raise ValueError(f"expected [H,W] diagnostic raster, got {value.shape}")

        compact = value
        if tuple(value.shape) != target_hw:
            rows = torch.arange(height, device=value.device) * value.shape[0]
            rows = torch.div(rows, height, rounding_mode="floor")
            columns = torch.arange(width, device=value.device) * value.shape[1]
            columns = torch.div(columns, width, rounding_mode="floor")
            compact = compact.index_select(0, rows).index_select(1, columns)

        return compact.to(dtype=torch.float16, copy=True).contiguous()

    def _build_diagnostics_event(
        self,
        frame_id: int,
        timestamp: float,
        rgb: torch.Tensor | np.ndarray,
        depth: torch.Tensor | np.ndarray,
        confidence: torch.Tensor | np.ndarray,
    ) -> FrameDiagnosticsEvent:
        rgb_array = np.asarray(rgb, dtype=np.uint8)
        depth_array = _cpu_raster(depth, dtype=np.float16)
        confidence_array = _cpu_raster(confidence, dtype=np.float16)

        if confidence_array.shape != depth_array.shape:
            raise ValueError("diagnostic depth and confidence shapes differ")
        if rgb_array.shape != (*depth_array.shape, 3):
            raise ValueError("diagnostic RGB and raster shapes differ")

        return FrameDiagnosticsEvent(
            frame_id,
            timestamp,
            rgb_array,
            depth_array,
            confidence_array,
        )

    def publish_anchor(
        self,
        frame: Frame,
        rgb: np.ndarray,
        monotonic_time: float | None = None,
    ) -> bool:
        if not self._ready() or frame.depth is None or frame.confidence is None:
            return False

        occurred_at = self._event_elapsed(monotonic_time)

        try:
            aligned_rgb = _resize_rgb(rgb, frame.depth.shape)

            event = AnchorObservationEvent(
                frame.frame_id,
                frame.timestamp,
                frame.intrinsics,
                aligned_rgb,
                frame.depth,
                frame.confidence,
            )
        except BaseException as exc:
            self._record_error(exc)
            return False

        return self.publish(event, occurred_at=occurred_at)

    def _ready(self) -> bool:
        return (
            self._started
            and not self._closed
            and self._recording_error is None
            and self._recording_dispatcher is not None
        )

    def _event_elapsed(self, monotonic_time: float | None = None) -> float:
        clock = self._clock
        if clock is None:
            raise RuntimeError("recording clock is unavailable")

        if monotonic_time is None:
            return clock.now()
        return clock.elapsed_at(monotonic_time)

    def _record_error(self, exc: BaseException) -> None:
        self._recording_error = f"{type(exc).__name__}: {exc}"

    def close(
        self,
        *,
        reason: Literal["completed", "cancelled", "error"] = "completed",
        detail: str = "",
    ) -> None:
        """Drain staged diagnostics and publish the completion record."""
        if self._closed:
            return

        drain_timeout = (
            None
            if reason == "completed" and self._recording_error is None
            else _FAILURE_CLEANUP_TIMEOUT_SECONDS
        )

        try:
            dispatcher = self._diagnostics_dispatcher
            if dispatcher is not None and not dispatcher.close(drain_timeout):
                self._recording_error = (
                    self._recording_error
                    or "visualization diagnostics drain timed out"
                )
        except BaseException as exc:
            self._record_error(exc)
        finally:
            self._closed = True

            self._finalize_recording(reason=reason, detail=detail)

    def _finalize_recording(
        self,
        *,
        reason: Literal["completed", "cancelled", "error"],
        detail: str,
    ) -> None:
        if self._recording is None or self._recording_dispatcher is None:
            return

        recording = self._recording_dispatcher.snapshot()
        if recording.writer_error is not None and self._recording_error is None:
            self._recording_error = recording.writer_error

        terminal_reason = "error" if self._recording_error else reason
        terminal_detail = self._recording_error or detail
        drain_timeout = (
            None
            if terminal_reason == "completed" and recording.writer_error is None
            else _FAILURE_CLEANUP_TIMEOUT_SECONDS
        )

        terminal = self._recording_dispatcher.close(
            reason=terminal_reason,
            detail=terminal_detail,
            timeout=drain_timeout,
        )

        recording = self._recording_dispatcher.snapshot()
        if recording.writer_alive:
            self._recording_error = "visualization recording writer did not stop"
            return

        try:
            self._recording_completion = self._recording.finalize(
                terminal,
                recording,
            )
        except BaseException as exc:
            self._recording_error = f"{type(exc).__name__}: {exc}"
            try:
                self._recording.abort(self._recording_error)
            except BaseException:
                pass

    def telemetry(self) -> VisualizationRecorderStats:
        recording = (
            None
            if self._recording_dispatcher is None
            else self._recording_dispatcher.snapshot()
        )

        return VisualizationRecorderStats(
            enabled=self.enabled,
            started=self._started,
            recording_path=(
                None
                if self._recording_path is None
                else str(self._recording_path)
            ),
            recording_error=self._recording_error,
            recording_completion=self._recording_completion,
            recording=None if recording is None else asdict(recording),
            diagnostics=(
                None
                if self._diagnostics_dispatcher is None
                else self._diagnostics_dispatcher.snapshot()
            ),
        )


def _log_recording_telemetry(visualization: VisualizationRecorder) -> None:
    """Expose bounded-capture evidence when a record run completes."""
    telemetry = visualization.telemetry()
    recording = telemetry.recording
    diagnostics = telemetry.diagnostics
    if recording is None or diagnostics is None:
        return

    buffers = diagnostics["buffers"]
    logger.info(
        "recording telemetry: queue_peak=%d/%d queue_bytes_peak=%d/%d "
        "queue_wait=%.6fs/%d spool=%dB/%.6fs package=%dB/%.6fs",
        recording["pending_high_water"],
        recording["queue_capacity_items"],
        recording["queued_bytes_high_water"],
        recording["queue_capacity_bytes"],
        recording["producer_wait_seconds"],
        recording["producer_wait_count"],
        recording["spool_bytes"],
        recording["spool_seconds"],
        recording["package_bytes"],
        recording["package_seconds"],
    )

    logger.info(
        "diagnostic telemetry: buffers_peak=%d/%d buffer_wait=%.6fs/%d "
        "host=%dB copied=%dB",
        buffers["in_use_high_water"],
        buffers["capacity"],
        buffers["wait_seconds"],
        buffers["wait_count"],
        buffers["host_bytes"],
        diagnostics["copied_bytes"],
    )
