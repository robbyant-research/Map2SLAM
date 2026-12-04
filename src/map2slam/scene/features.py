"""Shared patch tokens and CPU feature ownership without eviction."""

from __future__ import annotations

from dataclasses import dataclass
import torch
import queue
import threading
import time


@dataclass(frozen=True)
class PatchFeatures:
    """Patch tokens for one frame, without implicit tensor copying.

    The frozen record retains its supplied tensor; ``clone`` makes an owned copy.
    """

    frame_id: int
    grid_hw: tuple[int, int]
    tokens: torch.Tensor

    def __post_init__(self) -> None:
        if self.frame_id < 0 or len(self.grid_hw) != 2 or min(self.grid_hw) <= 0:
            raise ValueError("invalid patch feature frame identity or grid")

        if (
            self.tokens.ndim != 2
            or self.tokens.shape[0] != self.grid_hw[0] * self.grid_hw[1]
            or self.tokens.dtype != torch.float32
        ):
            raise ValueError("patch tokens must be FP32 and match their grid")

    def clone(self, *, device: torch.device | str | None = None) -> "PatchFeatures":
        target = self.tokens.device if device is None else torch.device(device)

        return PatchFeatures(
            self.frame_id,
            self.grid_hw,
            self.tokens.detach().to(device=target).clone(),
        )


@dataclass(frozen=True)
class _PendingFeatures:
    features: PatchFeatures
    ready: torch.cuda.Event | None


_STOP = object()


class FeatureStore:
    """Retain accepted patch tokens in stable CPU ownership.

    Pinned buffers are bounded by the writer queue and recycled after copying
    into pageable CPU ownership. All accepted frames remain available for
    delayed consumers, optionally backed by run-scoped files. Reads clone tokens;
    ``borrow_tokens`` shares stable CPU storage.
    """

    def __init__(
        self,
        *,
        queue_capacity: int = 16,
        profiler: object | None = None,
        array_storage=None,
    ) -> None:
        if queue_capacity < 1:
            raise ValueError("queue_capacity must be positive")

        self.queue_capacity = int(queue_capacity)
        self._throughput_profiler = profiler
        self.array_storage = array_storage

        self._memory: dict[int, PatchFeatures] = {}
        self._pending_ids: set[int] = set()
        self._condition = threading.Condition()
        self._writer_error: BaseException | None = None
        self._queue: queue.Queue[_PendingFeatures | object] = queue.Queue(
            maxsize=self.queue_capacity
        )
        self._pinned_pool: list[torch.Tensor] = []
        self._pool_lock = threading.Lock()
        self._pinned_allocated = 0
        self._copy_streams: dict[torch.device, torch.cuda.Stream] = {}
        self._accepting_writes = True
        self._closed = False

        self._writer = threading.Thread(
            target=self._writer_main,
            name="feature-writer",
            daemon=True,
        )
        self._writer.start()

    def __len__(self) -> int:
        with self._condition:
            return len(self._memory) + len(self._pending_ids)

    def __contains__(self, frame_id: object) -> bool:
        if not isinstance(frame_id, int):
            return False

        with self._condition:
            return frame_id in self._memory or frame_id in self._pending_ids

    def frame_ids(self) -> tuple[int, ...]:
        self.drain()

        with self._condition:
            return tuple(self._memory)

    def set_profiler(self, profiler: object | None) -> None:
        if len(self):
            raise RuntimeError("feature-store profiler must be set before writes")

        self._throughput_profiler = profiler

    def prepare_async_buffers(self, features: PatchFeatures, *, count: int) -> None:
        if count < 1:
            raise ValueError("async buffer count must be positive")

        if count > self.queue_capacity:
            raise ValueError("async buffer count cannot exceed pending capacity")

        with self._pool_lock:
            for _ in range(int(count) - self._pinned_allocated):
                self._pinned_pool.append(
                    torch.empty_like(features.tokens, device="cpu", pin_memory=True)
                )
                self._pinned_allocated += 1

    def put(self, features: PatchFeatures) -> None:
        """Synchronously retain owned CPU tokens for non-CUDA use."""
        self._ensure_writable()

        frame_id = int(features.frame_id)
        self._reserve_pending(frame_id)

        try:
            owned = PatchFeatures(
                frame_id=frame_id,
                grid_hw=tuple(map(int, features.grid_hw)),
                tokens=(
                    features.tokens.detach().to(device="cpu").clone()
                    if self.array_storage is None
                    else self.array_storage.copy_tensor(features.tokens.detach().cpu())
                ),
            )

            with self._condition:
                self._memory[frame_id] = owned
                self._pending_ids.discard(frame_id)
                self._condition.notify_all()
        except BaseException:
            self._release_pending(frame_id)
            raise

    def put_async(
        self,
        features: PatchFeatures,
        *,
        after: torch.cuda.Event | None = None,
    ) -> None:
        self._ensure_writable()

        source = features.tokens
        if not source.is_cuda:
            raise ValueError("async source patch tokens must be on CUDA")

        source_device = source.device
        source_stream = torch.cuda.current_stream(source_device)
        if after is not None:
            source_stream.wait_event(after)

        frame_id = int(features.frame_id)
        device = source_device

        buffer: torch.Tensor | None = None
        reserved = False
        queued = False
        try:
            self._reserve_pending(frame_id)
            reserved = True

            source_ready = torch.cuda.Event()
            source_ready.record(source_stream)
            stream = self._copy_streams.get(device)
            if stream is None:
                stream = torch.cuda.Stream(device=device)
                self._copy_streams[device] = stream

            buffer = self._acquire_buffer(features)
            with torch.cuda.stream(stream):
                stream.wait_event(source_ready)
                buffer.copy_(source, non_blocking=True)
                source.record_stream(stream)
                ready = torch.cuda.Event()
                ready.record(stream)

            staged = PatchFeatures(
                frame_id=frame_id,
                grid_hw=tuple(map(int, features.grid_hw)),
                tokens=buffer,
            )

            started = time.perf_counter()
            self._queue.put(_PendingFeatures(staged, ready))
            queued = True
        except BaseException:
            if not queued:
                try:
                    if buffer is not None:
                        # Finish any in-flight copy before another producer reuses it.
                        stream.synchronize()
                        self._recycle(buffer)
                finally:
                    if reserved:
                        with self._condition:
                            self._release_pending_locked(frame_id)
            raise

        blocked = time.perf_counter() - started

        profiler = self._throughput_profiler
        if profiler is not None:
            profiler.record(
                "feature_store_queue_put_wall",
                blocked,
                component="feature_store",
                frame_id=frame_id,
            )

    def get_tokens(
        self,
        frame_id: int,
        *,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        return self.get(frame_id, device=device).tokens

    def borrow_tokens(self, frame_id: int) -> torch.Tensor:
        """Borrow the stable pageable patch tokens; caller must not mutate it.

        The writer never recycles resident pageable tensors. Holding this tensor
        keeps its storage alive independently of the store lifetime.
        """
        with self._condition:
            self._wait_for_frame_locked(int(frame_id))

            record = self._memory[int(frame_id)]
            token = record.tokens
            if token.device.type != "cpu":
                raise ValueError("resident patch tokens must be on CPU")

        if self.array_storage is not None:
            self.array_storage.prefetch(token)
        return token

    def get(
        self,
        frame_id: int,
        *,
        device: torch.device | str = "cpu",
    ) -> PatchFeatures:
        """Return a caller-owned patch feature record."""
        canonical_id = int(frame_id)

        with self._condition:
            self._wait_for_frame_locked(canonical_id)

            try:
                record = self._memory[canonical_id]
            except KeyError as exc:
                raise KeyError(canonical_id) from exc

        if self.array_storage is not None:
            self.array_storage.prefetch(record.tokens)
        return record.clone(device=device)

    def drain(self) -> None:
        self._queue.join()

        with self._condition:
            while self._pending_ids and self._writer_error is None:
                self._condition.wait()

            self._raise_writer_error()

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            self._accepting_writes = False
            self._condition.notify_all()

        error: BaseException | None = None
        try:
            self.drain()
        except BaseException as exc:  # noqa: BLE001
            error = exc

        self._queue.put(_STOP)
        self._queue.join()
        self._writer.join(timeout=30.0)
        if self._writer.is_alive() and error is None:
            error = RuntimeError("feature writer did not stop")

        with self._condition:
            self._closed = True

        if error is not None:
            raise error

    def _acquire_buffer(self, features: PatchFeatures) -> torch.Tensor:
        with self._pool_lock:
            if self._pinned_pool:
                buffer = self._pinned_pool.pop()
            else:
                buffer = torch.empty_like(
                    features.tokens, device="cpu", pin_memory=True
                )
                self._pinned_allocated += 1

        return buffer

    def _recycle(self, tokens: torch.Tensor) -> None:
        with self._pool_lock:
            self._pinned_pool.append(tokens)

    def _writer_main(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP:
                self._queue.task_done()
                return

            assert isinstance(item, _PendingFeatures)
            frame_id = int(item.features.frame_id)
            recycled = False

            try:
                if item.ready is not None:
                    wait_started = time.perf_counter()
                    item.ready.synchronize()

                    profiler = self._throughput_profiler
                    if profiler is not None:
                        profiler.record(
                            "feature_store_ready_wait_wall",
                            time.perf_counter() - wait_started,
                            component="feature_store",
                            frame_id=frame_id,
                        )

                copy_started = time.perf_counter()
                source = item.features.tokens
                pageable = PatchFeatures(
                    frame_id=frame_id,
                    grid_hw=item.features.grid_hw,
                    tokens=(
                        torch.empty(
                            source.shape, dtype=source.dtype, device="cpu",
                        ).copy_(source)
                        if self.array_storage is None
                        else self.array_storage.copy_tensor(source)
                    ),
                )

                profiler = self._throughput_profiler
                if profiler is not None:
                    profiler.record(
                        "feature_store_pageable_copy_wall",
                        time.perf_counter() - copy_started,
                        component="feature_store",
                        frame_id=frame_id,
                    )

                self._recycle(item.features.tokens)
                recycled = True

                with self._condition:
                    self._memory[frame_id] = pageable
                    self._pending_ids.discard(frame_id)
                    self._condition.notify_all()
            except BaseException as exc:  # noqa: BLE001
                with self._condition:
                    if self._writer_error is None:
                        self._writer_error = exc
            finally:
                if not recycled:
                    self._recycle(item.features.tokens)

                with self._condition:
                    self._pending_ids.discard(frame_id)
                    self._condition.notify_all()

                self._queue.task_done()

    def _wait_for_frame_locked(self, frame_id: int) -> None:
        started = time.perf_counter()
        while frame_id in self._pending_ids and self._writer_error is None:
            self._condition.wait()

        profiler = self._throughput_profiler
        if profiler is not None:
            profiler.record(
                "feature_store_borrow_wait_wall",
                time.perf_counter() - started,
                component="feature_store",
                frame_id=int(frame_id),
            )

        self._raise_writer_error()

    def _raise_duplicate_locked(self, frame_id: int) -> None:
        if frame_id in self._memory or frame_id in self._pending_ids:
            raise ValueError(f"duplicate patch features for frame_id={frame_id}")

    def _reserve_pending(self, frame_id: int) -> None:
        started = time.perf_counter()
        with self._condition:
            while (
                len(self._pending_ids) >= self.queue_capacity
                and self._writer_error is None
                and self._accepting_writes
            ):
                self._condition.wait()

            self._ensure_writable()
            self._raise_writer_error()
            self._raise_duplicate_locked(frame_id)
            self._pending_ids.add(frame_id)

        profiler = self._throughput_profiler
        if profiler is not None:
            try:
                profiler.record(
                    "feature_store_reserve_wait_wall",
                    time.perf_counter() - started,
                    component="feature_store",
                    frame_id=int(frame_id),
                )
            except BaseException:
                self._release_pending(frame_id)
                raise

    def _release_pending(self, frame_id: int) -> None:
        with self._condition:
            self._release_pending_locked(frame_id)

    def _release_pending_locked(self, frame_id: int) -> None:
        self._pending_ids.discard(frame_id)
        self._condition.notify_all()

    def _raise_writer_error(self) -> None:
        if self._writer_error is not None:
            raise RuntimeError("feature writer failed") from self._writer_error

    def _ensure_writable(self) -> None:
        if self._closed or not self._accepting_writes:
            raise RuntimeError("feature store is closed")
