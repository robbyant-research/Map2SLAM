"""CUDA ownership, memory preparation and shared-backend admission."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
import threading


def _visible_cuda_device(spec, count):
    import torch

    try:
        device = torch.device(spec)
    except RuntimeError as exc:
        raise ValueError(f"{spec!r} must name a visible CUDA GPU.") from exc

    # A bare "cuda" selects the first visible GPU even if the current device changes.
    index = device.index if device.index is not None else 0
    if device.type != "cuda" or not 0 <= index < count:
        raise ValueError(f"{spec!r} must name a visible CUDA GPU ({count} visible).")
    return torch.device("cuda", index)


def resolve_devices(cfg):
    """Prefer a separate backend GPU when one is visible."""
    import torch

    if not torch.cuda.is_available():
        raise ValueError("Tracking requires a visible CUDA GPU.")

    count = torch.cuda.device_count()
    device = _visible_cuda_device(cfg.runtime.tracking_device, count)

    spec = cfg.runtime.backend_device
    if spec == "auto":
        backend_index = next((i for i in range(count) if i != device.index), device.index)
        loop_device = torch.device("cuda", backend_index)
    else:
        loop_device = _visible_cuda_device(spec, count)

    return device, loop_device


def _cuda_memory_fraction(total_bytes: int, limit_gib: float | None = None) -> float:
    """Reserve device headroom while allowing large terminal anchor solves."""
    total_bytes = int(total_bytes)

    if total_bytes <= 0:
        raise ValueError("CUDA total memory must be positive")
    if limit_gib is None:
        return min(0.9, 72 * 1024**3 / total_bytes)
    if limit_gib <= 0:
        raise ValueError("CUDA allocator limit must be positive")

    limit_bytes = int(limit_gib * 1024**3)
    return min(1.0, limit_bytes / total_bytes)


def _prepare_cuda_runtime(cfg):
    import torch

    device, loop_device = resolve_devices(cfg)

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    limit_gib = getattr(cfg.runtime, "cuda_allocator_limit_gib", None)
    for gpu in {device, loop_device}:
        total = torch.cuda.get_device_properties(gpu).total_memory
        torch.cuda.set_per_process_memory_fraction(
            _cuda_memory_fraction(total, limit_gib),
            gpu,
        )

    return device, loop_device


class SerializedGpuStages:
    """Finish queued CUDA work before handing the device to another thread.

    Backend workers must acquire priority admission before this lock. Tracking
    must release it before waiting for backend drain. Holding the lock across
    each stage also excludes concurrent device synchronization during CUDA graph
    capture.
    """

    def __init__(self, synchronize: Callable[[], None]):
        self._lock = threading.RLock()
        self._synchronize = synchronize

    def acquire(self):
        self._lock.acquire()

    def release(self):
        try:
            self._synchronize()
        finally:
            self._lock.release()

    @contextmanager
    def stage(self):
        self.acquire()
        try:
            yield
        finally:
            self.release()


class BackendGpuAdmission:
    """Give queued LC work first access to the shared backend GPU."""

    def __init__(self, *, gpu_stages: SerializedGpuStages | None = None):
        self.gpu_stages = gpu_stages
        self._condition = threading.Condition()
        self._pending_lc = 0
        self._active_lc = False
        self._active_dense = False
        self._closed = False

    def reserve_lc(self):
        with self._condition:
            if self._closed:
                raise RuntimeError('backend GPU admission is closed')

            self._pending_lc += 1
            self._condition.notify_all()

    def cancel_lc(self):
        with self._condition:
            self._pending_lc -= 1
            self._condition.notify_all()

    def begin_lc(self):
        with self._condition:
            self._condition.wait_for(lambda: self._closed or not self._active_dense)

            if self._closed:
                raise RuntimeError('backend GPU admission is closed')

            self._pending_lc -= 1
            self._active_lc = True

        if self.gpu_stages is not None:
            self.gpu_stages.acquire()
            with self._condition:
                closed = self._closed
            if closed:
                self.end_lc()
                raise RuntimeError("backend GPU admission is closed")

    def end_lc(self):
        try:
            if self.gpu_stages is not None:
                self.gpu_stages.release()
        finally:
            with self._condition:
                self._active_lc = False
                self._condition.notify_all()

    def begin_dense(self):
        with self._condition:
            self._condition.wait_for(
                lambda: self._closed or (
                    not self._pending_lc
                    and not self._active_lc
                    and not self._active_dense
                )
            )

            if self._closed:
                raise RuntimeError('backend GPU admission is closed')

            self._active_dense = True

        if self.gpu_stages is not None:
            self.gpu_stages.acquire()
            with self._condition:
                closed = self._closed
            if closed:
                self.end_dense()
                raise RuntimeError("backend GPU admission is closed")

    def end_dense(self):
        try:
            if self.gpu_stages is not None:
                self.gpu_stages.release()
        finally:
            with self._condition:
                self._active_dense = False
                self._condition.notify_all()

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()
