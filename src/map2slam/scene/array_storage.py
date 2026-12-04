"""Lossless, run-scoped file backing for immutable CPU arrays."""

from __future__ import annotations

from dataclasses import dataclass
import errno
import gc
import mmap
import os
from pathlib import Path
import queue
import tempfile
import threading
import time

import numpy as np


@dataclass
class _Chunk:
    mapping: mmap.mmap
    path: Path
    address: int
    size: int
    used: int = 0
    flushed: bool = False
    touched: float = 0.0
    released: bool = False


class FileArrayStorage:
    """Append exact array values to private files without discarding history.

    Published arrays own references to their mappings. Closing the storage
    unlinks its files but does not invalidate borrowed arrays (POSIX semantics).
    Callers must stop producers before close. A background worker flushes sealed
    chunks and releases cold mapped pages; the kernel may retain file cache.
    """

    def __init__(self, directory, *, chunk_bytes=256 * 1024**2):
        if os.name != "posix":
            raise RuntimeError("file storage requires POSIX file mappings")
        if chunk_bytes < mmap.PAGESIZE:
            raise ValueError("file storage chunk must hold at least one page")

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self._temporary = tempfile.TemporaryDirectory(
            prefix=".map2slam-cache-", dir=directory,
        )
        self.path = Path(self._temporary.name)
        self._chunk_bytes = int(chunk_bytes)
        self._chunks: list[_Chunk] = []
        self._active: _Chunk | None = None
        self._lock = threading.Lock()
        self._pending = queue.Queue(maxsize=2)
        self._closed = False
        self._error: BaseException | None = None
        self.bytes_written = 0
        self._worker = threading.Thread(
            target=self._writeback, name="array-writeback", daemon=True,
        )
        self._worker.start()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def _check_error(self):
        if self._error is not None:
            raise RuntimeError("file cache writeback failed") from self._error

    def _new_chunk(self, minimum):
        size = max(self._chunk_bytes, minimum)
        size = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
        path = self.path / f"{len(self._chunks):06d}.bin"
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        try:
            # Reserve real space before exposing a mapping: sparse-file writes
            # can otherwise terminate the process with SIGBUS on a full disk.
            self._preallocate(fd, size)
            mapping = mmap.mmap(fd, size, access=mmap.ACCESS_WRITE)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        finally:
            os.close(fd)

        address = np.ndarray((1,), dtype=np.uint8, buffer=mapping).ctypes.data
        chunk = _Chunk(mapping, path, address, size, touched=time.monotonic())
        self._chunks.append(chunk)
        return chunk

    @staticmethod
    def _preallocate(fd, size):
        if hasattr(os, "posix_fallocate"):
            try:
                os.posix_fallocate(fd, 0, size)
                return
            except OSError as exc:
                if exc.errno not in (errno.EOPNOTSUPP, errno.EINVAL, errno.ENOSYS):
                    raise

        block = bytes(min(size, 1024**2))
        remaining = size
        while remaining:
            remaining -= os.write(fd, block[:remaining])

    def copy(self, value, *, readonly=True):
        """Copy a numeric CPU array once into stable file-backed ownership."""
        source = np.asarray(value)
        if source.dtype.hasobject or source.dtype.kind not in "biufc":
            raise ValueError("file cache accepts only numeric arrays")

        with self._lock:
            if self._closed:
                raise RuntimeError("file cache is closed")
            self._check_error()
            if source.nbytes == 0:
                result = source.copy()
            else:
                size = (source.nbytes + 63) // 64 * 64
                if self._active is None or self._active.used + size > self._active.size:
                    if self._active is not None:
                        self._pending.put(self._active)
                        self._active = None
                    self._active = self._new_chunk(size)

                chunk = self._active
                result = np.ndarray(
                    source.shape, dtype=source.dtype,
                    buffer=chunk.mapping, offset=chunk.used,
                )
                np.copyto(result, source, casting="no")
                chunk.used += size
                chunk.touched = time.monotonic()
                self.bytes_written += source.nbytes

            result.setflags(write=not readonly)
            return result

    def copy_tensor(self, value):
        """Retain CPU tensor bits; borrowed tensors remain read-only by contract."""
        import torch

        if value.device.type != "cpu":
            raise ValueError("file cache requires a completed CPU transfer")
        return torch.from_numpy(self.copy(value.detach().numpy(), readonly=False))

    def prefetch(self, value):
        """Advise upcoming reads without materializing another CPU copy."""
        array = np.asarray(value)
        address = array.ctypes.data
        selected = None
        with self._lock:
            if self._closed:
                return
            self._check_error()
            for chunk in self._chunks:
                if chunk.address <= address < chunk.address + chunk.used:
                    chunk.touched = time.monotonic()
                    chunk.released = False
                    selected = chunk
                    break

        if selected is not None and hasattr(os, "posix_fadvise"):
            # File advice releases the GIL and does not hold up publishers
            # while the kernel starts read-ahead for a cold historical query.
            try:
                stream = selected.path.open("rb", buffering=0)
            except FileNotFoundError:
                return

            with stream:
                os.posix_fadvise(
                    stream.fileno(), address - selected.address,
                    array.nbytes, os.POSIX_FADV_WILLNEED,
                )

    def _writeback(self):
        while True:
            try:
                chunk = self._pending.get(timeout=1.)
            except queue.Empty:
                chunk = False

            try:
                if chunk is None:
                    return
                if chunk is not False and self._error is None:
                    self._flush_chunk(chunk)
                    chunk.flushed = True
                if self._error is None and hasattr(mmap, "MADV_DONTNEED"):
                    self._release_cold_chunks()
            except BaseException as exc:
                if self._error is None:
                    self._error = exc
            finally:
                if chunk is not False:
                    self._pending.task_done()

    def _release_cold_chunks(self):
        # A publisher can hold the lock while waiting for a free queue slot.
        if not self._lock.acquire(blocking=False):
            return
        try:
            now = time.monotonic()
            for resident in self._chunks:
                if resident.flushed and not resident.released and now - resident.touched >= 2.0:
                    resident.mapping.madvise(mmap.MADV_DONTNEED)
                    resident.released = True
        finally:
            self._lock.release()

    @staticmethod
    def _flush_chunk(chunk):
        # Unlike mmap.flush() on Python 3.11, fsync releases the GIL while
        # flushing the file's dirty pages, including its shared mappings.
        with chunk.path.open('rb', buffering=0) as stream:
            os.fsync(stream.fileno())

    def close(self):
        with self._lock:
            if self._closed:
                self._check_error()
                return
            self._closed = True
            if self._active is not None:
                self._pending.put(self._active)
                self._active = None

        try:
            try:
                self._pending.join()
            finally:
                self._pending.put(None)
                self._worker.join()
        finally:
            with self._lock:
                self._chunks.clear()

            # Reclaim unreferenced mmaps before unlink/rmdir so network
            # filesystems (NFS/CPFS) do not leave silly-rename placeholders.
            gc.collect()
            try:
                self._temporary.cleanup()
            except OSError as exc:
                if exc.errno not in (errno.ENOTEMPTY, errno.EBUSY):
                    raise
        self._check_error()
