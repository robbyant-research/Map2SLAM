"""Bounded prefetch with ordered delivery and optional parallel frame loading."""

from __future__ import annotations

from dataclasses import dataclass
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import queue
import threading
import time
from typing import Any, Callable, Iterable, Iterator, Optional


@dataclass(frozen=True)
class PrefetchStats:
    capacity: int
    produced: int
    consumed: int
    high_water: int
    closed_early: bool


@dataclass(frozen=True)
class _WorkerFailure:
    error: BaseException


class DatasetPrefetchIterator(Iterator[Any]):
    """Deliver an ordered bounded FIFO, optionally decoding independent inputs.

    The worker is the sole iterator over ``source``. ``limit`` is applied in
    the worker, so prefetch never reads beyond the configured max-frame cap.
    ``load`` may run concurrently; the source iterator is never shared between
    threads. At most ``workers`` loads are in flight in addition to the FIFO.
    """

    _END = object()

    def __init__(
        self,
        source: Iterable[Any],
        *,
        capacity: int,
        limit: Optional[int] = None,
        profiler: object | None = None,
        thread_name: str = "DatasetPrefetch",
        load: Callable[[Any], Any] | None = None,
        workers: int = 1,
    ) -> None:
        if capacity <= 0:
            raise ValueError("prefetch capacity must be positive")

        if limit is not None and limit < 0:
            raise ValueError("prefetch limit must be non-negative")

        if workers < 1 or (workers > 1 and load is None):
            raise ValueError("parallel prefetch requires a loader and positive worker count")

        self._source = source
        self.capacity = int(capacity)
        self.limit = None if limit is None else int(limit)
        self._profiler = profiler
        self._load = load
        self.workers = int(workers)
        self._thread_name = thread_name

        self._queue: queue.Queue[Any] = queue.Queue(maxsize=self.capacity)
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name=thread_name,
            daemon=True,
        )

        self._produced = 0
        self._consumed = 0
        self._high_water = 0
        self._closed = False
        self._finished = False
        self._closed_early = False

        self._thread.start()

    def __iter__(self) -> "DatasetPrefetchIterator":
        return self

    def __next__(self) -> Any:
        if self._finished:
            raise StopIteration

        profiler_enabled = bool(getattr(self._profiler, "enabled", False))
        started = time.perf_counter() if profiler_enabled else 0.0
        qsize_before = self._queue.qsize()

        item = self._queue.get()
        self._queue.task_done()

        if profiler_enabled:
            self._profiler.record(
                "input_prefetch_wait_wall",
                time.perf_counter() - started,
                consumed=self._consumed,
                qsize_before=qsize_before,
                qsize_after=self._queue.qsize(),
                queue_capacity=self.capacity,
            )

        if item is self._END:
            self._finished = True
            self.close()
            raise StopIteration

        if isinstance(item, _WorkerFailure):
            self._finished = True
            error = item.error
            self.close()
            raise RuntimeError("dataset prefetch worker failed") from error

        self._consumed += 1
        return item

    @property
    def stats(self) -> PrefetchStats:
        return PrefetchStats(
            capacity=self.capacity,
            produced=self._produced,
            consumed=self._consumed,
            high_water=self._high_water,
            closed_early=self._closed_early,
        )

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def close(self, timeout: float = 5.0) -> None:
        if self._closed:
            return

        self._closed = True
        if not self._finished and self._consumed < self._produced:
            self._closed_early = True

        self._stop.set()

        while True:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                break

        self._thread.join(timeout=timeout)

        if self._thread.is_alive():
            raise TimeoutError("dataset prefetch worker did not stop")

    def _put(self, item: Any) -> bool:
        profiler_enabled = bool(getattr(self._profiler, "enabled", False))
        started = time.perf_counter() if profiler_enabled else 0.0
        qsize_before = self._queue.qsize()

        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.05)
                self._high_water = max(self._high_water, self._queue.qsize())

                if profiler_enabled:
                    self._profiler.record(
                        "input_prefetch_producer_block_wall",
                        time.perf_counter() - started,
                        produced=self._produced,
                        qsize_before=qsize_before,
                        qsize_after=self._queue.qsize(),
                        queue_capacity=self.capacity,
                    )
                return True
            except queue.Full:
                continue

        return False

    def _run(self) -> None:
        iterator = None

        try:
            iterator = self._loaded_items() if self._load is not None else iter(self._source)
            while self.limit is None or self._produced < self.limit:
                profiler_enabled = self._load is None and bool(
                    getattr(self._profiler, "enabled", False)
                )
                started = time.perf_counter() if profiler_enabled else 0.0

                try:
                    item = next(iterator)
                except StopIteration:
                    break

                frame_id = (
                    int(item[0])
                    if isinstance(item, tuple) and item else None
                )

                if profiler_enabled:
                    self._profiler.record(
                        "input_decode_preprocess_wall",
                        time.perf_counter() - started,
                        raw_ordinal=self._produced,
                        frame_id=frame_id,
                    )

                if not self._put(item):
                    return
                self._produced += 1
        except BaseException as exc:  # noqa: BLE001 - transported to consumer
            self._put(_WorkerFailure(exc))
            return
        finally:
            close = getattr(iterator, "close", None)
            if close is not None:
                close()

        self._put(self._END)

    def _decode(self, ordinal: int, value: Any) -> Any:
        started = time.perf_counter()
        item = self._load(value)
        if bool(getattr(self._profiler, "enabled", False)):
            frame_id = int(item[0]) if isinstance(item, tuple) and item else None
            self._profiler.record(
                "input_decode_preprocess_wall", time.perf_counter() - started,
                raw_ordinal=ordinal, frame_id=frame_id,
            )
        return item

    def _loaded_items(self) -> Iterator[Any]:
        source = enumerate(islice(self._source, self.limit))
        if self.workers == 1:
            for ordinal, value in source:
                if self._stop.is_set():
                    return
                yield self._decode(ordinal, value)
            return

        pending = deque()
        with ThreadPoolExecutor(
            max_workers=self.workers, thread_name_prefix=self._thread_name + "Load",
        ) as executor:
            try:
                for _ in range(self.workers):
                    item = next(source, None)
                    if item is None or self._stop.is_set():
                        break
                    pending.append(executor.submit(self._decode, *item))
                while pending and not self._stop.is_set():
                    yield pending.popleft().result()
                    item = next(source, None)
                    if item is not None and not self._stop.is_set():
                        pending.append(executor.submit(self._decode, *item))
            finally:
                for future in pending:
                    future.cancel()

    def __enter__(self) -> "DatasetPrefetchIterator":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()
