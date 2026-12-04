"""Wall-clock timing and persistent GPU sampling for profile runs."""

from __future__ import annotations

import json
import math
import threading
import time
import torch
import os
import signal
import subprocess
import tempfile

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


class RuntimeTimingLedger:
    """Keep wall spans on one run clock and CUDA durations on their own devices.

    Existing component hooks may pass attribution metadata. It is deliberately
    discarded: evidence contains only the stage and the measurements needed by
    the profile plot. CUDA events never supply wall timestamps.
    """

    def __init__(self, *, started_s: float | None = None) -> None:
        self.started_s = time.perf_counter() if started_s is None else float(started_s)

        if not math.isfinite(self.started_s):
            raise ValueError("runtime timing origin must be finite")

        self._lock = threading.Lock()
        self._records: list[dict[str, Any]] = []
        self._pending_cuda: list[tuple[str, str, Any, Any]] = []

    @property
    def enabled(self) -> bool:
        """Keep existing optional profiler hooks active when a ledger exists."""
        return True

    @contextmanager
    def scope(self, **metadata: Any) -> Iterator[None]:
        """Accept existing component scopes without retaining call metadata."""
        yield

    def record_interval(
        self,
        stage: str,
        start_s: float,
        end_s: float,
        **metadata: Any,
    ) -> None:
        start_s = float(start_s) - self.started_s
        end_s = float(end_s) - self.started_s

        if (
            not math.isfinite(start_s)
            or not math.isfinite(end_s)
            or start_s < 0
            or end_s < start_s
        ):
            raise ValueError("runtime timing interval is invalid")

        row = {
            "stage": str(stage),
            "clock": "wall",
            "start_s": start_s,
            "end_s": end_s,
        }

        with self._lock:
            self._records.append(row)

    def record(self, stage: str, duration_s: float, **metadata: Any) -> None:
        """Adapt existing wall-duration hooks to the shared run clock."""
        duration = float(duration_s)
        if not math.isfinite(duration) or duration < 0:
            raise ValueError("runtime timing duration is invalid")

        ended = time.perf_counter()
        self.record_interval(stage, ended - duration, ended)

    @contextmanager
    def cpu_span(self, stage: str, **metadata: Any) -> Iterator[None]:
        started = time.perf_counter()

        try:
            yield
        finally:
            self.record_interval(stage, started, time.perf_counter())

    @contextmanager
    def cuda_span(
        self,
        stage: str,
        *,
        device: torch.device | str,
        **metadata: Any,
    ) -> Iterator[None]:
        target = torch.device(device)
        if target.type != "cuda" or not torch.cuda.is_available():
            yield
            return

        if target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())

        with torch.cuda.device(target):
            stream = torch.cuda.current_stream(target)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record(stream)

        try:
            yield
        finally:
            with torch.cuda.device(target):
                end_event.record(stream)

            with self._lock:
                self._pending_cuda.append(
                    (str(stage), str(target), start_event, end_event)
                )

    def resolve_cuda(self, *, wait: bool = False) -> None:
        """Resolve ready events, or wait for every recorded event after EOS."""
        with self._lock:
            pending = self._pending_cuda
            self._pending_cuda = []

        resolved = []
        still_pending = []

        try:
            for index, (stage, device, start, end) in enumerate(pending):
                if wait:
                    end.synchronize()
                elif not end.query():
                    still_pending.append((stage, device, start, end))
                    continue

                duration = float(start.elapsed_time(end)) / 1000.0
                if not math.isfinite(duration) or duration < 0:
                    raise ValueError("runtime CUDA duration is invalid")

                resolved.append(
                    {
                        "stage": stage,
                        "clock": "cuda",
                        "device": device,
                        "duration_s": duration,
                    }
                )
        except BaseException:
            still_pending.extend(pending[index:])
            raise
        finally:
            with self._lock:
                self._records.extend(resolved)
                self._pending_cuda.extend(still_pending)

    def snapshot(self) -> tuple[dict[str, Any], ...]:
        """Return only completed evidence; pending CUDA events stay internal."""
        self.resolve_cuda()

        with self._lock:
            return tuple(dict(row) for row in self._records)

    def write(self, root: str | Path) -> Path:
        """Write the single evidence file after all runtime producers join."""
        self.resolve_cuda(wait=True)
        records = self.snapshot()

        output = Path(root) / "profile"
        output.mkdir(parents=True, exist_ok=True)
        path = output / "timings.jsonl"
        rows = (
            json.dumps(row, sort_keys=True, allow_nan=False) + "\n"
            for row in records
        )

        path.write_text("".join(rows), encoding="utf-8")
        return path


def resolve_physical_indices(devices) -> tuple[int, ...]:
    """Translate logical CUDA devices without writing device identity metadata."""
    catalog = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    )

    identities = {}
    for line in catalog.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 2 or not fields[0].isdigit() or not fields[1]:
            raise ValueError("Invalid NVIDIA GPU identity response")

        index = int(fields[0])
        if index in identities:
            raise ValueError("Duplicate NVIDIA physical GPU index")

        identities[index] = fields[1]

    if not identities:
        raise ValueError("NVIDIA GPU identity response is empty")

    visible_spec = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible = None if visible_spec is None else visible_spec.split(",")

    try:
        import torch
    except ImportError:
        properties_reader = None
    else:
        properties_reader = getattr(torch.cuda, "get_device_properties", None)

    physical = []
    for device in devices:
        if device.type != "cuda" or device.index is None or device.index < 0:
            raise ValueError("GPU sampling requires explicit logical CUDA devices")

        token = ""
        if properties_reader is not None:
            properties = properties_reader(device)
            runtime_uuid = getattr(properties, "uuid", None)
            if runtime_uuid:
                token = str(runtime_uuid)

        if token:
            # CUDA's default ordering need not match nvidia-smi's physical index.
            # Prefer the runtime UUID even when visibility was given numerically.
            if not token.startswith("GPU-"):
                token = "GPU-" + token
        elif visible is not None:
            if device.index >= len(visible):
                raise ValueError("CUDA device is outside CUDA_VISIBLE_DEVICES")

            token = visible[device.index].strip()
        else:
            raise ValueError("GPU mapping requires CUDA_VISIBLE_DEVICES or CUDA UUIDs")

        if token.isdigit():
            matches = [int(token)] if int(token) in identities else []
        else:
            matches = [
                index for index, uuid in identities.items()
                if token.startswith("GPU-") and uuid.lower().startswith(token.lower())
            ]

        if len(matches) != 1:
            raise ValueError(f"Cannot map CUDA GPU identity {token!r} to a physical GPU")

        physical.append(matches[0])

    if not physical or len(set(physical)) != len(physical):
        raise ValueError("GPU sampling requires distinct physical devices")

    return tuple(physical)


class GpuMonitor:
    """Own one nvidia-smi process and its joined output reader."""

    def __init__(self, path: Path, devices, *, started_s: float) -> None:
        self.path = Path(path)
        self.started_s = float(started_s)

        if not math.isfinite(self.started_s):
            raise ValueError("GPU sample origin must be finite")

        self.physical_indices = resolve_physical_indices(devices)

        self._process = None
        self._thread = None
        self._stderr = None
        self._stream = None
        self._ready = threading.Event()
        self._stopping = False
        self._stopped = False
        self._error = None
        self._seen = set()

    def start(self) -> None:
        """Require initial samples from every selected GPU before computation."""
        if self._process is not None:
            raise RuntimeError("GPU monitor already started")

        self.path.parent.mkdir(parents=True, exist_ok=True)

        try:
            self._stream = self.path.open("x", encoding="utf-8")
            self._stderr = tempfile.TemporaryFile(mode="w+t", encoding="utf-8")
            self._process = subprocess.Popen(
                [
                    "nvidia-smi",
                    "-i",
                    ",".join(map(str, self.physical_indices)),
                    "--query-gpu=index,utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                    "-lms",
                    "100",
                ],
                stdout=subprocess.PIPE,
                stderr=self._stderr,
                text=True,
                bufsize=1,
            )

            self._thread = threading.Thread(
                target=self._read,
                name="map2slam-gpu-monitor",
            )
            self._thread.start()

            if not self._ready.wait(timeout=5):
                raise RuntimeError("GPU sampling produced no complete initial sample")

            if self._error is not None:
                raise RuntimeError("GPU sampling failed") from self._error
        except BaseException:
            try:
                self.stop()
            except Exception:
                # The startup error remains primary after cleanup is attempted.
                pass

            raise

    def _read(self) -> None:
        try:
            for line in self._process.stdout:
                fields = [field.strip() for field in line.split(",")]
                if len(fields) != 3:
                    raise ValueError("Invalid NVIDIA GPU sample response")

                index = int(fields[0])
                utilization = float(fields[1])
                memory = float(fields[2])
                sampled_s = time.perf_counter() - self.started_s

                if (
                    index not in self.physical_indices
                    or not math.isfinite(utilization)
                    or not 0 <= utilization <= 100
                    or not math.isfinite(memory)
                    or memory < 0
                    or not math.isfinite(sampled_s)
                    or sampled_s < 0
                ):
                    raise ValueError("Invalid NVIDIA GPU sample values")

                row = {
                    "time_s": sampled_s,
                    "physical_index": index,
                    "utilization_pct": utilization,
                    "memory_mib": memory,
                }

                self._stream.write(json.dumps(row, allow_nan=False) + "\n")
                self._stream.flush()

                self._seen.add(index)
                if self._seen == set(self.physical_indices):
                    self._ready.set()

            returncode = self._process.wait()
            if not self._stopping or returncode not in (0, -signal.SIGTERM):
                raise RuntimeError(f"GPU sampling exited unexpectedly ({returncode})")
        except BaseException as error:
            self._error = error
            self._ready.set()

    def stop(self) -> None:
        """Stop, reap, join and validate on both success and exception paths."""
        if self._stopped:
            return

        process = self._process
        unexpected_exit = process is not None and process.poll() is not None
        stop_timeout = False
        self._stopping = True
        if process is not None:
            if process.poll() is None:
                process.terminate()

            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                stop_timeout = True
                process.kill()
                process.wait(timeout=5)

            if self._thread is not None and self._thread.ident is not None:
                # Once the sole stdout producer is reaped, its reader reaches
                # EOF. Finish the join before the stage can be removed.
                self._thread.join()

            if process.stdout is not None:
                process.stdout.close()

        detail = ""

        try:
            if self._stream is not None:
                self._stream.close()
        finally:
            if self._stderr is not None:
                self._stderr.seek(0)
                detail = self._stderr.read().strip()
                self._stderr.close()
                self._stderr = None

        self._stopped = True

        if self._error is not None or unexpected_exit or stop_timeout:
            raise RuntimeError(
                f"GPU sampling failed{': ' + detail if detail else ''}"
            ) from self._error

        if self._seen != set(self.physical_indices):
            raise RuntimeError("GPU sampling did not cover every selected physical GPU")
