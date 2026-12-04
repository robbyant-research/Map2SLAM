"""Profile evidence reading and validation."""

from __future__ import annotations

import json
import math


from pathlib import Path
from dataclasses import dataclass
from map2slam.io.run import read_run_summary, run_artifact


def _nonnegative(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 0
    )


def _jsonl_rows(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def validate_profile_evidence(root: Path, physical_indices) -> None:
    """Reject missing, empty or invalid timing/GPU files in the private stage."""
    validate_profile_rows(
        _jsonl_rows(root / "profile" / "timings.jsonl"),
        _jsonl_rows(root / "profile" / "gpu.jsonl"),
        physical_indices,
    )


def validate_profile_rows(timings, gpu, physical_indices) -> None:
    """Validate decoded evidence, including streaming publication inputs."""
    timing_count = 0

    for row in timings:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("stage"), str)
            or not row["stage"]
        ):
            raise ValueError("Invalid profile timing stage")

        if row.get("clock") == "wall":
            valid = (
                set(row) == {"stage", "clock", "start_s", "end_s"}
                and _nonnegative(row["start_s"])
                and _nonnegative(row["end_s"])
                and row["end_s"] >= row["start_s"]
            )
        elif row.get("clock") == "cuda":
            device = row.get("device")
            valid = (
                set(row) == {"stage", "clock", "device", "duration_s"}
                and isinstance(device, str)
                and device.startswith("cuda:")
                and device[5:].isdigit()
                and _nonnegative(row["duration_s"])
            )
        else:
            valid = False

        if not valid:
            raise ValueError("Invalid profile timing evidence")

        timing_count += 1

    if not timing_count:
        raise ValueError("Profile timing evidence is empty")

    expected = set(physical_indices)
    seen = set()
    last_time = 0.0

    for row in gpu:
        if not isinstance(row, dict) or set(row) != {
            "time_s",
            "physical_index",
            "utilization_pct",
            "memory_mib",
        }:
            raise ValueError("Invalid profile GPU fields")

        index = row["physical_index"]

        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or index not in expected
            or not _nonnegative(row["time_s"])
            or row["time_s"] < last_time
            or not _nonnegative(row["utilization_pct"])
            or row["utilization_pct"] > 100
            or not _nonnegative(row["memory_mib"])
        ):
            raise ValueError("Invalid profile GPU values")

        last_time = row["time_s"]
        seen.add(index)

    if not expected or seen != expected:
        raise ValueError("Profile GPU evidence does not cover every selected GPU")


@dataclass(frozen=True)
class ProfileEvidence:
    timings: list[dict]
    gpu: list[dict]


def _local_file(root: Path, relative: str) -> Path:
    try:
        path = run_artifact(root, relative)
    except ValueError as error:
        raise ValueError(f"Missing run-local profile evidence: {relative}") from error

    if not path.is_file():
        raise ValueError(f"Missing run-local profile evidence: {relative}")
    return path


def load_profile(run: Path) -> ProfileEvidence:
    """The final run.json publication marker and two local files are sufficient."""
    root = Path(run).expanduser().resolve()

    summary = json.loads(_local_file(root, "run.json").read_text(encoding="utf-8"))
    if not isinstance(summary, dict) or summary.get("mode") != "profile":
        raise ValueError("Expected a completed run.json with mode=profile")

    try:
        read_run_summary(root / "run.json", decoded=summary)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid completed profile run: {error}") from error

    timing_path = _local_file(root, "profile/timings.jsonl")
    gpu_path = _local_file(root, "profile/gpu.jsonl")

    timings = [
        json.loads(line)
        for line in timing_path.read_text(encoding="utf-8").splitlines()
    ]
    gpu = [
        json.loads(line)
        for line in gpu_path.read_text(encoding="utf-8").splitlines()
    ]

    indices = {
        row.get("physical_index")
        for row in gpu
        if isinstance(row, dict) and isinstance(row.get("physical_index"), int)
    }
    if any(index < 0 or isinstance(index, bool) for index in indices):
        raise ValueError("Physical GPU indices must be nonnegative integers")

    validate_profile_rows(timings, gpu, indices)

    wall = [row for row in timings if row["clock"] == "wall"]
    if not wall:
        raise ValueError("Profile requires wall-clock activity spans")

    end_s = max(row["end_s"] for row in wall)

    if end_s <= 0:
        raise ValueError("Profile evidence must cover a positive wall interval")

    return ProfileEvidence(timings, gpu)
