#!/usr/bin/env python3
"""Run a benchmark batch and publish its evaluation manifest on completion."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


SEQUENCES = {
    "oxford": (
        "keble-college-02",
        "keble-college-03",
        "keble-college-04",
        "keble-college-05",
        "observatory-quarter-01",
        "observatory-quarter-02",
        "christ-church-02",
        "christ-church-03",
        "christ-church-05",
        "bodleian-library-02",
    ),
    "vbr": (
        "colosseo_train0",
        "campus_train0",
        "campus_train1",
        "pincio_train0",
        "spagna_train0",
        "diag_train0",
        "ciampino_train1",
    ),
    "kitti": (
        "00",
        "01",
        "02",
        "03",
        "04",
        "05",
        "06",
        "07",
        "08",
        "09",
        "10",
    ),
}


def main(arguments=None):
    parser = argparse.ArgumentParser(
        description="Run all sequences in a benchmark and generate manifest.json.",
    )
    parser.add_argument("dataset", choices=SEQUENCES)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("output_root", type=Path, help="New or empty batch output directory")
    parser.add_argument(
        "--gt-cloud-dir",
        type=Path,
        default=None,
        help="Optional directory of ground-truth point clouds; enables point-cloud evaluation in manifest.json",
    )
    args = parser.parse_args(arguments)

    dataset = args.dataset
    repository = Path(__file__).resolve().parents[1]
    dataset_root = args.dataset_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    config = repository / "configs" / f"{dataset}.yaml"

    try:
        if not dataset_root.is_dir():
            raise ValueError(f"Dataset directory does not exist: {dataset_root}")
        if output_root.exists() and (
            not output_root.is_dir() or any(output_root.iterdir())
        ):
            raise ValueError(f"Batch output must be a new or empty directory: {output_root}")
        if not config.is_file():
            raise ValueError(f"Configuration does not exist: {config}")

        gt_clouds = {}
        if args.gt_cloud_dir is not None:
            sys.path.insert(0, str(repository / "src"))
            from map2slam.evaluation.command import resolve_gt_cloud

            gt_cloud_dir = args.gt_cloud_dir.expanduser().resolve()
            for sequence in SEQUENCES[dataset]:
                gt_clouds[sequence] = resolve_gt_cloud(gt_cloud_dir, sequence)

        output_root.mkdir(parents=True, exist_ok=True)

        cases = []
        for sequence in SEQUENCES[dataset]:
            destination = output_root / sequence
            command = [
                sys.executable, "-m", "map2slam.cli", "run",
                "--config", str(config),
                "--set", f"dataset.root={json.dumps(str(dataset_root))}",
                "--set", f"dataset.sequence={json.dumps(sequence)}",
                "--output", str(destination),
            ]
            print(f"Running {dataset}/{sequence}", flush=True)
            result = subprocess.run(command, cwd=repository)
            if result.returncode:
                print(
                    f"error: {dataset}/{sequence} failed with exit code {result.returncode}; "
                    "manifest.json was not generated",
                    file=sys.stderr,
                )
                return result.returncode if result.returncode > 0 else 128 - result.returncode

            for name in ("trajectory.csv", "run.json"):
                if not (destination / name).is_file():
                    raise ValueError(f"Completed run is missing {name}: {destination}")
            entry = {
                "case_id": f"{dataset}-{sequence}",
                "dataset": dataset,
                "sequence": sequence,
                "run": destination.relative_to(output_root).as_posix(),
            }
            if sequence in gt_clouds:
                entry["gt_cloud"] = str(gt_clouds[sequence])
            cases.append(entry)

        manifest = output_root / "manifest.json"
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_root,
            prefix=".manifest-", suffix=".json", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            try:
                json.dump({"cases": cases}, stream, indent=2)
                stream.write("\n")
                stream.flush()
                os.replace(temporary, manifest)
            finally:
                temporary.unlink(missing_ok=True)
        print(f"Manifest: {manifest}")
        return 0
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
