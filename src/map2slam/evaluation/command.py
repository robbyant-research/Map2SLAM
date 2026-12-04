"""Evaluate our SLAM trajectories with evo and write JSON metrics."""

from __future__ import annotations

import json
from pathlib import Path
import re

METRICS = ("ate_rmse_m", "rpe_translation_rmse_m", "rpe_rotation_rmse_deg")
POINTCLOUD_EXTENSIONS = (".ply", ".pcd", ".npy")


def _json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _path(value, base, name):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty path string")

    path = Path(value).expanduser()

    return path if path.is_absolute() else base / path


def resolve_gt_cloud(gt_cloud_dir: Path, sequence: str) -> Path:
    """Resolve a ground-truth point cloud for one sequence from a directory.

    Searches exact sequence names first (``<seq>.ply``, ``<seq>/ground_truth.ply``,
    etc.), then falls back to site-level prefixes by stripping a trailing
    ``-<digits>`` suffix (e.g. ``keble-college-02`` -> ``keble-college.ply``).
    """
    root = Path(gt_cloud_dir).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Ground-truth point-cloud directory does not exist: {root}")

    candidates = [sequence]
    stripped = re.sub(r"-\d+$", "", sequence)
    if stripped and stripped != sequence:
        candidates.append(stripped)

    for stem in candidates:
        direct = [
            root / f"{stem}{ext}"
            for ext in POINTCLOUD_EXTENSIONS
            if (root / f"{stem}{ext}").is_file()
        ]
        if len(direct) == 1:
            return direct[0]
        if len(direct) > 1:
            raise ValueError(f"Multiple ground-truth clouds match {stem} in {root}: {direct}")

        subdir = root / stem
        if subdir.is_dir():
            nested = []
            for name in ("ground_truth", "gt_cloud", "gt", "cloud", stem):
                for ext in POINTCLOUD_EXTENSIONS:
                    candidate = subdir / f"{name}{ext}"
                    if candidate.is_file() and candidate not in nested:
                        nested.append(candidate)
            if len(nested) == 1:
                return nested[0]
            if len(nested) > 1:
                raise ValueError(f"Multiple ground-truth clouds match {stem} in {subdir}: {nested}")

    raise ValueError(
        f"No ground-truth point cloud found for sequence '{sequence}' in {root}"
    )


def _case(case, base):
    from map2slam.evaluation.trajectory import (
        _selected_rows,
        evaluate_files,
        evaluation_protocol,
        file_identity,
    )
    from map2slam.io.run import load_keyframe_ids, read_trajectory_csv, run_artifact

    if not isinstance(case, dict):
        raise ValueError("Each manifest case must be an object")

    allowed = {
        "case_id",
        "dataset",
        "config",
        "sequence",
        "run",
        "reference",
        "estimate",
        "gt_cloud",
        "status",
        "failure_note",
        "keyframes_only",
    }
    unknown = set(case) - allowed
    if unknown:
        raise ValueError(f"Unknown case fields: {sorted(unknown)}")

    case_id = case.get("case_id", "trajectory")
    if not isinstance(case_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", case_id):
        raise ValueError("case_id must use letters, digits, dots, underscores or hyphens")

    if case_id.casefold() == "evaluation":
        raise ValueError("case_id conflicts with the aggregate output filename")

    keyframes_only = case.get("keyframes_only", False)
    if type(keyframes_only) is not bool:
        raise ValueError("keyframes_only must be a JSON boolean")

    protocol = evaluation_protocol(keyframes_only=keyframes_only)

    run = _path(case["run"], base, "run") if "run" in case else None
    if keyframes_only and run is None:
        raise ValueError("Keyframe evaluation requires a run with keyframes/frame_ids.npy")

    identity = {
        "case_id": case_id,
        "dataset": case.get("dataset", run.parent.name if run else "unspecified"),
        "config": case.get("config", "full"),
        "sequence": case.get("sequence", run.name if run else case_id),
    }
    if any(not isinstance(value, str) or not value.strip() for value in identity.values()):
        raise ValueError("case_id, dataset, config and sequence must be nonempty strings")

    if case.get("status") == "failed":
        if not isinstance(case.get("failure_note"), str) or not case["failure_note"].strip():
            raise ValueError("A failed case requires a failure_note")

        result = {
            **protocol,
            "status": "failed",
            "metric_note": case["failure_note"],
            **dict.fromkeys(METRICS),
            "alignment": None,
            "frames": 0,
            "poses_out": 0,
            "pose_coverage": None,
        }
    else:
        if "status" in case:
            raise ValueError(
                "Only explicit status=failed is accepted; measured status comes from "
                "evaluation"
            )

        if run is not None:
            if "estimate" in case:
                raise ValueError("Use either run or estimate in a case")

            estimate = run_artifact(run, "trajectory.csv")
            if "reference" in case:
                reference = _path(case["reference"], base, "reference")
            else:
                reference = run_artifact(run, "reference.csv")
        else:
            if not {"reference", "estimate"}.issubset(case):
                raise ValueError("A measured case needs run, or reference and estimate")

            estimate = _path(case["estimate"], base, "estimate")
            reference = _path(case["reference"], base, "reference")

        frame_ids = load_keyframe_ids(run) if keyframes_only else None
        if run is not None and "reference" not in case and not reference.exists():
            ids = read_trajectory_csv(estimate).frame_ids
            result = {
                **protocol,
                "status": "unavailable",
                "metric_note": "Ground truth is not available",
                **dict.fromkeys(METRICS),
                "alignment": None,
                "frames": 0,
                "poses_out": len(ids),
                "pose_coverage": None,
                "input_files": {"estimate": file_identity(estimate)},
            }
            if frame_ids is not None:
                _selected_rows(ids, frame_ids)
                result["keyframes"] = len(frame_ids)
        else:
            result = evaluate_files(reference, estimate, frame_ids=frame_ids)

    result.update(identity)

    return result


def _pointcloud_kwargs(args):
    from map2slam.evaluation.pointcloud import DEFAULT_THRESHOLDS_M

    thresholds = getattr(args, "thresholds", None)
    return {
        "voxel_size_m": getattr(args, "voxel_size", 0.1),
        "valid_masks_dir": getattr(args, "valid_mask_dir", None),
        "thresholds_m": DEFAULT_THRESHOLDS_M if thresholds is None else tuple(thresholds),
        "icp_max_distance_m": getattr(args, "icp_max_distance", 0.5),
        "icp_max_iterations": getattr(args, "icp_max_iterations", 20),
        "block_points": getattr(args, "block_points", 250_000),
        "min_depth": getattr(args, "min_depth", 1e-4),
        "max_depth": getattr(args, "max_depth", None),
        "min_confidence": getattr(args, "min_confidence", None),
        "skip_before_icp_metrics": bool(getattr(args, "skip_before_icp_metrics", False)),
    }


def _pointcloud_summary(results):
    """Average point-cloud metrics across sequences when every case has them."""
    entries = [r.get("pointcloud") for r in results]
    if not entries or any(entry is None for entry in entries):
        return None

    keys = tuple(entries[0].keys())
    if any(tuple(entry.keys()) != keys for entry in entries):
        return None

    return {
        key: sum(float(entry[key]) for entry in entries) / len(entries)
        for key in keys
    }


def _summaries(results):
    """Average repeats within each sequence, then give each sequence equal weight."""
    group_fields = ("dataset", "config", "protocol", "rpe_pair_population")
    groups = {}
    for result in results:
        key = tuple(result[name] for name in group_fields)
        groups.setdefault(key, {}).setdefault(result["sequence"], []).append(result)

    summaries = []
    for key, sequences in groups.items():
        measured = sum(
            all(result["status"] == "valid" for result in rows)
            for rows in sequences.values()
        )
        summary = dict(zip(group_fields, key))
        summary.update(
            sequences=len(sequences),
            valid_sequences=measured,
            sequence_coverage=measured / len(sequences),
            case_ids=[r["case_id"] for rows in sequences.values() for r in rows],
        )

        for metric in METRICS:
            means = []
            for rows in sequences.values():
                values = [r[metric] for r in rows]
                invalid = any(result["status"] != "valid" for result in rows)
                if invalid or any(value is None for value in values):
                    break

                means.append(sum(values) / len(values))

            summary[metric] = (
                sum(means) / len(means)
                if len(means) == len(sequences)
                else None
            )

        pc_summary = _pointcloud_summary([r for rows in sequences.values() for r in rows])
        if pc_summary is not None:
            summary["pointcloud"] = pc_summary

        summaries.append(summary)

    return summaries


def run(args, parser):
    """Evaluate one run or a generated batch manifest into directory/eval/."""
    try:
        root = args.directory.expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"Result directory does not exist: {root}")

        gt_cloud = getattr(args, "gt_cloud", None)
        gt_cloud_dir = getattr(args, "gt_cloud_dir", None)
        if gt_cloud is not None and gt_cloud_dir is not None:
            raise ValueError("Use either --gt-cloud or --gt-cloud-dir, not both")

        manifest = root / "manifest.json"
        trajectory = root / "trajectory.csv"
        if manifest.exists() and trajectory.exists():
            raise ValueError(f"Result directory contains both manifest.json and trajectory.csv: {root}")

        output = root / "eval"
        if output.is_symlink() or (
            output.exists() and (not output.is_dir() or any(output.iterdir()))
        ):
            raise FileExistsError(f"Evaluation output must be a new or empty directory: {output}")

        if manifest.exists():
            if gt_cloud is not None:
                raise ValueError("Use --gt-cloud-dir for batch manifests; --gt-cloud is for single runs")

            data = json.loads(manifest.read_text())
            if (
                not isinstance(data, dict)
                or set(data) != {"cases"}
                or not isinstance(data["cases"], list)
                or not data["cases"]
                or any(not isinstance(case, dict) for case in data["cases"])
            ):
                raise ValueError('Manifest must be a nonempty {"cases": [...]} object')

            cases = data["cases"]
            ids = [str(case.get("case_id", "trajectory")).casefold() for case in cases]
            if len(ids) != len(set(ids)):
                raise ValueError("Duplicate case_id in manifest")

            if args.keyframes_only:
                cases = [{**case, "keyframes_only": True} for case in cases]
        elif trajectory.is_file():
            case = {
                "run": str(root),
                "keyframes_only": args.keyframes_only,
            }
            if gt_cloud is not None:
                case["gt_cloud"] = str(gt_cloud.expanduser().resolve())
            cases = [case]
        else:
            raise ValueError(f"Result directory needs trajectory.csv or manifest.json: {root}")

        results = []
        pointcloud_reports = {}
        pc_kwargs = None
        for case in cases:
            result = _case(case, root)

            case_gt_cloud = None
            if "gt_cloud" in case:
                case_gt_cloud = _path(case["gt_cloud"], root, "gt_cloud")
            elif gt_cloud_dir is not None:
                case_gt_cloud = resolve_gt_cloud(gt_cloud_dir, result["sequence"])

            if case_gt_cloud is not None and result["status"] != "failed":
                if "run" not in case:
                    raise ValueError("Point-cloud evaluation requires a run directory")

                run_dir = _path(case["run"], root, "run")
                reference_path = (
                    _path(case["reference"], root, "reference")
                    if "reference" in case
                    else None
                )

                from map2slam.evaluation.pointcloud import evaluate_pointcloud

                if pc_kwargs is None:
                    pc_kwargs = _pointcloud_kwargs(args)

                pc_report = evaluate_pointcloud(
                    run_dir,
                    case_gt_cloud,
                    reference_trajectory_path=reference_path,
                    **pc_kwargs,
                )
                result["pointcloud"] = pc_report["metrics_flat"]
                pointcloud_reports[result["case_id"]] = pc_report

            results.append(result)

        report = {
            "results": results,
            "equal_sequence_summary": _summaries(results),
        }
        output.mkdir(exist_ok=True)
        for result in results:
            _json(output / f"{result['case_id']}.json", result)
            if result["case_id"] in pointcloud_reports:
                _json(output / f"{result['case_id']}_pointcloud.json", pointcloud_reports[result["case_id"]])
        _json(output / "evaluation.json", report)

        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    except (ImportError, ValueError, OSError, KeyError) as error:
        parser.error(str(error))
