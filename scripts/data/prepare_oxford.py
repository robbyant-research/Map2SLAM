#!/usr/bin/env python3
"""Prepare full Oxford Spires cam0 inputs, preserving missing-reference frames.

Adapted from Robbyant/lingbot-map preprocess/oxford.py (Apache-2.0).
Rectification and base-to-camera conversion are preserved. The final paper
protocol retains every cam0 image, writing a complete NaN pose for missing GT.
Optional TLS projection writes per-frame valid masks and a visible reference cloud.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import zipfile

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

SEQUENCES = (
    "2024-03-12-keble-college-02",
    "2024-03-12-keble-college-03",
    "2024-03-12-keble-college-04",
    "2024-03-12-keble-college-05",
    "2024-03-13-observatory-quarter-01",
    "2024-03-13-observatory-quarter-02",
    "2024-03-18-christ-church-02",
    "2024-03-18-christ-church-03",
    "2024-03-20-christ-church-05",
    "2024-05-20-bodleian-library-02",
)
MAX_TIME_GAP = 0.1


def load_calibration(root: Path):
    calibration = yaml.safe_load((root / "calibration/cam0.yaml").read_text())

    values = calibration["camera_matrix"]["data"]
    matrix = np.array(
        [
            [values[0], 0.0, values[2]],
            [0.0, values[4], values[5]],
            [0.0, 0.0, 1.0],
        ]
    )
    distortion = np.array(calibration["distortion_coefficients"]["data"], dtype=float)
    width, height = int(calibration["image_width"]), int(calibration["image_height"])

    extrinsics = yaml.safe_load((root / "calibration/cam-lidar-imu.yaml").read_text())
    camera_lidar = np.array(extrinsics["cam0"]["T_cam_lidar"], dtype=float).reshape(4, 4)

    base_lidar = np.eye(4)
    base_lidar[0, 0] = -1.0
    base_lidar[1, 1] = -1.0
    base_lidar[2, 3] = 0.124

    base_camera = np.linalg.inv(camera_lidar @ np.linalg.inv(base_lidar))

    return matrix, distortion, width, height, base_camera


def match_reference(timestamp: float, reference: np.ndarray, base_camera: np.ndarray):
    """Keep the original nearest-row rule and 0.1-second acceptance boundary."""
    row = int(np.argmin(np.abs(reference[:, 0] - timestamp)))
    gap = float(abs(reference[row, 0] - timestamp))
    if gap > MAX_TIME_GAP:
        return np.full((4, 4), np.nan), None, gap

    world_base = np.eye(4)
    world_base[:3, :3] = Rotation.from_quat(reference[row, 4:8]).as_matrix()
    world_base[:3, 3] = reference[row, 1:4]

    return world_base @ base_camera, row, gap


def prepare_sequence(
    root: Path, output: Path, sequence: str, *,
    with_gt_geometry=False, geometry_device="cuda:0", tls_resolution="1cm",
):
    import cv2

    source = root / "sequences" / sequence
    destination = output / sequence[11:]

    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError(f"Output must be a new or empty directory: {destination}")

    reference = np.loadtxt(source / "processed/trajectory/gt-tum.txt", ndmin=2)

    if (
        reference.shape[1] != 8
        or not len(reference)
        or not np.isfinite(reference).all()
        or np.any(np.diff(reference[:, 0]) < 0)
    ):
        raise ValueError("Expected a finite, time-ordered TUM base-frame reference")

    matrix, distortion, width, height, base_camera = load_calibration(root)

    rectified_matrix = matrix.copy()
    rectified_matrix[0, 2], rectified_matrix[1, 2] = width / 2.0, height / 2.0
    maps = cv2.fisheye.initUndistortRectifyMap(
        matrix, distortion, np.eye(3), rectified_matrix, (width, height), cv2.CV_32FC1
    )

    poses = []
    timestamps = []
    with zipfile.ZipFile(source / "raw/images.zip") as archive:
        members = [
            (float(Path(name).stem), name)
            for name in archive.namelist()
            if name.startswith("cam0/") and name.lower().endswith(".jpg")
        ]

        if not members:
            raise ValueError(f"No cam0 JPEG images: {source}")

        members.sort(key=lambda item: item[0])

        acquisition_times = np.array([timestamp for timestamp, _ in members])
        if (
            not np.isfinite(acquisition_times).all()
            or np.any(np.diff(acquisition_times) <= 0)
        ):
            raise ValueError(
                "cam0 acquisition timestamps must be finite and strictly increasing"
            )

        geometry = None
        if with_gt_geometry:
            if __package__:
                from .oxford_projection import GroundTruthExporter
            else:
                from oxford_projection import GroundTruthExporter

            image_mask = cv2.remap(
                np.ones((height, width), dtype=np.uint8),
                *maps, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
            geometry = GroundTruthExporter(
                root, sequence, destination, rectified_matrix, image_mask,
                geometry_device, tls_resolution,
            )

        (destination / "images").mkdir(parents=True, exist_ok=True)

        for index, (timestamp, name) in enumerate(members):
            pose, _, _ = match_reference(timestamp, reference, base_camera)

            image = cv2.imdecode(
                np.frombuffer(archive.read(name), dtype=np.uint8), cv2.IMREAD_COLOR
            )

            if image is None or image.shape[:2] != (height, width):
                raise ValueError(f"Image cannot be decoded at its calibrated size: {name}")

            image = cv2.remap(
                image,
                *maps,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )

            relative = f"images/{index:06d}.png"
            if not cv2.imwrite(str(destination / relative), image):
                raise OSError(f"Image write failed: {destination / relative}")

            poses.append(pose)
            timestamps.append(timestamp)
            if geometry is not None:
                geometry.add(index, pose)

    poses = np.asarray(poses)

    np.savetxt(destination / "timestamps.txt", timestamps, fmt="%.17g")

    intrinsics = (
        rectified_matrix[0, 0],
        rectified_matrix[1, 1],
        rectified_matrix[0, 2],
        rectified_matrix[1, 2],
        width,
        height,
    )

    (destination / "intrinsics.txt").write_text(
        "%.10f %.10f %.10f %.10f %d %d\n" % intrinsics
    )

    with (destination / "reference.csv").open("w", newline="") as stream:
        stream.write("# frame_id,timestamp,12 c2w floats (row-major 3x4)\n")
        writer = csv.writer(stream)
        for index, (timestamp, pose) in enumerate(zip(timestamps, poses)):
            writer.writerow([index, timestamp, *pose[:3].reshape(-1)])

    if geometry is not None:
        geometry.finish()

    missing = np.flatnonzero(~np.isfinite(poses).all(axis=(1, 2)))
    print(f"{destination}: {len(poses)} images, {len(missing)} missing reference poses")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir", type=Path, required=True,
        help="Raw Oxford root containing calibration/ and sequences/",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/oxford"))
    parser.add_argument(
        "--sequence", choices=SEQUENCES, action="append",
        help="Repeat to select scenes; default: all ten paper scenes",
    )

    parser.add_argument("--with-gt-geometry", action="store_true", help="Export visible TLS points and valid masks")
    parser.add_argument("--geometry-device", default="cuda:0", help="TLS projection device, e.g. cuda:0 or cpu")
    parser.add_argument("--tls-resolution", choices=("1cm", "5cm"), default="1cm")
    args = parser.parse_args()

    for sequence in args.sequence or SEQUENCES:
        try:
            prepare_sequence(
                args.dataset_dir, args.output_dir, sequence,
                with_gt_geometry=args.with_gt_geometry, geometry_device=args.geometry_device,
                tls_resolution=args.tls_resolution,
            )
        except Exception as error:
            print(f"error: {sequence}: {error}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
