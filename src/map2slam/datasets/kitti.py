"""KITTI odometry loader.

Directory layout expected under ``cfg.root``:

    sequences/{seq}/image_2/{6-digit}.png    left color camera (used as monocular input)
    sequences/{seq}/times.txt                one float timestamp per line (seconds)
    poses/{seq}.txt                          12-value flattened 3x4 c2w per line
                                             (only present for sequences 00-10)

Emits preprocessed fp32 CHW tensors at aspect-preserving long-edge ``image_size``
resolution (default 518 → (154, 518) for KITTI-aspect), matching the
landscape resize used by the lingbot-map ``droid_w`` preset. Portrait
inputs retain their full extent with height equal to ``image_size``. Full-native RGB
is not re-read anywhere downstream: point-cloud coloring, viewer
thumbnails, and LC pair images all sample the same preprocessed tensor
from the retained frame and window observations. Dataset loaders
are the only disk-image read site in the online pipeline.

Poses convention: KITTI stores per-line 3x4 blocks that give
camera-to-world (c2w) transforms — see e.g. `pykitti.odometry` and the
official devkit ``evaluate_odometry.cpp``. Reference loading inverts these
poses to world-to-camera (W2C) matrices after inference.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from PIL import Image

from map2slam.datasets.images import (
    prepare_rgb_image,
    preprocess_image_file,
)
from map2slam import get_logger

logger = get_logger("datasets.kitti")


class KittiSequence:
    """One KITTI odometry sequence — an iterable of preprocessed color frames.

    Emits fp32 CHW tensors in [0, 1] at aspect-preserving
    long-edge ``image_size`` resolution with both axes patch-aligned.
    ``image_hw_native`` carries the oriented native resolution for callers
    that need to derive model-input dimensions or log native shape.
    """

    supports_parallel_read = True

    def __init__(
        self,
        sequence_id: str,
        n_frames: int,
        image_hw_native: tuple[int, int],
        image_paths: list[Path],
        timestamps: np.ndarray,
        image_size: int = 518,
        patch_size: int = 14,
    ) -> None:
        self.sequence_id = sequence_id
        self.n_frames = n_frames
        self.image_hw_native = image_hw_native

        self._image_paths = image_paths
        self._timestamps = timestamps

        self.image_size = int(image_size)
        self.patch_size = int(patch_size)

    def __len__(self) -> int:
        return self.n_frames

    def __iter__(self) -> Iterator[tuple[int, float, torch.Tensor]]:
        for i in range(self.n_frames):
            yield self[i]

    def __getitem__(self, idx: int) -> tuple[int, float, torch.Tensor]:
        if not 0 <= idx < self.n_frames:
            raise IndexError(
                f"frame index {idx} out of range [0, {self.n_frames})"
            )

        tensor = preprocess_image_file(
            self._image_paths[idx],
            self.image_size,
            self.patch_size,
            expected_hw=self.preprocessed_hw,
        )

        return idx, float(self._timestamps[idx]), tensor

    @property
    def preprocessed_hw(self) -> tuple[int, int]:
        """(H, W) of every emitted preprocessed tensor.

        Derived from ``image_hw_native`` + ``image_size`` + ``patch_size``
        via the shared image preprocessing formula, without an additional decode.
        """
        from map2slam.datasets.images import derive_preprocessed_hw

        return derive_preprocessed_hw(
            self.image_hw_native, self.image_size, self.patch_size,
        )


class KittiLoader:
    """Load a single KITTI odometry sequence into a :class:`KittiSequence`."""

    def load_inputs(
        self,
        cfg,
        image_size: int = 518,
        patch_size: int = 14,
    ) -> KittiSequence:
        if cfg.root is None or cfg.sequence is None:
            raise ValueError("KittiLoader requires cfg.root and cfg.sequence")

        root = Path(cfg.root)
        seq_dir = root / "sequences" / cfg.sequence

        if not seq_dir.exists():
            raise FileNotFoundError(f"KITTI sequence dir not found: {seq_dir}")

        image_dir = seq_dir / "image_2"

        if not image_dir.exists():
            raise FileNotFoundError(f"image_2 dir not found: {image_dir}")

        image_paths = sorted(
            p for p in image_dir.iterdir()
            if p.suffix.lower() in (".png", ".jpg")
        )

        if not image_paths:
            raise FileNotFoundError(f"no color images found in {image_dir}")

        n_frames = len(image_paths)

        # Inspect the oriented size; frames are preprocessed when requested.
        with Image.open(image_paths[0]) as img0:
            image = prepare_rgb_image(img0)
            image_hw_native = (image.height, image.width)

        # Timestamps
        times_path = seq_dir / "times.txt"

        if times_path.exists():
            timestamps = np.loadtxt(times_path, dtype=np.float64, ndmin=1)

            if timestamps.ndim != 1 or timestamps.shape[0] != n_frames:
                raise ValueError(
                    f"times.txt has shape {timestamps.shape} but image_2 "
                    f"has {n_frames} frames"
                )
        else:
            # Fallback: 10 Hz nominal (KITTI native rate)
            timestamps = np.arange(n_frames, dtype=np.float64) * 0.1

        return KittiSequence(
            sequence_id=f"kitti/{cfg.sequence}",
            n_frames=n_frames,
            image_hw_native=image_hw_native,
            image_paths=image_paths,
            timestamps=timestamps,
            image_size=image_size,
            patch_size=patch_size,
        )

    def load_reference(
        self, cfg, *, captured: KittiSequence
    ) -> np.ndarray | None:
        """Return float64 [N, 4, 4] W2C benchmark poses, or None if absent.

        Called after inference; never opens an image.
        """
        expected_id = f"kitti/{cfg.sequence}"

        if captured.sequence_id != expected_id:
            raise ValueError("captured KITTI sequence identity changed")

        path = Path(cfg.root) / "poses" / f"{cfg.sequence}.txt"

        poses = (
            _load_kitti_poses_as_w2c(path, captured.n_frames)
            if path.exists()
            else None
        )

        return poses


def _load_kitti_poses_as_w2c(poses_path: Path, expected_n: int) -> np.ndarray:
    """Load KITTI ``poses/{seq}.txt`` and return per-frame w2c 4x4.

    File format: N lines, each with 12 floats = flattened 3x4 c2w block
    (camera-i pose in the frame-0 camera coordinate system). We invert
    each 4x4 to return W2C reference poses.
    """
    raw = np.loadtxt(poses_path, dtype=np.float64, ndmin=2)  # [N, 12]

    if raw.ndim != 2 or raw.shape[1] != 12:
        raise ValueError(
            f"poses file {poses_path} bad shape {raw.shape}, expected [N, 12]"
        )

    n = raw.shape[0]
    if n != expected_n:
        raise ValueError(
            f"poses count {n} != image count {expected_n} in {poses_path}"
        )

    T_c2w = np.zeros((n, 4, 4), dtype=np.float64)
    T_c2w[:, :3, :4] = raw.reshape(n, 3, 4)
    T_c2w[:, 3, 3] = 1.0

    return np.linalg.inv(T_c2w)
