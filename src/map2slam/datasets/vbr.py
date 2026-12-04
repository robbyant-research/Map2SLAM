"""VBR aligned-sequence loader with evaluation-only reference poses.

Expected layout under ``cfg.root``::

    {sequence}_processed_aligned/rgb/{frame_id:06d}.png
    {sequence}_processed_aligned/camera_pose.txt

``camera_pose.txt`` uses TUM columns
``frame_id tx ty tz qx qy qz qw``. Depending on the processed sequence, the
first column is either the RGB source-frame identity or the zero-based
processed-row index. It is not a physical timestamp. Runtime timestamps are
nominal 10 Hz over the processed frame order because no physical timestamps
are shipped in this processed copy.

The aligned trajectory is used as an evaluation reference. The
repository copy provides no sensor/source accuracy chain that would justify
calling it sensor-grade GT.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from PIL import Image

from map2slam.datasets.images import (
    derive_preprocessed_hw,
    prepare_rgb_image,
    preprocess_image_file,
)
from map2slam.datasets.reference import invert_c2w_to_w2c, parse_tum_trajectory
from map2slam import get_logger

logger = get_logger("datasets.vbr")

_NOMINAL_FPS = 10.0


class VbrSequence:
    """One processed VBR trajectory at raw-frame density."""

    supports_parallel_read = True

    def __init__(
        self,
        *,
        sequence_id: str,
        image_hw_native: tuple[int, int],
        image_paths: list[Path],
        timestamps: np.ndarray,
        image_size: int = 518,
        patch_size: int = 14,
    ) -> None:
        self.sequence_id = sequence_id
        self.n_frames = len(image_paths)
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
            raise IndexError(f"frame index {idx} out of range [0, {self.n_frames})")

        tensor = preprocess_image_file(
            self._image_paths[idx],
            self.image_size,
            self.patch_size,
            expected_hw=self.preprocessed_hw,
        )

        return idx, float(self._timestamps[idx]), tensor

    @property
    def preprocessed_hw(self) -> tuple[int, int]:
        return derive_preprocessed_hw(
            self.image_hw_native,
            self.image_size,
            self.patch_size,
        )


class VbrLoader:
    """Load one ``*_processed_aligned`` VBR trajectory."""

    def load_inputs(
        self,
        cfg,
        image_size: int = 518,
        patch_size: int = 14,
    ) -> VbrSequence:
        if cfg.root is None or cfg.sequence is None:
            raise ValueError("VbrLoader requires cfg.root and cfg.sequence")

        root = Path(cfg.root)
        requested = str(cfg.sequence)
        dirname = (
            requested
            if requested.endswith("_processed_aligned")
            else f"{requested}_processed_aligned"
        )
        seq_dir = root / dirname

        if not seq_dir.is_dir():
            raise FileNotFoundError(f"VBR sequence dir not found: {seq_dir}")

        image_dir = seq_dir / "rgb"

        image_paths = sorted(
            (p for p in image_dir.glob("*.png")),
            key=lambda p: int(p.stem),
        )

        if not image_paths:
            raise FileNotFoundError(f"no six-digit PNG frames in {seq_dir / 'rgb'}")

        frame_ids = np.asarray([int(p.stem) for p in image_paths], dtype=np.int64)

        if frame_ids[0] < 0 or np.any(np.diff(frame_ids) <= 0):
            raise ValueError(
                "VBR processed RGB identities must be strictly increasing "
                "non-negative integers; "
                f"got first/last={frame_ids[0]}/{frame_ids[-1]}"
            )

        with Image.open(image_paths[0]) as source:
            image = prepare_rgb_image(source)
            W, H = image.size

        timestamps = (
            np.arange(len(image_paths), dtype=np.float64) / _NOMINAL_FPS
        )

        sequence_name = dirname.removesuffix("_processed_aligned")

        logger.info(
            "vbr loader: %s | %d frames | native %dx%d",
            sequence_name,
            len(image_paths),
            H,
            W,
        )

        return VbrSequence(
            sequence_id=f"vbr/{sequence_name}",
            image_hw_native=(H, W),
            image_paths=image_paths,
            timestamps=timestamps,
            image_size=image_size,
            patch_size=patch_size,
        )

    def load_reference(
        self, cfg, *, captured: VbrSequence
    ) -> np.ndarray | None:
        """Return float64 [N, 4, 4] W2C references, or None if the file is absent."""
        expected_name = str(cfg.sequence).removesuffix("_processed_aligned")

        if captured.sequence_id != f"vbr/{expected_name}":
            raise ValueError("captured VBR sequence identity changed")

        dirname = f"{expected_name}_processed_aligned"
        path = Path(cfg.root) / dirname / "camera_pose.txt"

        if not path.exists():
            return None

        pose_ids_float, poses_c2w = parse_tum_trajectory(path)

        finite_ids = np.all(np.isfinite(pose_ids_float))
        pose_ids = pose_ids_float.astype(np.int64)
        frame_ids = np.asarray(
            [int(item.stem) for item in captured._image_paths], dtype=np.int64,
        )

        if (
            not finite_ids
            or len(poses_c2w) != captured.n_frames
            or not np.array_equal(pose_ids_float, pose_ids.astype(np.float64))
        ):
            raise ValueError("VBR reference identity/count is invalid")

        local_ids = np.arange(captured.n_frames, dtype=np.int64)
        if not (
            np.array_equal(pose_ids, frame_ids)
            or np.array_equal(pose_ids, local_ids)
        ):
            raise ValueError("VBR reference identities do not match captured RGB frames")

        poses = np.stack(
            [invert_c2w_to_w2c(pose) for pose in poses_c2w], axis=0
        )

        return poses
