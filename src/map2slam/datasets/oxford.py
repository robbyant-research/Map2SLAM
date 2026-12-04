"""Oxford Spires prepared cam0 inputs and evaluation-only reference poses.

Each short sequence directory contains images/000000.png onwards,
timestamps.txt and an optional reference.csv
(frame_id, timestamp, twelve row-major C2W values). Missing references retain
all twelve NaNs without removing the corresponding input frame.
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
    preprocess_pil_to_tensor,
    validate_preprocessed_shape,
)


class OxfordSequence:
    """All physical prepared inputs, with their real acquisition timestamps."""

    supports_parallel_read = True

    def __init__(
        self,
        *,
        sequence_id: str,
        image_paths: list[Path],
        timestamps: np.ndarray,
        image_hw_native: tuple[int, int],
        source_hw: tuple[int, int],
        image_size: int,
        patch_size: int,
    ) -> None:
        self.sequence_id = sequence_id
        self.n_frames = len(image_paths)
        self.image_hw_native = image_hw_native

        self._image_paths = image_paths
        self._timestamps = timestamps

        self.image_size = image_size
        self.patch_size = patch_size
        self._source_hw = source_hw

    def __len__(self) -> int:
        return self.n_frames

    def __iter__(self) -> Iterator[tuple[int, float, torch.Tensor]]:
        for index in range(self.n_frames):
            yield self[index]

    def __getitem__(self, index: int) -> tuple[int, float, torch.Tensor]:
        if not 0 <= index < self.n_frames:
            raise IndexError(f"frame index {index} out of range [0, {self.n_frames})")

        path = self._image_paths[index]
        with Image.open(path) as image:
            if (image.height, image.width) != self._source_hw:
                raise ValueError(f"Image differs from first image size: {path}")

            tensor = preprocess_pil_to_tensor(
                image,
                self.image_size,
                self.patch_size,
                source=path,
            )

        validate_preprocessed_shape(tensor, self.preprocessed_hw, path)

        return index, float(self._timestamps[index]), tensor

    @property
    def preprocessed_hw(self) -> tuple[int, int]:
        return derive_preprocessed_hw(
            self.image_hw_native, self.image_size, self.patch_size,
        )


class OxfordLoader:
    """Load inputs independently of the post-inference reference."""

    def load_inputs(
        self,
        cfg,
        image_size: int = 518,
        patch_size: int = 14,
    ) -> OxfordSequence:
        if cfg.root is None or cfg.sequence is None:
            raise ValueError("OxfordLoader requires cfg.root and cfg.sequence")

        sequence_dir = Path(cfg.root) / cfg.sequence
        image_dir = sequence_dir / "images"

        image_paths = sorted(image_dir.glob("*.png"))

        if not image_paths:
            raise FileNotFoundError(f"No prepared Oxford images: {image_dir}")

        expected_names = [f"{index:06d}.png" for index in range(len(image_paths))]
        if [path.name for path in image_paths] != expected_names:
            raise ValueError(f"Oxford images must have continuous frame ids: {image_dir}")

        timestamps_path = sequence_dir / "timestamps.txt"
        timestamps = np.loadtxt(timestamps_path, dtype=np.float64, ndmin=1)

        if (
            timestamps.shape != (len(image_paths),)
            or not np.isfinite(timestamps).all()
            or np.any(np.diff(timestamps) <= 0)
        ):
            raise ValueError(
                "Oxford timestamps must match inputs and strictly increase"
            )

        with Image.open(image_paths[0]) as source:
            source_hw = (source.height, source.width)
            image = prepare_rgb_image(source)
            image_hw_native = (image.height, image.width)

        return OxfordSequence(
            sequence_id=f"oxford/{cfg.sequence}",
            image_paths=image_paths,
            timestamps=timestamps,
            image_hw_native=image_hw_native,
            image_size=image_size,
            patch_size=patch_size,
            source_hw=source_hw,
        )

    def load_reference(self, cfg, *, captured: OxfordSequence) -> np.ndarray | None:
        """Return float64 [N, 4, 4] W2C references, retaining missing NaN rows.

        Reads reference.csv after capture without opening any input image.
        Returns None when the reference file is absent.
        """
        if captured.sequence_id != f"oxford/{cfg.sequence}":
            raise ValueError("Captured Oxford sequence identity changed")

        path = Path(cfg.root) / cfg.sequence / "reference.csv"
        if not path.exists():
            return None

        raw = np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2)

        if raw.shape != (captured.n_frames, 14):
            raise ValueError(
                "Oxford reference.csv must contain one 14-column row per input"
            )

        if not np.array_equal(raw[:, 0], np.arange(captured.n_frames)):
            raise ValueError(
                "Oxford reference frame ids must be continuous and match inputs"
            )

        if not np.array_equal(raw[:, 1], captured._timestamps):
            raise ValueError("Oxford reference timestamps differ from captured inputs")

        blocks = raw[:, 2:].reshape(-1, 3, 4)
        valid = np.isfinite(blocks).all(axis=(1, 2))
        missing = np.isnan(blocks).all(axis=(1, 2))

        if not (valid | missing).all():
            raise ValueError(
                "Oxford reference poses must be entirely finite or entirely NaN"
            )

        poses_w2c = np.full((captured.n_frames, 4, 4), np.nan, dtype=np.float64)
        poses_c2w = np.broadcast_to(np.eye(4), (int(valid.sum()), 4, 4)).copy()
        poses_c2w[:, :3, :] = blocks[valid]
        poses_w2c[valid] = np.linalg.inv(poses_c2w)

        return poses_w2c
