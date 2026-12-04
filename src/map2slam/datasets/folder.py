"""Image-folder dataset loader.

Reads a directory of still images (`.png`, `.jpg`, `.jpeg`, `.bmp`,
`.webp`, `.tif`, `.tiff`) in filename-sorted order and emits the same
`(frame_idx, timestamp_sec, image_preprocessed_fp32_CHW)` tuples as
:class:`~map2slam.datasets.kitti.KittiSequence`. For generic inputs, run
``map2slam run --config configs/generic.yaml --input <dir> --output <output>``.

Contract-level differences vs KITTI:

    * No calibration file. The online model estimates the camera intrinsics.
    * No reference poses. Evaluation requires
      an external canonical reference trajectory.
    * Timestamps are nominal 10 Hz (``arange(n) * 0.1``); they express
      image order rather than measured acquisition times.

The loader probes the first image for its dimensions, then reads images during
iteration or random access. Online consumers reuse emitted preprocessed tensors
for tracking, loop closure, dense refinement and event recording.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from PIL import Image

from map2slam.datasets.images import (
    VALID_IMAGE_SUFFIXES,
    derive_preprocessed_hw,
    prepare_rgb_image,
    preprocess_image_file,
)
from map2slam import get_logger

logger = get_logger("datasets.folder")


class FolderSequence:
    """One image-folder sequence — iterable of preprocessed color frames."""

    supports_parallel_read = True

    def __init__(
        self,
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
        return derive_preprocessed_hw(
            self.image_hw_native, self.image_size, self.patch_size,
        )


class FolderLoader:
    """Discover images in ``cfg.input_path`` and build a :class:`FolderSequence`."""

    def load_inputs(
        self, cfg, image_size: int = 518, patch_size: int = 14,
    ) -> FolderSequence:
        if cfg.input_path is None:
            raise ValueError("FolderLoader requires cfg.input_path")

        root = Path(cfg.input_path)

        if not root.is_dir():
            raise FileNotFoundError(
                f"folder input path is not a directory: {root}"
            )

        # Suffix whitelist first, then optional extra glob overlay.
        image_paths = sorted(
            p for p in root.iterdir()
            if p.is_file() and p.suffix.lower() in VALID_IMAGE_SUFFIXES
        )

        if cfg.image_glob and cfg.image_glob != "*":
            allowed = {p.resolve() for p in root.glob(cfg.image_glob)}
            image_paths = [p for p in image_paths if p.resolve() in allowed]

        if not image_paths:
            raise FileNotFoundError(
                f"no images (suffixes {sorted(VALID_IMAGE_SUFFIXES)}) found in {root}"
                + (f" matching glob {cfg.image_glob!r}" if cfg.image_glob != "*" else "")
            )

        n_frames = len(image_paths)

        with Image.open(image_paths[0]) as source:
            image = prepare_rgb_image(source)
            W, H = image.size

        image_hw_native = (H, W)

        # 10 Hz nominal timestamps for image folders without source timing.
        timestamps = np.arange(n_frames, dtype=np.float64) * 0.1

        logger.info(
            "folder loader: %d images in %s, native %dx%d (H×W), 10Hz nominal timestamps",
            n_frames, root, H, W,
        )

        return FolderSequence(
            sequence_id=f"folder/{root.name}",
            image_hw_native=image_hw_native,
            image_paths=image_paths,
            timestamps=timestamps,
            image_size=image_size,
            patch_size=patch_size,
        )
