"""Input contracts, loader selection and evaluation-independent inputs."""

from __future__ import annotations

from importlib import import_module

import torch
from typing import (
    Iterator,
    Protocol,
    runtime_checkable,
)


@runtime_checkable
class DatasetSequence(Protocol):
    """One sequence yielded by a :class:`DatasetLoader`.

    Loaders return **aspect-preserving preprocessed images** at the
    pipeline-wide long-edge ``image_size`` resolution, with both axes
    patch-aligned (default 518 → (154, 518) for KITTI-aspect). fp32 CHW
    in [0, 1]. This is the ONLY place in the
    online SLAM pipeline that touches disk for image content; downstream
    consumers reuse these preprocessed images for tracking, loop closure,
    dense refinement and event recording.

    Attributes:
        sequence_id: Namespaced id, e.g. ``"kitti/00"`` or
            ``"vbr/campus"``. Used for logs and dataset identity checks.
        n_frames: Frame count, estimated from duration and target rate for video.
        frame_count_is_estimate: Optional capability, default False. When True,
            iteration ends at EOF or the user's frame limit, not at ``n_frames``.
        supports_parallel_read: Optional capability, default False. When True,
            independent ``__getitem__`` calls may run concurrently. Otherwise
            the runtime consumes one sequential iterator, including in prefetch.
        image_hw_native: (H, W) at oriented native resolution — kept for
            deriving model-input dimensions and diagnostic logs; emitted tensors
            are at preprocessed resolution.
    """

    sequence_id: str
    n_frames: int
    image_hw_native: tuple[int, int]

    def __iter__(self) -> Iterator[tuple[int, float, torch.Tensor]]:
        """Yield ``(frame_idx, timestamp_sec, image_preprocessed_fp32_CHW)``
        for every raw frame, with long edge ``image_size`` and patch-aligned axes."""
        ...

    def __getitem__(self, idx: int) -> tuple[int, float, torch.Tensor]:
        """Random access in the same tuple format; video seeks by target time."""
        ...

    def __len__(self) -> int:
        ...


class DatasetLoader(Protocol):
    """Loader for a dataset family. Constructs a :class:`DatasetSequence` from a config."""

    def load_inputs(
        self, cfg, image_size: int = 518, patch_size: int = 14,
    ) -> DatasetSequence:
        """Load images and timestamps without reading evaluation references."""
        ...


_LOADERS = {
    "kitti": "KittiLoader",
    "folder": "FolderLoader",
    "vbr": "VbrLoader",
    "oxford": "OxfordLoader",
    "video": "VideoLoader",
}


def get_loader(kind: str) -> DatasetLoader:
    """Construct the selected input loader after shared contracts are defined."""
    try:
        class_name = _LOADERS[kind]
    except KeyError:
        raise ValueError(
            f"unknown dataset kind {kind!r}; known: {sorted(_LOADERS)}"
        )

    module = import_module(f"map2slam.datasets.{kind}")

    return getattr(module, class_name)()


def load_inputs(
    kind: str,
    cfg,
    *,
    image_size: int = 518,
    patch_size: int = 14,
) -> DatasetSequence:
    """Construct inference inputs through the selected dataset loader."""
    loader = get_loader(kind)
    return loader.load_inputs(cfg, image_size=image_size, patch_size=patch_size)
