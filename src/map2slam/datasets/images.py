"""Shared image orientation, RGB conversion and aspect-preserving preprocessing.

Still images automatically apply their EXIF orientation. Video loaders pass
decoded pixels and display rotation metadata to the same preprocessing helpers.
Every loader resizes the long edge, without cropping or padding, and validates
that each emitted tensor has the sequence's declared spatial shape.
"""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import transforms as TF


_TO_TENSOR = TF.ToTensor()

VALID_IMAGE_SUFFIXES: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".webp",
        ".tif",
        ".tiff",
    }
)


def prepare_rgb_image(
    image: Image.Image,
    *,
    display_rotation_degrees: int = 0,
) -> Image.Image:
    """Apply display/EXIF orientation, composite transparency and return RGB.

    Video loaders supply validated CCW display rotation from metadata. Decoded
    video images have no EXIF; still images leave display rotation at zero.
    """
    if display_rotation_degrees:
        transpose = {
            90: Image.Transpose.ROTATE_90,
            180: Image.Transpose.ROTATE_180,
            270: Image.Transpose.ROTATE_270,
        }
        image = image.transpose(transpose[display_rotation_degrees])

    image = ImageOps.exif_transpose(image)

    if "A" in image.getbands() or "transparency" in image.info:
        image = image.convert("RGBA")
        background = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, image)

    return image.convert("RGB")


def derive_preprocessed_hw(
    native_hw: tuple[int, int],
    image_size: int = 518,
    patch_size: int = 14,
) -> tuple[int, int]:
    """Return patch-aligned (H, W) for already-oriented native dimensions."""
    height, width = native_hw

    if height <= 0 or width <= 0:
        raise ValueError(f"native image dimensions must be positive: {native_hw}")

    if patch_size <= 0 or image_size < patch_size or image_size % patch_size:
        raise ValueError("image_size must be a positive patch_size multiple")

    short_edge = min(height, width)
    long_edge = max(height, width)
    aligned_short = max(
        patch_size,
        round(short_edge * image_size / long_edge / patch_size) * patch_size,
    )

    if height > width:
        return image_size, aligned_short

    return aligned_short, image_size


def validate_preprocessed_shape(
    tensor: torch.Tensor,
    expected_hw: tuple[int, int],
    source: object,
) -> None:
    """Reject a frame whose processed shape differs from the sequence contract."""
    actual_hw = tuple(tensor.shape[-2:])

    if actual_hw != expected_hw:
        raise ValueError(
            f"preprocessed shape mismatch for {source}: "
            f"expected {expected_hw}, got {actual_hw}"
        )


def preprocess_pil_to_tensor(
    img: Image.Image,
    image_size: int = 518,
    patch_size: int = 14,
    *,
    display_rotation_degrees: int = 0,
    expected_hw: tuple[int, int] | None = None,
    source: object = "image",
) -> torch.Tensor:
    """Orient, resize the long edge with PIL BICUBIC, and emit fp32 RGB CHW.

    The short edge rounds to the nearest patch multiple. No crop or pad is
    applied, so portrait images preserve both ends of their long axis.
    """
    img = prepare_rgb_image(img, display_rotation_degrees=display_rotation_degrees)

    new_height, new_width = derive_preprocessed_hw(
        (img.height, img.width), image_size, patch_size,
    )

    img = img.resize((new_width, new_height), Image.Resampling.BICUBIC)

    tensor = _TO_TENSOR(img)

    if expected_hw is not None:
        validate_preprocessed_shape(tensor, expected_hw, source)

    return tensor


def preprocess_image_file(
    path: Path,
    image_size: int = 518,
    patch_size: int = 14,
    *,
    expected_hw: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Open a still image and apply the shared preprocessing and shape check."""
    with Image.open(path) as image:
        return preprocess_pil_to_tensor(
            image,
            image_size,
            patch_size,
            expected_hw=expected_hw,
            source=path,
        )
