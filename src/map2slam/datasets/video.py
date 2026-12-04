"""Video-file dataset loader (PyAV backend).

Reads one video file (`.mp4`, `.mov`, `.m4v`, `.avi`, `.mkv`, `.webm`)
and emits the same tuple contract as
:class:`~map2slam.datasets.kitti.KittiSequence`:
``(frame_idx, timestamp_sec, image_preprocessed_fp32_CHW)``.

PyAV is a base dependency declared in ``pyproject.toml``. It supplies display
rotation metadata, presentation timestamps and streaming decode.

Two loader-specific behaviours worth knowing:

* **Display-matrix rotation.** Phone-captured portrait videos store
  pixels in landscape and encode the "rotate for display" hint as a
  container Display Matrix side data entry. Naively decoding gives a
  sideways picture. We read ``frame.rotation`` from the first decoded
  frame (av 18+ surfaces the parsed matrix here) and pass its counterclockwise
  rotation to shared image preprocessing. Only 0/90/180/270 are supported;
  anything else raises.

* **``target_fps`` subsampling.** Iteration selects frames by presentation
  timestamp at ``target_fps`` (default 10 Hz), anchored to the first valid PTS.
  A source below the target rate
  is not upsampled. The declared frame count is an estimate from duration and
  target rate; actual iteration ends at decoder EOF.

PyAV's ``stream.thread_type`` is left at its default. Loading decodes the first
frame to inspect orientation and size; iteration opens a new container.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import torch
from PIL import Image

try:
    import av
except ImportError as _e:  # pragma: no cover - trivial guard
    av = None
    _AV_IMPORT_ERROR = _e
else:
    _AV_IMPORT_ERROR = None

from map2slam.datasets.images import (
    derive_preprocessed_hw,
    prepare_rgb_image,
    preprocess_pil_to_tensor,
)
from map2slam import get_logger

logger = get_logger("datasets.video")

VALID_VIDEO_SUFFIXES: frozenset[str] = frozenset(
    {
        ".mp4",
        ".mov",
        ".m4v",
        ".avi",
        ".mkv",
        ".webm",
    }
)

_DEFAULT_TARGET_FPS = 10.0


def _require_av():
    if av is None:
        raise ImportError(
            "VideoLoader requires PyAV, which is included in Map2SLAM's "
            "base dependencies. Install Map2SLAM with its dependencies."
        ) from _AV_IMPORT_ERROR
    return av


def _display_rotation_degrees(frame, stream, path: Path) -> int:
    """Read display rotation as CCW degrees (PyAV DISPLAYMATRIX convention).

    Legacy FFmpeg stream/container ``rotate`` metadata follows the same
    CCW convention and is used when frame display-matrix data is absent.
    """
    display_rotation = getattr(frame, "rotation", None)
    has_display_matrix = any(
        item.type.name == "DISPLAYMATRIX" for item in frame.side_data
    )

    if display_rotation is None or not has_display_matrix:
        metadata = stream.metadata
        if "rotate" not in metadata:
            metadata = stream.container.metadata

        display_rotation = float(metadata.get("rotate", 0))

    angle = float(display_rotation)

    if not np.isfinite(angle) or angle % 90:
        raise ValueError(f"unsupported display rotation {angle} degrees for {path}")

    return int(angle) % 360


class VideoSequence:
    """One video-file sequence — iterable of preprocessed color frames.

    Iteration opens a fresh PyAV container each time (streaming decode),
    so callers may call ``iter(seq)`` multiple times safely.
    ``__getitem__`` uses a per-call seek + decode-forward and is intended
    for occasional random access (debug tooling); it is not efficient
    inside tight loops.
    """

    frame_count_is_estimate = True

    def __init__(
        self,
        sequence_id: str,
        image_hw_native: tuple[int, int],
        video_path: Path,
        n_frames_estimated: int,
        target_fps: float,
        display_rotation_degrees: int,
        image_size: int = 518,
        patch_size: int = 14,
    ) -> None:
        self.sequence_id = sequence_id
        self.n_frames = n_frames_estimated
        self.image_hw_native = image_hw_native

        self._video_path = video_path
        self._target_fps = float(target_fps)
        self._display_rotation_degrees = int(display_rotation_degrees)
        if display_rotation_degrees not in (0, 90, 180, 270):
            raise ValueError(
                f"unsupported display rotation {display_rotation_degrees}: "
                f"{video_path}"
            )

        self.image_size = int(image_size)
        self.patch_size = int(patch_size)

    def __len__(self) -> int:
        return self.n_frames

    def _tensor_from_frame(self, frame: "av.VideoFrame") -> torch.Tensor:
        image = Image.fromarray(frame.to_ndarray(format="rgb24"))
        source = f"{self._video_path} (pts={frame.pts})"

        return preprocess_pil_to_tensor(
            image,
            self.image_size,
            self.patch_size,
            display_rotation_degrees=self._display_rotation_degrees,
            expected_hw=self.preprocessed_hw,
            source=source,
        )

    def __iter__(self) -> Iterator[tuple[int, float, torch.Tensor]]:
        step = 1.0 / self._target_fps
        emit_idx = 0
        origin = None

        with av.open(str(self._video_path)) as container:
            stream = container.streams.video[0]
            for frame in container.decode(video=0):
                elapsed = emit_idx * step
                if frame.pts is None:
                    t_sec = (origin or 0.0) + elapsed
                else:
                    t_sec = float(frame.pts * stream.time_base)
                    if origin is None:
                        origin = t_sec - elapsed

                next_t = (origin or 0.0) + elapsed
                if t_sec + 1e-6 < next_t:
                    continue

                tensor = self._tensor_from_frame(frame)
                yield emit_idx, t_sec, tensor

                emit_idx += 1

    def __getitem__(self, idx: int) -> tuple[int, float, torch.Tensor]:
        if not 0 <= idx < self.n_frames:
            raise IndexError(
                f"frame index {idx} out of range [0, {self.n_frames})"
            )

        with av.open(str(self._video_path)) as container:
            stream = container.streams.video[0]
            for offset, frame in enumerate(container.decode(video=0)):
                if frame.pts is not None:
                    first_t = float(frame.pts * stream.time_base)
                    target_t = first_t + (idx - offset) / self._target_fps
                    break
                if offset == idx:
                    return idx, idx / self._target_fps, self._tensor_from_frame(frame)
            else:
                raise IndexError(f"could not decode frame {idx}")

            target_ts = int(target_t / float(stream.time_base))
            container.seek(
                target_ts,
                stream=stream,
                any_frame=False,
                backward=True,
            )

            for frame in container.decode(video=0):
                if frame.pts is None:
                    continue

                t_sec = float(frame.pts * stream.time_base)

                if t_sec + 1e-6 >= target_t:
                    return idx, t_sec, self._tensor_from_frame(frame)

        raise IndexError(f"could not decode a frame at t={target_t:.3f}s (idx={idx})")

    @property
    def preprocessed_hw(self) -> tuple[int, int]:
        return derive_preprocessed_hw(
            self.image_hw_native, self.image_size, self.patch_size,
        )


class VideoLoader:
    """Open a video file with PyAV and build a :class:`VideoSequence`."""

    def load_inputs(
        self, cfg, image_size: int = 518, patch_size: int = 14,
    ) -> VideoSequence:
        if cfg.input_path is None:
            raise ValueError("VideoLoader requires cfg.input_path")

        path = Path(cfg.input_path)

        if not path.is_file():
            raise FileNotFoundError(f"video file not found: {path}")

        if path.suffix.lower() not in VALID_VIDEO_SUFFIXES:
            raise ValueError(
                f"unsupported video suffix {path.suffix!r}; "
                f"allowed: {sorted(VALID_VIDEO_SUFFIXES)}"
            )

        target_fps = (
            float(cfg.target_fps)
            if cfg.target_fps is not None
            else _DEFAULT_TARGET_FPS
        )
        if target_fps <= 0:
            raise ValueError(f"target_fps must be positive, got {target_fps}")

        with _require_av().open(str(path)) as container:
            if not container.streams.video:
                raise ValueError(f"no video stream in {path}")

            stream = container.streams.video[0]

            native_fps_frac = stream.average_rate or stream.base_rate
            if native_fps_frac is None:
                raise ValueError(f"cannot determine frame rate for {path}")

            native_fps = float(native_fps_frac)

            duration_sec: Optional[float] = None
            if container.duration is not None:
                duration_sec = container.duration / av.time_base
            elif stream.frames and stream.frames > 0:
                duration_sec = stream.frames / native_fps

            if duration_sec is None or duration_sec <= 0:
                raise ValueError(
                    f"cannot estimate duration for {path} (container.duration=None, "
                    f"stream.frames={stream.frames})"
                )

            # Decode the first frame to inspect display rotation and native size.
            first_frame = None
            for frame in container.decode(video=0):
                first_frame = frame
                break

            if first_frame is None:
                raise ValueError(f"video {path} decoded zero frames")

            display_rotation_degrees = _display_rotation_degrees(
                first_frame,
                stream,
                path,
            )
            image = Image.fromarray(first_frame.to_ndarray(format="rgb24"))
            image = prepare_rgb_image(
                image, display_rotation_degrees=display_rotation_degrees,
            )
            native_hw = (image.height, image.width)

        if native_fps <= target_fps + 1e-3:
            logger.warning(
                "video %s native_fps=%.2f <= target_fps=%.2f — decoding every frame "
                "(subsampling is a no-op).",
                path.name, native_fps, target_fps,
            )

        n_frames_estimated = max(1, int(round(duration_sec * target_fps)))

        logger.info(
            "video loader: %s | native %dx%d (H×W) | "
            "display_ccw=%d° | "
            "%.2f fps -> %.2f fps target | duration %.2fs -> ~%d emitted frames",
            path.name,
            native_hw[0],
            native_hw[1],
            display_rotation_degrees,
            native_fps,
            target_fps,
            duration_sec,
            n_frames_estimated,
        )

        return VideoSequence(
            sequence_id=f"video/{path.stem}",
            image_hw_native=native_hw,
            video_path=path,
            n_frames_estimated=n_frames_estimated,
            target_fps=target_fps,
            display_rotation_degrees=display_rotation_degrees,
            image_size=image_size,
            patch_size=patch_size,
        )
