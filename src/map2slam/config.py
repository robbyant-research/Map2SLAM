"""Typed public configuration and YAML loading; retired keys are rejected."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from map2slam.inference.checkpoint import is_hf_checkpoint_spec


def _detect_input_kind(path: Path) -> Literal["folder", "video"]:
    """Choose a generic loader from an existing directory or video file."""
    if path.is_dir():
        return "folder"

    if path.is_file():
        from map2slam.datasets.images import VALID_IMAGE_SUFFIXES
        from map2slam.datasets.video import VALID_VIDEO_SUFFIXES

        suffix = path.suffix.lower()
        if suffix in VALID_VIDEO_SUFFIXES:
            return "video"

        if suffix in VALID_IMAGE_SUFFIXES:
            raise ValueError(
                f"dataset.input_path {path} is a single image; select its containing directory"
            )

        raise ValueError(
            f"dataset.input_path {path} has unsupported suffix {suffix!r}; "
            f"supported videos: {sorted(VALID_VIDEO_SUFFIXES)}"
        )

    raise ValueError(f"dataset.input_path does not exist: {path}")


class _Base(BaseModel):
    """Reject unknown and retired public keys."""

    model_config = ConfigDict(extra="forbid", frozen=False)


class DatasetConfig(_Base):
    """Dataset selection. ``kind`` dispatches to a DatasetLoader in the registry.

    There is no ``stride`` field: image sequences retain physical frame order.
    Video ``target_fps`` controls PTS-based source-rate normalization.

    ``kind="kitti"``, ``kind="vbr"`` and ``kind="oxford"`` require
    ``root`` + ``sequence``.
    ``kind="auto"`` resolves to ``folder`` or ``video`` from ``input_path``.
    ``kind="auto"``, ``kind="video"`` and ``kind="folder"`` require ``input_path`` and ignore
    ``sequence`` / ``root``. The cross-field constraint is enforced by
    ``_check_kind_dependent_fields``.
    """

    kind: Literal["kitti", "vbr", "oxford", "folder", "video", "auto"] = "kitti"
    root: Optional[Path] = Field(
        default=None,
        description=(
            "Dataset root for KITTI, VBR and Oxford. The loader joins "
            "a dataset-specific sequence path under root. "
            "Ignored for kind ∈ {video, folder}."
        ),
    )
    sequence: Optional[str] = Field(
        default=None,
        description=(
            "Sequence id. Required for kind='kitti' (e.g. '00') and "
            "kind='vbr' (e.g. 'campus_train0') or kind='oxford' "
            "(e.g. 'keble-college-02')."
        ),
    )
    input_path: Optional[Path] = Field(
        default=None,
        description=(
            "Filesystem path for kind='video' (video file) or kind='folder' "
            "(image directory). With kind='auto', select the loader from this path."
        ),
    )
    target_fps: Optional[float] = Field(
        default=None,
        gt=0,
        allow_inf_nan=False,
        description=(
            "Video loader only: PTS-based subsampling target rate in Hz. "
            "None uses the VideoLoader default (10 Hz). "
            "Ignored for kind ∈ {kitti, vbr, oxford, folder}."
        ),
    )
    image_glob: str = Field(
        default="*",
        description=(
            "Folder loader only: extra glob applied on top of the "
            "image-suffix whitelist. '*' means no extra filter. Ignored "
            "for kind ∈ {kitti, vbr, oxford, video}."
        ),
    )

    @field_validator("sequence", mode="before")
    @classmethod
    def _coerce_sequence_to_str(cls, v):
        """Accept ``--set dataset.sequence=00`` (yaml → int 0) and coerce to '00'.

        KITTI odometry sequences are always 2-digit zero-padded (00..21). The
        --set path routes through yaml.safe_load, which turns "00" into int 0
        — we coerce here so users don't have to write ``--set dataset.sequence='"00"'``.
        VBR sequence ids are strings and pass through untouched.
        """
        if isinstance(v, int) and not isinstance(v, bool):
            return f"{v:02d}"
        return v

    @model_validator(mode="after")
    def _check_kind_dependent_fields(self):
        """Enforce ``kind``-specific required fields.

        Runs after per-field validation, so ``self.kind`` is already the
        validated Literal. YAML inheritance and user overrides are resolved;
        auto selection uses the final input path and stores the concrete kind.
        """
        if self.kind in ("auto", "video", "folder"):
            if self.input_path is None:
                raise ValueError(
                    f"dataset.kind={self.kind!r} requires dataset.input_path "
                    "(usually set via --input <path> on the CLI)."
                )
            if self.kind == "auto":
                self.kind = _detect_input_kind(self.input_path)
        elif self.kind in ("kitti", "vbr", "oxford"):
            missing = [
                name
                for name, val in (
                    ("root", self.root),
                    ("sequence", self.sequence),
                )
                if val is None
            ]
            if missing:
                raise ValueError(
                    f"dataset.kind={self.kind!r} requires "
                    f"dataset.{' and dataset.'.join(missing)} "
                    "(usually via configs/<dataset>.yaml + --set dataset.sequence=...)."
                )

        return self


class ModelConfig(_Base):
    """Foundation model checkpoint and aspect-ratio-preserving inference."""

    checkpoint_path: str = Field(min_length=1)
    image_size: int = Field(default=518, ge=14)
    camera_iterations: int = Field(default=2, ge=1)

    @field_validator("checkpoint_path", mode="before")
    @classmethod
    def _validate_checkpoint_path(cls, value):
        if isinstance(value, Path):
            value = str(value)
        if isinstance(value, str) and not value.strip():
            raise ValueError("model.checkpoint_path must not be empty")
        return value

    @field_validator("image_size")
    @classmethod
    def _check_patch_alignment(cls, value):
        if value % 14:
            raise ValueError("model.image_size must be a multiple of the 14-pixel patch size")
        return value


class TrackingAccelerationConfig(_Base):
    """Execution, attention and cache-update optimizations for causal tracking."""

    cuda_graph: bool = Field(
        default=True,
        description="Replay captured single-frame DINO and tracking computations.",
    )
    compile_frame_blocks: bool = Field(
        default=False,
        description="Opt-in frame-block compilation; validate trajectory accuracy before enabling.",
    )
    compile_global_blocks: bool = Field(
        default=False,
        description="Opt-in global-attention input/output compilation; keep KV state eager and validate accuracy.",
    )
    sage_attention: bool = Field(
        default=True,
        description="Use quantized SageAttention for streamed patch attention after warm-up.",
    )
    fused_attention_merge: bool = Field(
        default=True,
        description="Fuse streamed patch/special attention normalization and output merging.",
    )
    fused_qkv_cache_update: bool = Field(
        default=True,
        description="Fuse streamed Q/K normalization, rotary encoding and KV-cache updates.",
    )

    kv_spatial_stride: Literal["auto"] | tuple[int, int] = Field(
        default=(1, 1),
        description=(
            "Directly sample ordinary tracking K/V patches at this H/W stride. "
            "Auto uses [1, 1] for at most 512 patches, otherwise [2, 2], fixed "
            "at cache creation. Queries, initialization and bidirectional views stay full."
        ),
    )

    @field_validator("kv_spatial_stride")
    @classmethod
    def _check_spatial_stride(cls, value):
        if value not in ("auto", (1, 1), (2, 2)):
            raise ValueError(
                "kv_spatial_stride must be auto, [2, 2] or [1, 1] to disable sampling"
            )
        return value

    @model_validator(mode="after")
    def _check_dependencies(self):
        if self.sage_attention and not self.fused_qkv_cache_update:
            raise ValueError(
                "tracking.acceleration.sage_attention requires "
                "tracking.acceleration.fused_qkv_cache_update=true; disable "
                "SageAttention as well when disabling fused cache updates"
            )
        return self


class TrackingConfig(_Base):
    """Causal tracking and keyframe selection from projective motion."""

    motion_threshold: float = Field(
        default=0.075,
        gt=0,
        allow_inf_nan=False,
        description="Mean Map reprojection magnitude in per-axis image fractions (du/W, dv/H).",
    )
    motion_sample_stride_px: int = Field(default=8, ge=1)
    attention_window_keyframes: int = Field(default=64, ge=1, le=127)
    acceleration: TrackingAccelerationConfig = Field(default_factory=TrackingAccelerationConfig)

class RetrievalConfig(_Base):
    """Candidate retrieval using frozen L17 model tokens and the SALAD head."""

    checkpoint_path: Path
    top_k: int = Field(default=5, ge=1)
    min_keyframe_gap: int = Field(default=64, ge=1)
    query_interval_keyframes: int = Field(default=5, ge=1)
    similarity_threshold: float = Field(default=0.4, ge=-1, le=1, allow_inf_nan=False)
    suppression_radius_keyframes: int = Field(default=5, ge=0)


class PairwiseGeometryConfig(_Base):
    """Depth consistency used to verify retrieved keyframe pairs."""

    enabled: bool = True
    relative_depth_error_threshold: float = Field(default=0.1, gt=0, allow_inf_nan=False)
    min_consistency_ratio: float = Field(default=0.4, ge=0, le=1, allow_inf_nan=False)


class IPGOConfig(_Base):
    """Incremental Sim3 correction; TLS uses the raw residual norm."""

    gnc_tls: bool = True
    factor_sigma: float = Field(default=0.001, gt=0, allow_inf_nan=False)
    tls_residual_norm_threshold: float = Field(default=0.1, gt=0, allow_inf_nan=False)
    huber_delta: float = Field(default=1.5, gt=0, allow_inf_nan=False)


class OnlineCorrectionConfig(_Base):
    """Retrieval, pair verification, and incremental pose graph correction."""

    enabled: bool = True
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    pairwise_geometry: PairwiseGeometryConfig = Field(default_factory=PairwiseGeometryConfig)
    ipgo: IPGOConfig = Field(default_factory=IPGOConfig)


class RuntimeConfig(_Base):
    """Device placement and input execution."""

    tracking_device: str = Field(default="cuda:0", min_length=1)
    backend_device: str = Field(default="auto", min_length=1)
    cuda_allocator_limit_gib: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False)
    input_prefetch_frames: int = Field(default=1, ge=0)
    input_workers: int = Field(default=4, ge=1)
    storage_mode: Literal["memory", "file"] = "memory"
    cache_dir: Optional[str] = Field(default=None, min_length=1)
    max_frames: Optional[int] = Field(default=None, ge=8)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class VisualizationConfig(_Base):
    """Optional event recording for deterministic post-run visualization."""

    preview_max_side: int = Field(default=640, ge=64, le=4096)
    raw_conf_threshold: float = Field(default=2.0, ge=1.0, allow_inf_nan=False)
    points_per_anchor: int = Field(default=12_000, ge=1)


class SegmentsConfig(_Base):
    """Overlapping dense segments; loop halves follow the same geometry."""

    alignment: Literal["fixed", "free"] = "fixed"
    length_keyframes: int = Field(default=24, ge=8)
    overlap_keyframes: int = Field(default=6, ge=1)

    @model_validator(mode="after")
    def _check_segment_geometry(self):
        if self.length_keyframes % 2:
            raise ValueError("dense segment length must be even for loop halves")

        if self.overlap_keyframes >= self.length_keyframes:
            raise ValueError("dense segment overlap must be smaller than segment length")
        return self

    @property
    def stride_keyframes(self) -> int:
        """Advance by the non-overlapping part of each segment."""
        return self.length_keyframes - self.overlap_keyframes

    @property
    def loop_half_length_keyframes(self) -> int:
        return self.length_keyframes // 2


class DenseOptimizationConfig(_Base):
    """Dense range objective and bounded Levenberg-Marquardt updates."""

    relative_range_sigma: float = Field(default=0.1, gt=0, allow_inf_nan=False)
    huber_delta: float = Field(default=1.5, gt=0, allow_inf_nan=False)
    min_confidence: float = Field(default=1.0, ge=1, allow_inf_nan=False)
    lm_max_attempts: int = Field(default=20, ge=1)
    max_log_depth_step: float = Field(default=2.0, gt=0, allow_inf_nan=False)
    anchor_batch_size: int = Field(default=4, ge=1)


class DenseRefinementConfig(_Base):
    """Public dense-refinement controls."""

    enabled: bool = True
    segments: SegmentsConfig = Field(default_factory=SegmentsConfig)
    optimization: DenseOptimizationConfig = Field(default_factory=DenseOptimizationConfig)


class RunConfig(_Base):
    """Top-level pipeline configuration. Constructed by ``load_config``."""

    dataset: DatasetConfig
    model: ModelConfig = Field(default_factory=ModelConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    online_correction: OnlineCorrectionConfig = Field(default_factory=OnlineCorrectionConfig)
    dense_refinement: DenseRefinementConfig = Field(default_factory=DenseRefinementConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    visualization: VisualizationConfig = Field(default_factory=VisualizationConfig)


# --------------------------------------------------------------------------- #
# YAML loader with _base inheritance + --set overrides
# --------------------------------------------------------------------------- #


def load_config(
    config_path: Path,
    overrides: Optional[list[str]] = None,
) -> RunConfig:
    """Load a YAML config, resolving ``_base:`` inheritance and applying overrides.

    Args:
        config_path: Path to the leaf YAML (e.g. ``configs/kitti.yaml``).
        overrides: List of ``key.subkey=val`` strings; scalars are parsed as
            YAML (so ``runtime.max_frames=200`` becomes int, ``a.b=[1, 2]`` a
            list, ``x.y=true`` a bool).

    Returns:
        Validated ``RunConfig`` instance.

    Raises:
        pydantic.ValidationError: on unknown fields or type mismatches.
    """
    data = _load_with_base(Path(config_path))

    for kv in overrides or []:
        _apply_override(data, kv)

    return RunConfig(**data)


def _load_with_base(path: Path, parents: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Recursively resolve ``_base: <relative-path>`` and deep-merge."""
    path = path.resolve()
    if path in parents:
        chain = " -> ".join(str(item) for item in (*parents, path))
        raise ValueError(f"circular _base reference: {chain}")

    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")

    try:
        with open(path) as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in config {path}: {exc}") from exc

    if data is None:
        data = {}

    if not isinstance(data, dict):
        raise ValueError(f"config root must be a mapping: {path}")

    if any(not isinstance(key, str) for key in data):
        raise ValueError(f"config root keys must be strings: {path}")

    base = data.pop("_base", None)
    if base is None:
        return data

    if not isinstance(base, str):
        raise ValueError(f"config _base must be a path string: {path}")

    base_path = path.parent / base
    base_data = _load_with_base(base_path, (*parents, path))

    return _deep_merge(base_data, data)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` on top of ``base``. Non-dict values overwrite."""
    out: dict[str, Any] = dict(base)

    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v

    return out


def _apply_override(data: dict[str, Any], kv: str) -> None:
    """Apply one ``key.subkey=val`` override (in place).

    Value parsing goes through ``yaml.safe_load`` so scalars, bools, ints,
    floats, and small inline lists (``[1, 2]``) all Just Work.
    """
    if "=" not in kv:
        raise ValueError(f"--set expects 'key=val', got {kv!r}")

    key, val_str = kv.split("=", 1)
    parts = key.split(".")
    if "" in parts:
        raise ValueError(f"--set key {key!r} contains an empty key segment")

    try:
        value = yaml.safe_load(val_str)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in --set value for {key!r}: {exc}") from exc

    cursor = data
    for p in parts[:-1]:
        nxt = cursor.get(p)
        if not isinstance(nxt, dict):
            nxt = {}
            cursor[p] = nxt
        cursor = nxt

    cursor[parts[-1]] = value


def validate_config_file(config_path: str | Path) -> Path:
    """Resolve a selected configuration and require a readable regular file."""
    selected = Path(config_path).resolve()

    if not selected.is_file() or not os.access(selected, os.R_OK):
        raise ValueError(f"runtime config is not a readable file: {selected}")
    return selected


def validate_runtime_preflight(
    *,
    config_path: str | Path,
    model_weight: str | Path,
    retrieval_weight: str | Path | None,
) -> None:
    """Fail before CUDA setup when a required runtime input cannot be opened."""
    validate_config_file(config_path)

    weights = []
    if not is_hf_checkpoint_spec(model_weight):
        weights.append(("model weight", Path(model_weight).expanduser()))
    if retrieval_weight is not None:
        weights.append(("retrieval weight", Path(retrieval_weight)))

    for label, path in weights:
        if not path.is_file() or not os.access(path, os.R_OK):
            raise ValueError(f"runtime {label} is not a readable file: {path}")

    from map2slam.optimization.bindings import require_gtsam_bindings

    require_gtsam_bindings()


def validate_default_config(cfg):
    """Check the derived native threshold before models or outputs are allocated."""
    from map2slam.optimization.loop_selection import build_gnc_config

    if cfg.online_correction.enabled and cfg.online_correction.ipgo.gnc_tls:
        build_gnc_config(cfg.online_correction.ipgo)
