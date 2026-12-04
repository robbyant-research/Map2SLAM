"""LingBot-Map construction, output decoding and fresh-query inference."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional
import torch
import torch.nn as nn
from map2slam import get_logger
from map2slam.inference.checkpoint import resolve_checkpoint_path
import numpy as np


logger = get_logger("model")


def build_default_model(
    checkpoint_path: Optional[str | Path] = None,
    device: torch.device | str = "cuda",
    autocast_dtype: torch.dtype = torch.bfloat16,
    img_size: int = 518,
    patch_size: int = 14,
    num_scale_frames: int = 8,
    max_frame_num: int = 1024,
    kv_cache_sliding_window: int = 64,
    use_static_kv: bool = False,
    static_kv_window_frames: int = 64,
    camera_num_iterations: int = 4,
    heads_bf16_depth: bool = False,
    heads_bf16_camera: bool = False,
    fused_attention_merge: bool = False,
    fused_qkv_cache_update: bool = False,
    use_sage_attention: bool = False,
    compile_frame_blocks: bool = False,
    compile_global_blocks: bool = False,
    spatial_kv_stride: Literal["auto"] | tuple[int, int] = (1, 1),
) -> nn.Module:
    """Construct a ``GCTStream`` (windowed variant) and load a checkpoint.

    The aggregator (DINOv2 trunk) is cast to ``autocast_dtype`` to save
    memory; the prediction heads run fp32 by default (gct_base disables
    autocast inside ``_predict_*`` and upcasts inputs) — the
    ``heads_bf16_*`` levers switch a head to bf16 autocast.
    The release runner fixes head precision and exposes causal acceleration switches.
    """
    from lingbot_map.models.gct_stream_window import GCTStream

    model = GCTStream(
        img_size=img_size,
        patch_size=patch_size,
        enable_3d_rope=True,
        max_frame_num=max_frame_num,
        kv_cache_sliding_window=kv_cache_sliding_window,
        kv_cache_scale_frames=num_scale_frames,
        kv_cache_cross_frame_special=True,
        kv_cache_include_scale_frames=True,
        use_static_kv=use_static_kv,
        static_kv_window_frames=static_kv_window_frames,
        use_fused_lse_merge=fused_attention_merge,
        use_fused_qkv_post=fused_qkv_cache_update,
        use_sage_attention=use_sage_attention,
        camera_num_iterations=camera_num_iterations,
        spatial_kv_stride=spatial_kv_stride,
    )

    if checkpoint_path is not None:
        # Load on CPU to avoid a full checkpoint allocation on the GPU.
        # mmap also avoids eagerly materializing all checkpoint storage in
        # host RAM, but requires zipfile-format serialization.
        try:
            ckpt = torch.load(
                str(checkpoint_path),
                map_location="cpu",
                weights_only=False,
                mmap=True,
            )
        except (RuntimeError, ValueError):
            # Legacy (non-zipfile) serialization does not support mmap.
            ckpt = torch.load(
                str(checkpoint_path),
                map_location="cpu",
                weights_only=False,
            )

        state_dict = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        missing, unexpected = model.load_state_dict(state_dict, strict=False)

        if missing:
            logger.info("build_default_model: missing keys: %d", len(missing))

        if unexpected:
            logger.info("build_default_model: unexpected keys: %d", len(unexpected))

    model = model.to(device).eval()

    if autocast_dtype != torch.float32 and getattr(model, "aggregator", None) is not None:
        model.aggregator = model.aggregator.to(dtype=autocast_dtype)

    model.heads_bf16_depth = heads_bf16_depth
    model.heads_bf16_camera = heads_bf16_camera

    if compile_frame_blocks or compile_global_blocks:
        model.compile_tracking_blocks(
            frame_blocks=compile_frame_blocks,
            global_blocks=compile_global_blocks,
        )

    return model


def build_tracking_model(
    cfg,
    device: torch.device,
    *,
    checkpoint_path: Path,
    window_layout,
):
    return build_default_model(
        checkpoint_path=checkpoint_path,
        device=device,
        autocast_dtype=torch.bfloat16,
        # Keep checkpoint positional weights on their training grid. The
        # preprocessed raster is supplied by the loader and interpolated by DINO.
        img_size=518,
        patch_size=14,
        num_scale_frames=window_layout.scale_frames,
        kv_cache_sliding_window=cfg.tracking.attention_window_keyframes,
        use_static_kv=True,
        static_kv_window_frames=(
            window_layout.static_cache_capacity_frames
        ),
        camera_num_iterations=cfg.model.camera_iterations,
        # Precision is fixed; causal acceleration switches support ablations.
        heads_bf16_depth=True,
        heads_bf16_camera=False,
        fused_attention_merge=cfg.tracking.acceleration.fused_attention_merge,
        fused_qkv_cache_update=cfg.tracking.acceleration.fused_qkv_cache_update,
        use_sage_attention=cfg.tracking.acceleration.sage_attention,
        compile_frame_blocks=cfg.tracking.acceleration.compile_frame_blocks,
        compile_global_blocks=cfg.tracking.acceleration.compile_global_blocks,
        spatial_kv_stride=cfg.tracking.acceleration.kv_spatial_stride,
    )


def build_bidirectional_model(
    cfg,
    device,
    *,
    view_count: int,
    checkpoint_path: Path | None = None,
):
    """Build the cache-free SDPA model for any complete view population."""
    if view_count < 1:
        raise ValueError("bidirectional prefix requires at least one view")

    if checkpoint_path is None:
        checkpoint_path = resolve_checkpoint_path(cfg.model.checkpoint_path)

    return build_default_model(
        checkpoint_path=checkpoint_path,
        device=device,
        # The checkpoint grid stays fixed; DINO interpolates to the input raster.
        img_size=518,
        use_static_kv=False,
        num_scale_frames=view_count,
        kv_cache_sliding_window=max(64, view_count),
        camera_num_iterations=cfg.model.camera_iterations,
        heads_bf16_depth=True,
    )


def forward_complete_bidirectional(model, images, tokens, bridge):
    """Run one fresh query with full local view visibility and staged DINO tokens."""
    if images.ndim != 5 or images.shape[0] < 1 or images.shape[1] < 1:
        raise ValueError("bidirectional prefix images must be [B,N,3,H,W]")

    view_count = int(images.shape[1])

    bridge.stage(tokens)

    try:
        return model.forward(
            images,
            num_frame_for_scale=view_count,
            num_frame_per_block=view_count,
            causal_inference=True,
        )
    finally:
        bridge.clear()


def remove_fresh_global_cache(model):
    """Select the vendored SDPA batch branch with identical full visibility."""
    from lingbot_map.layers.attention import SDPAAttention

    existing = getattr(model, '_map2slam_fresh_hooks', None)
    if existing is not None:
        return existing

    def fresh_only(module, args, kwargs):
        cache = kwargs.get('kv_cache')
        count = kwargs.get('num_frame_per_block')
        if count != kwargs.get('num_frame_for_scale'):
            raise ValueError('fresh attention requires one complete scale-prefix block')

        if cache is not None and any(
            v is not None for v in cache.values()
        ):
            raise ValueError('fresh attention cannot consume streaming cache state')

        return args, dict(kwargs, kv_cache=None)

    handles = []
    for block in model.aggregator.global_blocks:
        if not isinstance(block.attn, SDPAAttention):
            raise TypeError('fresh attention acceleration requires dedicated SDPA blocks')

        handles.append(
            block.attn.register_forward_pre_hook(fresh_only, with_kwargs=True)
        )

    model._map2slam_fresh_hooks = handles

    return handles


def quat_xyzw_to_R(quat: np.ndarray) -> np.ndarray:
    """Vectorised XYZW quaternion → rotation matrix.

    Args:
        quat: ``[..., 4]`` floating XYZW (scalar-last) quaternion.
            Divide by its norm, clamped below at 1e-8, before applying the
            rotation formula. This preserves proper rotations for non-unit
            predictions with norms above the clamp.

    Returns:
        ``[..., 3, 3]`` matrix with the input floating dtype. Quaternion
        norms below 1e-8 are not fully normalized by the clamped division.
    """
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    quat = quat / np.clip(norm, 1e-8, None)

    x, y, z, w = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]

    R = np.empty(quat.shape[:-1] + (3, 3), dtype=quat.dtype)
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - z * w)
    R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w)
    R[..., 2, 1] = 2 * (y * z + x * w)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)

    return R


def pose_enc_to_se3(pose_enc: np.ndarray) -> np.ndarray:
    """``pose_enc[..., :9]`` (c2w) → 4×4 c2w SE(3) matrix.

    Last row is the constant ``[0, 0, 0, 1]``. Output dtype is float64 so
    downstream linear-algebra paths and GTSAM factors stay in
    double precision.
    """
    pose_enc = np.asarray(pose_enc, dtype=np.float64)

    C = pose_enc[..., :3]
    quat = pose_enc[..., 3:7]
    R = quat_xyzw_to_R(quat)

    T = np.zeros(pose_enc.shape[:-1] + (4, 4), dtype=np.float64)
    T[..., :3, :3] = R
    T[..., :3, 3] = C
    T[..., 3, 3] = 1.0

    return T


def pose_enc_to_K(pose_enc: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    """``pose_enc[..., 7:9]`` (fov_h, fov_w in radians) → 3×3 intrinsics.

    Decode the model's per-frame field-of-view angles with:

        fy = (H / 2) / tan(fov_h / 2)
        fx = (W / 2) / tan(fov_w / 2)
        cx = W / 2,  cy = H / 2

    Accepts one pose encoding and returns float64 intrinsics. The model can
    output different FOV values across frames and windows; decode each
    frame's K separately when unprojecting its depth.
    """
    pose_enc = np.asarray(pose_enc, dtype=np.float64)
    H, W = int(hw[0]), int(hw[1])

    fov_h = float(pose_enc[..., 7])
    fov_w = float(pose_enc[..., 8])
    fy = (H / 2.0) / np.tan(fov_h / 2.0)
    fx = (W / 2.0) / np.tan(fov_w / 2.0)

    K = np.array(
        [
            [fx, 0.0, W / 2.0],
            [0.0, fy, H / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    return K
