"""
AggregatorStream - Streaming causal aggregator with static tracking caches and full-view SDPA.

Provides:
- Temporal causal attention
- Sliding window support
- Scale token for scale estimation frames
- Streaming inference with fixed-window KV cache
"""

import logging
import torch
import torch.nn as nn
from typing import Optional, Tuple, List

from lingbot_map.layers.block import SDPABlock, StaticSDPABlock
from lingbot_map.layers.rope import WanRotaryPosEmbed
from lingbot_map.aggregator.base import AggregatorBase, slice_expand_and_flatten

logger = logging.getLogger(__name__)


class AggregatorStream(AggregatorBase):
    """
    Streaming causal aggregator with static caches and SDPA.

    Features:
    - Temporal causal attention (each frame only attends to past frames)
    - Sliding window support to limit attention scope
    - Scale token for scale estimation frames
    - Streaming inference with static KV caches
    """

    def __init__(
        self,
        # Causal-specific parameters
        sliding_window_size: int = -1,
        num_frame_for_scale: int = 1,
        attend_to_scale_frames: bool = False,
        enable_3d_rope: bool = False,
        max_frame_num: int = 1024,
        # KV cache parameters
        kv_cache_sliding_window: int = 64,
        kv_cache_scale_frames: int = 8,
        kv_cache_cross_frame_special: bool = True,
        kv_cache_include_scale_frames: bool = True,
        kv_cache_camera_only: bool = False,
        # Base class parameters via **kwargs
        **kwargs,
    ):
        """
        Initialize AggregatorStream.

        Args:
            sliding_window_size: Sliding window size in blocks (-1 for full causal)
            num_frame_for_scale: Number of scale estimation frames
            attend_to_scale_frames: Include scale frames in attention
            enable_3d_rope: Enable 3D RoPE for temporal dimension in KV cache
            max_frame_num: Maximum number of frames for 3D RoPE
            kv_cache_sliding_window: Sliding window size for KV cache eviction
            kv_cache_scale_frames: Number of scale frames to keep in KV cache
            kv_cache_cross_frame_special: Keep special tokens from evicted frames
            kv_cache_include_scale_frames: Include scale frames in KV cache
            kv_cache_camera_only: Only keep camera tokens from evicted frames
            **kwargs: Base class parameters
        """
        self.sliding_window_size = sliding_window_size
        self.num_frame_for_scale = num_frame_for_scale
        self.attend_to_scale_frames = attend_to_scale_frames
        self.enable_3d_rope = enable_3d_rope
        self.max_frame_num = max_frame_num

        # KV cache parameters
        self.kv_cache_sliding_window = kv_cache_sliding_window
        self.kv_cache_scale_frames = kv_cache_scale_frames
        self.kv_cache_cross_frame_special = kv_cache_cross_frame_special
        self.kv_cache_include_scale_frames = kv_cache_include_scale_frames
        self.kv_cache_camera_only = kv_cache_camera_only

        use_static_kv = kwargs.pop('use_static_kv', False)
        static_kv_window_frames = kwargs.pop('static_kv_window_frames', 64)
        use_fused_lse_merge = kwargs.pop('use_fused_lse_merge', False)
        use_fused_qkv_post = kwargs.pop('use_fused_qkv_post', False)
        use_sage_attention = kwargs.pop('use_sage_attention', False)
        spatial_kv_stride = kwargs.pop('spatial_kv_stride', 1)

        self.use_static_kv = use_static_kv
        self.static_kv_window_frames = static_kv_window_frames
        self.use_fused_lse_merge = use_fused_lse_merge
        self.use_fused_qkv_post = use_fused_qkv_post
        self.use_sage_attention = use_sage_attention
        self.spatial_kv_stride = spatial_kv_stride

        # Call parent __init__
        super().__init__(**kwargs)

        # Initialize KV cache
        self._init_kv_cache()

        # Initialize 3D RoPE if enabled
        if self.enable_3d_rope:
            self._init_3d_rope()

        # Fused qkv-post (B-2b): flag the static global blocks so their
        # streaming hot path routes through the Triton kernel.
        if self.use_sage_attention:
            # The FP8 patch-slab mirrors are maintained by the fused
            # append epilogue; without it they would go stale.
            assert self.use_fused_qkv_post, (
                "use_sage_attention requires use_fused_qkv_post "
                "(quantize-on-append lives in its store epilogue)"
            )
        if self.use_fused_qkv_post:
            assert self.use_static_kv and self.enable_3d_rope, (
                "use_fused_qkv_post requires use_static_kv + enable_3d_rope"
            )
            for blk in self.global_blocks:
                assert isinstance(blk.attn.q_norm, nn.LayerNorm), (
                    "fused qkv-post kernel assumes LayerNorm qk_norm"
                )
                blk._use_fused_qkv_post = True

    def _build_blocks(
        self,
        block_fn,
        depth: int,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float,
        qkv_bias: bool,
        proj_bias: bool,
        ffn_bias: bool,
        init_values: float,
        qk_norm: bool,
    ):
        """Build frame and global blocks for streaming causal mode."""
        block_params = dict(
            dim=embed_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            ffn_bias=ffn_bias,
            init_values=init_values,
            qk_norm=qk_norm,
        )

        # Frame blocks: Standard Block + RoPE
        self.frame_blocks = nn.ModuleList(
            [block_fn(**block_params, rope=self.rope) for _ in range(depth)]
        )

        # Static caches serve tracking; complete-view queries use SDPA.
        if self.use_static_kv:
            GlobalBlockCls = StaticSDPABlock
        else:
            GlobalBlockCls = SDPABlock

        self.global_blocks = nn.ModuleList(
            [
                GlobalBlockCls(
                    **block_params,
                    rope=self.rope if not self.disable_global_rope else None,
                    kv_cache_sliding_window=self.kv_cache_sliding_window,
                    kv_cache_scale_frames=self.kv_cache_scale_frames,
                    kv_cache_cross_frame_special=self.kv_cache_cross_frame_special,
                    kv_cache_include_scale_frames=self.kv_cache_include_scale_frames,
                    kv_cache_camera_only=self.kv_cache_camera_only,
                )
                for _ in range(depth)
            ]
        )

    def _setup_special_tokens(self):
        """Setup camera, register, and scale tokens for causal mode."""
        # Camera token
        self.camera_token = nn.Parameter(torch.randn(1, 2, 1, self.embed_dim))

        # Register tokens
        if self.num_register_tokens > 0:
            self.register_token = nn.Parameter(
                torch.randn(1, 2, self.num_register_tokens, self.embed_dim)
            )

        # Scale token (causal mode specific)
        self.scale_token = nn.Parameter(torch.ones(1, 2, 1, self.embed_dim))

        # Initialize
        nn.init.normal_(self.camera_token, std=1e-6)
        if self.num_register_tokens > 0:
            nn.init.normal_(self.register_token, std=1e-6)
        nn.init.normal_(self.scale_token, std=1e-6)

        # Token indexing (includes scale token)
        self.patch_start_idx = 1 + self.num_register_tokens + 1  # camera + register + scale
        self.num_special_tokens = 1 + self.num_register_tokens + 1

    def _init_kv_cache(self):
        """Initialize KV cache for streaming inference."""
        self.static_kv_manager = None  # StaticDenseKVCacheManager (lazy-initialized)
        self.kv_cache = {}  # Dict-based cache for SDPA
        self.total_frames_processed = 0
        self._cached_pos3d = None

        # Static-path per-frame constants (built once per run; window-local,
        # NOT cleared by clean_kv_cache — identical for every window).
        self._static_pos3d_table = None
        self._static_pos3d_hw = None
        self._static_pos3d_cossin = None
        self._static_special_tokens = None

        if not self.use_static_kv:
            # Dict-based KV cache for SDPA
            if hasattr(self, 'depth'):
                for i in range(self.depth):
                    self.kv_cache[f"k_{i}"] = None
                    self.kv_cache[f"v_{i}"] = None
                    self.kv_cache[f"k_{i}_special"] = None
                    self.kv_cache[f"v_{i}_special"] = None
                logger.info(f"SDPA KV cache initialized with {self.depth} blocks")

    def _get_static_manager(
        self,
        device,
        dtype,
        tokens_per_frame,
        patch_grid_hw=None,
    ):
        """Lazily initialize StaticDenseKVCacheManager on first use."""
        if self.static_kv_manager is None:
            from lingbot_map.layers.static_kv_cache import StaticDenseKVCacheManager

            num_heads = self.embed_dim // 64  # head_dim = 64 for ViT-L
            if dtype == torch.float32:
                dtype = torch.bfloat16

            self.static_kv_manager = StaticDenseKVCacheManager(
                num_blocks=self.depth,
                window_frames=self.static_kv_window_frames,
                tokens_per_frame=tokens_per_frame,
                num_heads=num_heads,
                head_dim=64,
                device=device,
                dtype=dtype,
                num_special_tokens=self.num_special_tokens,
                scale_frames=self.kv_cache_scale_frames,
                sliding_window=self.kv_cache_sliding_window,
                use_fused_lse_merge=self.use_fused_lse_merge,
                use_sage_attention=self.use_sage_attention,
                spatial_kv_stride=self.spatial_kv_stride,
                patch_grid_hw=patch_grid_hw,
            )
            logger.info(
                "Static dense KV cache initialized: "
                f"{self.depth} blocks, "
                f"window_frames={self.static_kv_window_frames}, "
                f"tokens_per_frame={tokens_per_frame}, "
                f"spatial_kv_stride={self.static_kv_manager.spatial_kv_stride_hw} "
                f"(configured={self.spatial_kv_stride})"
            )

        return self.static_kv_manager

    def clean_kv_cache(self):
        """Clean KV cache (call this when starting a new sequence)."""
        if self.static_kv_manager is not None:
            self.static_kv_manager.reset()

        if self.kv_cache:
            for key in list(self.kv_cache.keys()):
                self.kv_cache[key] = None

        self.total_frames_processed = 0
        self._cached_pos3d = None
        logger.info("KV cache cleaned")

    def _init_3d_rope(self):
        """Initialize 3D RoPE for streaming inference."""
        if not self.enable_3d_rope:
            self.rope3d = None
            return

        num_heads = 16
        head_dim = self.embed_dim // num_heads

        self.rope3d = WanRotaryPosEmbed(
            attention_head_dim=head_dim,
            patch_size=(1, self.patch_size, self.patch_size),
            max_seq_len=self.max_frame_num,
        )
        logger.info(
            f"3D RoPE initialized for max {self.max_frame_num} frames, head_dim={head_dim}"
        )

    def _get_3d_positions_streaming(
        self,
        num_frames,
        H,
        W,
        device,
        f_start,
        f_end,
    ):
        """
        Generate 3D RoPE positions for streaming mode with correct global frame indices.

        Args:
            num_frames: Number of frames in current batch
            H, W: Image height and width
            device: Device to create positions on
            f_start: Global start frame index
            f_end: Global end frame index

        Returns:
            pos3d: [1, 1, num_frames * P, head_dim//2] complex tensor
        """
        if self.rope3d is None:
            return None

        pph = H // self.patch_size
        ppw = W // self.patch_size

        pos3d = self.rope3d(
            ppf=num_frames,
            pph=pph,
            ppw=ppw,
            patch_start_idx=self.num_special_tokens,
            device=device,
            f_start=f_start,
            f_end=f_end,
        )

        return pos3d

    def _get_static_pos3d_table(self, H, W, device):
        """Precomputed per-frame 3D RoPE positions for the static window.

        table[i] == _get_3d_positions_streaming(1, H, W, device, i, i+1).
        Frame indices are window-local and bounded by
        ``static_kv_window_frames`` (clean_kv_cache resets the counter), so
        one table serves every window of the run. The per-step lookup is a
        pure device-side index_select on the manager's frame counter.
        """
        if self._static_pos3d_table is None:
            entries = [
                self._get_3d_positions_streaming(1, H, W, device, i, i + 1)
                for i in range(self.static_kv_window_frames)
            ]
            self._static_pos3d_table = torch.stack(entries, dim=0)
            self._static_pos3d_hw = (H, W)

        assert self._static_pos3d_hw == (H, W), (
            f"image size changed mid-run: {self._static_pos3d_hw} -> {(H, W)}"
        )

        return self._static_pos3d_table

    def _get_static_pos3d_cossin_tables(self, H, W, device):
        """fp32 (cos, sin) companions of the static pos3d table.

        Shapes: [window_frames, P, head_dim//2] each; row f matches
        table[f] (window-local frame index), so the per-step lookup is the
        same device-side index_select on the manager's frame counter.
        Consumed by the fused qkv-post kernel, which reads real cos/sin
        instead of the complex freqs (torchinductor cannot codegen the
        complex ops; the fp32 tables are also one rounding step closer to
        the fp64 pipeline than eager's per-call bf16 cast).
        """
        if self._static_pos3d_cossin is None:
            table = self._get_static_pos3d_table(H, W, device)
            # table: [window_frames, 1, 1, P, D//2] complex
            flat = table.reshape(table.shape[0], table.shape[-2], table.shape[-1])
            self._static_pos3d_cossin = (
                flat.real.to(torch.float32).contiguous(),
                flat.imag.to(torch.float32).contiguous(),
            )

        return self._static_pos3d_cossin

    def _prepare_special_tokens(
        self,
        B: int,
        S_local: int,
        S_global: int,
        C: int,
        num_frame_for_scale: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Prepare camera, register, and scale tokens.

        Args:
            B: Batch size
            S_local: Local sequence length
            S_global: Global sequence length
            C: Embedding dimension
            num_frame_for_scale: Number of frames for scale estimation

        Returns:
            Special tokens [B*S_global, N_special, C]
        """
        # Get effective num_frame_for_scale
        scale_frames = (
            self.num_frame_for_scale
            if num_frame_for_scale is None
            else num_frame_for_scale
        )

        # Static-path steady state (stream step with the scale prefix already
        # cached): the assembled specials are frame-independent — camera and
        # register tokens are per-frame constants and the scale token always
        # takes its "rest" variant once S_true > scale_frames. Cache the
        # tensor once; the Python branches below would otherwise re-run
        # slice_expand_and_flatten every frame (and would bake a stale frame
        # count under CUDA-graph capture, harmlessly but confusingly).
        static_steady = (
            self.use_static_kv
            and B == 1
            and S_global == 1
            and self.static_kv_manager is not None
            and self.static_kv_manager.num_frames >= scale_frames
        )
        if static_steady and self._static_special_tokens is not None:
            return self._static_special_tokens

        # Check cache state for all backends
        has_static_cache = (
            self.static_kv_manager is not None and self.static_kv_manager.num_frames > 0
        )
        has_sdpa_cache = self.kv_cache is not None and self.kv_cache.get("k_0") is not None

        # Determine if we're in causal inference mode based on KV cache state
        causal_inference = True

        if causal_inference and has_static_cache:
            S_cached = self.static_kv_manager.num_frames
            S_true = S_cached + S_global
        elif causal_inference and has_sdpa_cache:
            _, _, S_cached, _, _ = self.kv_cache["k_0"].shape
            S_true = S_cached + S_global
        else:
            S_true = S_global

        # Expand tokens based on mode
        if causal_inference and S_true > S_global:
            # Streaming mode: expand with S_true, then slice to get current frames
            effective_scale_frames = min(scale_frames, S_true)

            camera_token_full = slice_expand_and_flatten(self.camera_token, B, S_true)
            camera_token = camera_token_full[-S_global:, :, :]

            register_token_full = slice_expand_and_flatten(self.register_token, B, S_true)
            register_token = register_token_full[-S_global:, :, :]

            scale_token_full = slice_expand_and_flatten(
                self.scale_token, B, S_true, first_num_frame=effective_scale_frames
            )
            scale_token = scale_token_full[-S_global:, :, :]
        else:
            # Batch mode or first inference: expand directly
            effective_scale_frames = min(scale_frames, S_global)

            camera_token = slice_expand_and_flatten(self.camera_token, B, S_global)
            register_token = slice_expand_and_flatten(self.register_token, B, S_global)
            scale_token = slice_expand_and_flatten(
                self.scale_token, B, S_global, first_num_frame=effective_scale_frames
            )

        special_tokens = torch.cat([camera_token, register_token, scale_token], dim=1)

        # Verify shape
        expected_shape = (B * S_global, self.num_special_tokens, C)
        assert special_tokens.shape == expected_shape, (
            f"Expected {expected_shape}, got {special_tokens.shape}"
        )

        if static_steady:
            self._static_special_tokens = special_tokens

        return special_tokens

    def _process_global_attention(
        self,
        tokens: torch.Tensor,
        B: int,
        S_local: int,
        S_global: int,
        P: int,
        C: int,
        global_idx: int,
        pos: Optional[torch.Tensor] = None,
        # Mode-specific parameters
        num_frame_for_scale: Optional[int] = None,
        sliding_window_size: Optional[int] = None,
        num_frame_per_block: int = 1,
        **kwargs,
    ) -> Tuple[torch.Tensor, int, List[torch.Tensor]]:
        """
        Process global attention with the configured static or SDPA blocks.

        Args:
            tokens: Input tokens
            B: Batch size
            S_local: Local sequence length
            S_global: Global sequence length
            P: Tokens per frame
            C: Embedding dimension
            global_idx: Current global block index
            pos: Position embeddings
            num_frame_for_scale: Number of frames for scale estimation
            sliding_window_size: Sliding window size in blocks
            num_frame_per_block: Number of frames per processing block

        Returns:
            (tokens, global_idx, intermediates)
        """
        # Extract image dimensions from kwargs for 3D RoPE
        image_height = kwargs.get('image_height', self.img_size)
        image_width = kwargs.get('image_width', self.img_size)

        return self._process_causal_stream(
            tokens,
            B,
            S_local,
            S_global,
            P,
            C,
            global_idx,
            pos,
            num_frame_per_block,
            sliding_window_size,
            num_frame_for_scale,
            image_height=image_height,
            image_width=image_width,
        )

    def _process_causal_stream(
        self,
        tokens: torch.Tensor,
        B: int,
        S_local: int,
        S_global: int,
        P: int,
        C: int,
        global_idx: int,
        pos: Optional[torch.Tensor] = None,
        num_frame_per_block: int = 1,
        sliding_window_size: Optional[int] = None,
        num_frame_for_scale: Optional[int] = None,
        image_height: Optional[int] = None,
        image_width: Optional[int] = None,
    ):
        """
        Causal attention using static tracking caches or complete-view SDPA.

        Args:
            tokens: Input tokens [B*S_local, P, C]
            B: Batch size
            S_local: Local sequence length
            S_global: Global sequence length
            P: Number of patches per frame (includes special tokens)
            C: Channel dimension
            global_idx: Starting block index
            pos: Position embeddings [B*S_global, P, 2]
            num_frame_per_block: Number of frames per block
            sliding_window_size: Sliding window size in blocks
            num_frame_for_scale: Number of scale frames
            image_height: Image height for 3D RoPE calculation
            image_width: Image width for 3D RoPE calculation

        Returns:
            (tokens, global_idx, intermediates): Updated tokens, next block index, intermediate outputs
        """
        # Get effective parameters
        scale_frames = (
            num_frame_for_scale
            if num_frame_for_scale is not None
            else self.num_frame_for_scale
        )

        # Reshape tokens: [B*S_local, P, C] -> [B, S_local*P, C]
        if tokens.shape != (B, S_local * P, C):
            tokens = tokens.view(B, S_local, P, C).view(B, S_local * P, C)

        # Calculate number of frames for block mask
        num_frames = S_global
        num_patches = P - self.num_special_tokens

        # Check if this is the first block group
        is_first_block_group = (global_idx < self.aa_block_size)

        static_manager = None
        if self.use_static_kv:
            static_manager = self._get_static_manager(
                tokens.device,
                tokens.dtype,
                tokens_per_frame=P,
                patch_grid_hw=(
                    (image_height if image_height is not None else self.img_size)
                    // self.patch_size,
                    (image_width if image_width is not None else self.img_size)
                    // self.patch_size,
                ),
            )

        if self.enable_3d_rope and self.rope3d is not None:
            if is_first_block_group:
                H = image_height if image_height is not None else self.img_size
                W = image_width if image_width is not None else self.img_size
                if (
                    self.use_static_kv
                    and S_global == 1
                    and static_manager is not None
                ):
                    # Static-path stream step: device-indexed lookup into a
                    # precomputed per-frame position table. The manager's
                    # device frame counter (pre-begin_frame) IS the window-
                    # local frame index — no Python frame index on the hot
                    # path, so the lookup is CUDA-graph-capturable.
                    if self.use_fused_qkv_post:
                        # Fused qkv-post: stash this frame's fp32 cos/sin
                        # rows on the manager for the fused cache update.
                        cos_t, sin_t = self._get_static_pos3d_cossin_tables(
                            H, W, tokens.device
                        )
                        fidx = static_manager._frame_idx
                        static_manager.set_fused_rope(
                            cos_t.index_select(0, fidx).squeeze(0),
                            sin_t.index_select(0, fidx).squeeze(0),
                        )
                        pos3d = None
                    else:
                        table = self._get_static_pos3d_table(H, W, tokens.device)
                        pos3d = table.index_select(
                            0, static_manager._frame_idx
                        ).squeeze(0)
                else:
                    f_start = self.total_frames_processed
                    f_end = self.total_frames_processed + S_global
                    pos3d = self._get_3d_positions_streaming(
                        S_global, H, W, tokens.device, f_start, f_end
                    )

                self._cached_pos3d = pos3d
            else:
                pos3d = self._cached_pos3d

            pos = pos3d
        else:
            # Reshape pos: [B*S_global, P, 2] -> [B, S_global*P, 2]
            if pos is not None and pos.shape != (B, S_global * P, 2):
                pos = pos.view(B, S_global, P, 2).view(B, S_global * P, 2)

        intermediates = []

        # Refresh shared cache indices once before the frame's first block.
        if (
            static_manager is not None
            and is_first_block_group
            and S_global == 1
        ):
            static_manager.begin_frame()

        # Process blocks with KV cache
        for _ in range(self.aa_block_size):
            num_patches = P - self.num_special_tokens
            if self.use_static_kv:
                tokens = self.global_blocks[global_idx](
                    tokens,
                    pos=pos,
                    num_patches=num_patches,
                    num_special=self.num_special_tokens,
                    num_frames=num_frames,
                    enable_3d_rope=self.enable_3d_rope,
                    kv_cache=static_manager,
                    global_idx=global_idx,
                    num_frame_per_block=num_frame_per_block,
                    num_frame_for_scale=scale_frames,
                    num_register_tokens=self.num_register_tokens,
                )
            else:
                tokens = self.global_blocks[global_idx](
                    tokens,
                    pos=pos,
                    num_patches=num_patches,
                    num_special=self.num_special_tokens,
                    num_frames=num_frames,
                    enable_3d_rope=self.enable_3d_rope,
                    kv_cache=self.kv_cache,
                    global_idx=global_idx,
                    num_frame_per_block=num_frame_per_block,
                    num_frame_for_scale=scale_frames,
                    num_register_tokens=self.num_register_tokens,
                )

            global_idx += 1
            intermediates.append(tokens.view(B, S_local, P, C))

        # Update total frames processed counter only on the first block group
        if is_first_block_group:
            self.total_frames_processed += S_global

        return tokens, global_idx, intermediates
