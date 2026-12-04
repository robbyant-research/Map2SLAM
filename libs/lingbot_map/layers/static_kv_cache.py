"""Fixed-window, CUDA-graph-compatible patch and special-token KV caches.

The patch ring pins the initialization frames and retains recent frame patches;
special tokens remain append-only across the window. Device-side write indices
and valid-prefix lengths exclude stale storage without clearing the slabs.

Streaming attention merges patch and special-token outputs using their LSEs.
The optional Sage path quantizes the patch ring after initialization; masked
SDPA supports full-precision checks. The eager frame-count shadow is not updated
during CUDA Graph replay and must not control captured tensor operations.
"""

import logging
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from lingbot_map.layers.fused_qkv_post import fused_qkv_post

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice as tl_libdevice
    _TRITON_AVAILABLE = True
except ImportError:
    _TRITON_AVAILABLE = False

logger = logging.getLogger(__name__)

# --- Sage FP8 patch-slab constants (quantize-on-append) --------- #
# K int8 per-block scale granularity along seq (sm89 kernel contract).
SAGE_K_SCALE_BLOCK = 64
# Frozen per-channel V fp8 scale = burst amax * headroom. fp8 e4m3 is a
# float format, so widening the scale keeps relative precision for normal
# values and only buys clip protection against post-burst amax overshoot
# (measured up to 3.1x on real slabs; x4 restores fresh-scale error).
SAGE_V_HEADROOM = 4.0
SAGE_V_FP8_MAX = 448.0  # e4m3 finite max (= stock scale_max for fp32 accum)


def _stream_capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _resolve_spatial_kv_stride(
    stride: Literal["auto"] | int | tuple[int, int],
    patches_per_frame: int,
) -> tuple[int, int]:
    """Choose the fixed cache layout from patch count, excluding special tokens."""
    if stride == "auto":
        return (1, 1) if patches_per_frame <= 512 else (2, 2)

    stride_hw = (stride, stride) if isinstance(stride, int) else tuple(stride)
    if (
        len(stride_hw) != 2
        or any(type(value) is not int for value in stride_hw)
        or stride_hw not in ((1, 1), (2, 2))
    ):
        raise ValueError("spatial_kv_stride must be auto, [1, 1] or [2, 2]")

    return stride_hw


if _TRITON_AVAILABLE:

    @triton.jit
    def _sage_requant_k_kernel(
        k_slab_ptr,     # bf16 patch slab [P_len, H, D] (authoritative)
        km_ptr,         # frozen smoothing mean [H, D], slab dtype
        kq_ptr,         # int8 mirror [P_len, H, D]
        ks_ptr,         # fp32 scales [H, NBLK]
        start_ptr,      # [1] int64: first scale block to requantize
        P_len,
        NBLK,
        H,
        D: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Re-quantize BLOCK-token K scale blocks from the bf16 slab.

        One program per (scale block, head). The per-64-token-block scale
        is a cross-token statistic, so appends cannot quantize K inline
        (the fused qkv-post kernel is per-(token, head)); instead this
        kernel re-reads the just-appended bf16 rows PLUS the neighbour
        rows sharing the boundary scale blocks — which is exactly the
        cross-frame boundary treatment: ppf is not a multiple of 64, so a
        frame append straddles its first/last scale block.

        The math mirrors sage's QuantInt8Kernel (sub_mean arm): x =
        f32(k) - f32(km), out-of-range tokens contribute 0, amax floored
        at 1e-7, stored scale = amax/127, codes = rint(x * (127/amax)).
        The only deliberate difference is IEEE division for 127/amax
        where the CUDA build's --use_fast_math uses div.approx — worth
        rounding-tie flips at ~3e-5 density (b3_sage_kernel_probe), and
        this kernel is the single production quantizer (burst + appends)
        so the slab stays self-consistent.

        Programs whose block lands beyond NBLK (constant-size launches
        near the ring end) and re-quantized untouched blocks are both
        harmless: masked out, respectively idempotent.
        """
        j = tl.program_id(0)
        h = tl.program_id(1)
        bid = tl.load(start_ptr) + j
        valid_b = bid < NBLK
        rows = bid * BLOCK + tl.arange(0, BLOCK)
        row_mask = (rows < P_len) & valid_b
        d = tl.arange(0, D)
        offs = (rows[:, None] * H + h) * D + d[None, :]

        x = tl.load(
            k_slab_ptr + offs,
            mask=row_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        kmv = tl.load(km_ptr + h * D + d).to(tl.float32)
        x = tl.where(row_mask[:, None], x - kmv[None, :], 0.0)

        amax = tl.maximum(tl.max(tl.max(tl.abs(x), axis=1), axis=0), 1e-7)
        tl.store(ks_ptr + h * NBLK + bid, amax / 127.0, mask=valid_b)
        q = tl_libdevice.rint(x * (127.0 / amax)).to(tl.int8)
        tl.store(kq_ptr + offs, q, mask=row_mask[:, None])

    @triton.jit
    def _sage_quant_q_kernel(
        q_ptr,          # [tpf, H, D] slab dtype
        qi_ptr,         # [tpf, H, D] int8
        qs_ptr,         # [H, NW] fp32 per-warp scales
        n_tokens,
        NW,
        H,
        D: tl.constexpr,
        WARP: tl.constexpr,
    ):
        """q-only per_warp int8 quant (in-graph, per compute_attention call).

        One program per (32-token warp group, head) — flat warp index w
        covers tokens [w*WARP, (w+1)*WARP), matching the sm89 kernel's
        q_scale layout [H, ceil(tpf/BLKQ) * (BLKQ/WARPQ)]. Same math as
        the K requant kernel minus the mean subtraction (q has no
        smoothing); the stock helper only exists fused with K quant,
        which is exactly the per-call cost sage's stock API dies of.
        """
        w = tl.program_id(0)
        h = tl.program_id(1)
        rows = w * WARP + tl.arange(0, WARP)
        row_mask = rows < n_tokens
        d = tl.arange(0, D)
        offs = (rows[:, None] * H + h) * D + d[None, :]

        x = tl.load(
            q_ptr + offs,
            mask=row_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        amax = tl.maximum(tl.max(tl.max(tl.abs(x), axis=1), axis=0), 1e-7)
        tl.store(qs_ptr + h * NW + w, amax / 127.0)
        q = tl_libdevice.rint(x * (127.0 / amax)).to(tl.int8)
        tl.store(qi_ptr + offs, q, mask=row_mask[:, None])

    @triton.jit
    def _sage_scatter_v_kernel(
        v_dense_ptr,    # current dense V [ppf, H, D], slab dtype
        sample_ptr,     # sampled source rows [N]
        dest_ptr,       # token-major patch-slab destination rows [N]
        recp_ptr,       # frozen reciprocal V scale [H, D]
        vq_ptr,         # fp8 mirror [D, H, padded_len]
        padded_len,
        H,
        D: tl.constexpr,
    ):
        """Quantize sampled current-frame V rows into Sage's FP8 layout.

        PyTorch has no CUDA ``index_copy`` implementation for float8. This
        capture-safe scatter writes the transposed 16-token permutation
        expected by the sm89 kernel directly, using the same frozen
        reciprocal and clipping as the dense fused append epilogue.
        """
        n = tl.program_id(0)
        h = tl.program_id(1)
        src = tl.load(sample_ptr + n)
        dest = tl.load(dest_ptr + n)

        rem = dest % 16
        pair = rem // 2
        col = (
            (dest // 16) * 16
            + ((pair % 4) * 2 + pair // 4) * 2
            + rem % 2
        )

        d = tl.arange(0, D)
        value = tl.load(v_dense_ptr + (src * H + h) * D + d).to(tl.float32)
        recp = tl.load(recp_ptr + h * D + d)
        quantized = tl.maximum(
            tl.minimum(value * recp, 448.0), -448.0
        )
        tl.store(vq_ptr + (d * H + h) * padded_len + col, quantized)

    @triton.jit
    def _lse_merge_kernel(
        out_p_ptr,
        out_s_ptr,
        lse_p_ptr,
        lse_s_ptr,
        out_ptr,
        n_rows,
        H,
        TPF,
        D: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Fused two-segment attention merge (one read-write pass).

        Row r = (token t, head h) with r = t*H + h over out [tpf, H, D]
        (contiguous flash-varlen output); lse is [1, H, tpf] contiguous.
        Math is the same fp32 chain as the eager reference in
        ``compute_attention`` (max / exp / weighted sum / true division),
        so the only residual vs eager is exp ULP noise before the final
        dtype rounding.
        """
        pid = tl.program_id(0)
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        row_mask = rows < n_rows
        t = rows // H
        h = rows % H

        lp = tl.load(lse_p_ptr + h * TPF + t, mask=row_mask, other=0.0)
        ls = tl.load(lse_s_ptr + h * TPF + t, mask=row_mask, other=0.0)
        m = tl.maximum(lp, ls)
        w_p = tl.exp(lp - m)
        w_s = tl.exp(ls - m)
        denom = w_p + w_s

        offs = rows[:, None] * D + tl.arange(0, D)[None, :]
        mask2 = row_mask[:, None]
        o_p = tl.load(out_p_ptr + offs, mask=mask2, other=0.0).to(tl.float32)
        o_s = tl.load(out_s_ptr + offs, mask=mask2, other=0.0).to(tl.float32)
        res = (o_p * w_p[:, None] + o_s * w_s[:, None]) / denom[:, None]
        tl.store(out_ptr + offs, res.to(out_ptr.dtype.element_ty), mask=mask2)


class StaticDenseKVCacheManager:
    """Dense static KV cache for fixed-window streaming attention.

    Args:
        num_blocks:         Number of transformer blocks (one KV slab each).
        window_frames:      Fixed window size W in frames. Windows larger
                            than scale_frames + sliding_window use ring
                            overwrite of the patch region.
        tokens_per_frame:   Tokens per frame (specials + patches), e.g. 413
                            for KITTI (154, 518) @ patch 14.
        num_heads:          KV heads (= QO heads, MHA).
        head_dim:           Per-head dim (64 for ViT-L).
        device:             CUDA device.
        dtype:              Storage/compute dtype (bfloat16 default; fp32 for
                            numerics debugging).
        num_special_tokens: Special tokens per frame (camera + register×N +
                            scale = 6), stored in an append-only slab.
        scale_frames:       Number of always-resident scale frames (8).
        sliding_window:     Sliding window size in frames (64); older
                            frames' patch slots are ring-overwritten.
        use_flash_lse:      Varlen flash attention with per-frame
                            ``seqused_k`` + exact LSE merge (default).
                            False falls back to masked SDPA (required for
                            fp32 debugging).
        use_fused_lse_merge: Replace the eager LSE-merge chain (~10 small
                            elementwise kernels per block) with one Triton
                            kernel. Same fp32 math; residual vs eager is
                            exp-ULP-level only. Requires use_flash_lse and
                            a CUDA device with triton available. Default
                            OFF.
        spatial_kv_stride:  Direct H/W sampling of ordinary tracking K/V.
                            Auto keeps grids of at most 512 patches dense,
                            otherwise uses 2x2. Chosen once per cache; the
                            initialization frames always stay dense.
    """

    def __init__(
        self,
        num_blocks: int,
        window_frames: int,
        tokens_per_frame: int,
        num_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        num_special_tokens: int = 6,
        scale_frames: int = 8,
        sliding_window: int = 64,
        use_flash_lse: bool = True,
        use_fused_lse_merge: bool = False,
        use_sage_attention: bool = False,
        spatial_kv_stride: Literal["auto"] | int | tuple[int, int] = 1,
        patch_grid_hw: tuple[int, int] | None = None,
    ):
        assert window_frames > 0 and tokens_per_frame > 0
        assert 0 < num_special_tokens < tokens_per_frame
        assert scale_frames >= 0 and sliding_window > 0

        stride_hw = _resolve_spatial_kv_stride(
            spatial_kv_stride, tokens_per_frame - num_special_tokens
        )

        spatial_enabled = stride_hw != (1, 1)
        if spatial_enabled and (not use_flash_lse or not _TRITON_AVAILABLE):
            raise ValueError("spatial K/V sampling requires Flash LSE and Triton")

        if use_flash_lse:
            # Private op: pinned to the frozen torch 2.5.x environment.
            assert dtype in (torch.bfloat16, torch.float16), (
                "use_flash_lse needs fp16/bf16 storage (flash kernel); pass "
                "use_flash_lse=False for fp32 numerics debugging"
            )
            assert hasattr(torch.ops.aten, "_flash_attention_forward"), (
                "aten._flash_attention_forward missing "
                f"(torch {torch.__version__}); expected torch 2.5.x"
            )

        if use_fused_lse_merge:
            assert use_flash_lse, "fused LSE merge only exists on the flash path"
            assert _TRITON_AVAILABLE, "use_fused_lse_merge requires triton"
            assert torch.device(device).type == "cuda", (
                "use_fused_lse_merge requires a CUDA device"
            )
            # tl.arange needs a power-of-two block over the head dim.
            assert head_dim & (head_dim - 1) == 0, (
                f"use_fused_lse_merge needs power-of-two head_dim, got {head_dim}"
            )

        if use_sage_attention:
            assert use_flash_lse, (
                "sage attention covers the patch segment only; specials "
                "stay on the flash + LSE-merge path"
            )
            assert dtype == torch.bfloat16, (
                "sage quantize-on-append is validated on bf16 slabs only"
            )
            assert torch.device(device).type == "cuda"
            try:
                import sageattention  # noqa: F401
            except ImportError as e:
                raise ImportError(
                    "use_sage_attention needs the patched SageAttention "
                    "build — see README.md#installation"
                ) from e

        self.use_sage_attention = use_sage_attention
        self.use_fused_lse_merge = use_fused_lse_merge
        self.use_flash_lse = use_flash_lse
        self.num_blocks = num_blocks
        self.window_frames = window_frames
        self.tokens_per_frame = tokens_per_frame
        self.num_special_tokens = num_special_tokens
        self.patches_per_frame = tokens_per_frame - num_special_tokens
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.device = torch.device(device)
        self.dtype = dtype
        self.scale_frames = scale_frames
        self.sliding_window = sliding_window
        self.spatial_kv_stride_hw = stride_hw
        self.spatial_kv_enabled = spatial_enabled
        self._fused_rope = None  # per-frame (cos, sin) for append_qkv_fused

        W = window_frames
        ns, ppf = self.num_special_tokens, self.patches_per_frame

        if self.spatial_kv_enabled:
            assert patch_grid_hw is not None, (
                "spatial K/V subsampling requires patch_grid_hw"
            )
            gh, gw = map(int, patch_grid_hw)
            assert gh > 0 and gw > 0 and gh * gw == ppf, (
                f"patch_grid_hw={patch_grid_hw} does not match {ppf} patches"
            )

            sample = [
                row * gw + col
                for row in range(0, gh, stride_hw[0])
                for col in range(0, gw, stride_hw[1])
            ]
            self.patch_grid_hw = (gh, gw)
            self.sampled_patches_per_frame = len(sample)
            self.history_slots = sliding_window
            self.slab_frames = min(W, scale_frames + sliding_window)
            self.patch_region_len = (
                scale_frames * ppf
                + self.history_slots * self.sampled_patches_per_frame
            )
            self._sampled_patch_idx = torch.tensor(
                sample, dtype=torch.long, device=self.device
            )
        else:
            self.patch_grid_hw = patch_grid_hw
            self.sampled_patches_per_frame = ppf
            self.history_slots = sliding_window
            # Resident patch slab in frames; ring overwrite keeps it constant.
            self.slab_frames = min(W, scale_frames + sliding_window)
            self.patch_region_len = self.slab_frames * ppf

        self.special_region_len = W * ns
        kv_len = self.patch_region_len + self.special_region_len
        self.kv_len = kv_len

        def ring_slot(i: int) -> int:
            if i < scale_frames:
                return i
            return scale_frames + (i - scale_frames) % sliding_window

        # Two token-major slabs: [num_blocks, 2(K/V), S_tokens, H, D].
        # Token-major matches the [tpf, H, D] append layout (index_copy along
        # dim 0, no transpose) and the varlen flash packed-input layout.
        self.kv_patch = torch.zeros(
            num_blocks,
            2,
            self.patch_region_len,
            num_heads,
            head_dim,
            dtype=dtype,
            device=self.device,
        )
        self.kv_special = torch.zeros(
            num_blocks,
            2,
            self.special_region_len,
            num_heads,
            head_dim,
            dtype=dtype,
            device=self.device,
        )

        if self.spatial_kv_enabled:
            self.kv_current = torch.zeros(
                num_blocks,
                2,
                ppf,
                num_heads,
                head_dim,
                dtype=dtype,
                device=self.device,
            )

        # Sage FP8 patch-slab state: quantized MIRRORS of the
        # patch slab — the bf16 slab stays authoritative (warm-up flash
        # reads it; the K requant kernel re-reads it at scale-block
        # boundaries). Appends write both. At steady state every row
        # belongs to the current window, so sage (which has no seqused
        # notion and always sees the full slab) never reads stale content.
        if use_sage_attention:
            n_scale_blocks = (
                self.patch_region_len + SAGE_K_SCALE_BLOCK - 1
            ) // SAGE_K_SCALE_BLOCK
            self.patch_pad_len = (self.patch_region_len + 63) // 64 * 64
            # K int8, token-major (views as NHD [1, P_len, H, D] zero-copy).
            self.kq_patch = torch.zeros(
                num_blocks,
                self.patch_region_len,
                num_heads,
                head_dim,
                dtype=torch.int8,
                device=self.device,
            )
            self.kq_patch_scale = torch.zeros(
                num_blocks,
                num_heads,
                n_scale_blocks,
                dtype=torch.float32,
                device=self.device,
            )
            # V fp8 in the kernel's transposed/permuted layout
            # [head_dim, H, padded_len] per block.
            self.vq_patch = torch.zeros(
                num_blocks,
                head_dim,
                num_heads,
                self.patch_pad_len,
                dtype=torch.float8_e4m3fn,
                device=self.device,
            )
            self.vq_patch_scale = torch.zeros(
                num_blocks,
                num_heads,
                head_dim,
                dtype=torch.float32,
                device=self.device,
            )
            # Reciprocal actually used at quant time; kept separately so
            # append epilogues reproduce the probe's exact arithmetic
            # (recp = max/amax is NOT 1/scale bit-wise).
            self.vq_patch_recp = torch.zeros_like(self.vq_patch_scale)
            # Frozen K smoothing mean (per block), slab dtype for the
            # sub-mean quant entry; cast fp32 where the LSE correction
            # needs it.
            self.km_patch = torch.zeros(
                num_blocks,
                num_heads,
                head_dim,
                dtype=dtype,
                device=self.device,
            )
            self._sage_frozen = False  # eager-only shadow (burst is eager)
            q_bytes = (
                self.kq_patch.nbytes + self.kq_patch_scale.nbytes
                + self.vq_patch.nbytes + self.vq_patch_scale.nbytes
                + self.vq_patch_recp.nbytes + self.km_patch.nbytes
            )
            logger.info(
                "sage quantized patch slabs: %.2f GB on top of %.2f GB bf16 "
                "slabs (P_len=%d, %d scale blocks/block)",
                q_bytes / 2**30,
                (self.kv_patch.nbytes + self.kv_special.nbytes) / 2**30,
                self.patch_region_len,
                n_scale_blocks,
            )

        # Publish sampled current keys into the ring before attention. Rejected
        # trials overwrite the same slot on their next use, so no stale read leaks.
        patch_width = self.sampled_patches_per_frame
        patch_wt = torch.zeros(W, patch_width, dtype=torch.long)
        special_wt = torch.empty(W, ns, dtype=torch.long)
        for i in range(W):
            special_wt[i] = i * ns + torch.arange(ns)
            if self.spatial_kv_enabled:
                if i >= scale_frames:
                    slot = (i - scale_frames) % self.history_slots
                    start = scale_frames * ppf + slot * patch_width
                    patch_wt[i] = start + torch.arange(patch_width)
            else:
                patch_wt[i] = ring_slot(i) * ppf + torch.arange(ppf)

        self._patch_write_table = patch_wt.to(self.device)
        self._special_write_table = special_wt.to(self.device)

        if use_sage_attention:
            # First K scale block touched by frame i's append = its ring
            # slot's first patch row / 64. A constant-size launch of
            # _touched_k_blocks programs from there covers the frame's
            # rows plus both shared boundary blocks.
            self._k_requant_start_table = (
                patch_wt[:, 0] // SAGE_K_SCALE_BLOCK
            ).to(self.device)
            self._k_requant_start = torch.zeros(
                1, dtype=torch.long, device=self.device
            )
            self._touched_k_blocks = (
                patch_width // SAGE_K_SCALE_BLOCK + 2
            )
            # sm89 attention kernel handle + q-quant geometry (per_warp:
            # BLKQ=128 / WARPQ=32 -> 4 contiguous 32-token scales per block).
            from sageattention import sm89_compile
            self._sage_kernel = (
                sm89_compile.qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf
            )
            self._q_scale_len = (
                (tokens_per_frame + 127) // 128 * 4
            )
            self._sm_scale = head_dim ** -0.5
            # Runtime mode switch: the sage patch arm only sees the full
            # slab (no seqused notion), so the caller enables it from the
            # frame AFTER the ring fills — the filling frame stays on
            # flash and triggers sage_refresh_stats. Python-level — read
            # at capture/record time, NOT on the captured hot path;
            # graph W records False, graph S records True.
            self.sage_active = False

        # Valid prefixes include the current frame, appended before attention.
        if self.spatial_kv_enabled:
            n_patch = torch.tensor(
                [
                    (i + 1) * ppf
                    if i < scale_frames
                    else (
                        scale_frames * ppf
                        + min(i - scale_frames + 1, self.history_slots) * patch_width
                    )
                    for i in range(W)
                ],
                dtype=torch.int32,
            )
        else:
            n_patch = torch.tensor(
                [min(i + 1, self.slab_frames) * ppf for i in range(W)],
                dtype=torch.int32,
            )
        n_special = torch.tensor(
            [(i + 1) * ns for i in range(W)], dtype=torch.int32,
        )
        self._n_patch_table = n_patch.to(self.device)
        self._n_special_table = n_special.to(self.device)

        if not self.spatial_kv_enabled:
            vis = torch.zeros(W, kv_len, dtype=torch.bool)
            for i in range(W):
                visible = list(range(min(i + 1, scale_frames)))
                visible += list(range(max(scale_frames, i - sliding_window + 1), i + 1))
                for f in visible:
                    s = ring_slot(f)
                    vis[i, s * ppf : (s + 1) * ppf] = True
                vis[i, self.patch_region_len : self.patch_region_len + (i + 1) * ns] = True
            self._vis_table = vis.to(self.device)

        # Static varlen metadata (B=1): cu_seq rows never change; the two
        # seqused scalars are refreshed per frame by begin_frame(). All are
        # preallocated — creating them per call would H2D-copy during
        # graph capture (illegal).
        self._cu_q = torch.tensor(
            [0, tokens_per_frame],
            dtype=torch.int32,
            device=self.device,
        )
        self._cu_kp = torch.tensor(
            [0, self.patch_region_len],
            dtype=torch.int32,
            device=self.device,
        )
        self._cu_ks = torch.tensor(
            [0, self.special_region_len],
            dtype=torch.int32,
            device=self.device,
        )
        self._seqused_patch = torch.zeros(1, dtype=torch.int32, device=self.device)
        self._seqused_special = torch.zeros(1, dtype=torch.int32, device=self.device)

        if self.spatial_kv_enabled:
            self._write_idx_current = torch.arange(
                ppf, dtype=torch.long, device=self.device
            )

        # Device-side per-frame state, refreshed by begin_frame().
        self._frame_idx = torch.zeros(1, dtype=torch.long, device=self.device)
        self._write_idx_patch = torch.zeros(
            patch_width, dtype=torch.long, device=self.device
        )
        self._write_idx_special = torch.zeros(ns, dtype=torch.long, device=self.device)
        self._mask_row = torch.zeros(
            1,
            1,
            1,
            kv_len,
            dtype=torch.bool,
            device=self.device,
        )

        # Eager-only shadow (never read on the captured hot path).
        self._frame_count = 0

    # ------------------------------------------------------------------ #
    # Per-frame streaming API
    # ------------------------------------------------------------------ #

    def begin_frame(self) -> None:
        """Refresh write indices, valid lengths and the fallback mask row for
        the incoming frame, then advance the frame counter. Pure GPU ops —
        capture-safe."""
        if not _stream_capturing():
            assert self._frame_count < self.window_frames, (
                f"window overflow: frame {self._frame_count} >= W={self.window_frames}"
            )
            self._frame_count += 1

        self._write_idx_patch.copy_(
            self._patch_write_table.index_select(0, self._frame_idx).view(-1)
        )
        self._write_idx_special.copy_(
            self._special_write_table.index_select(0, self._frame_idx).view(-1)
        )
        self._seqused_patch.copy_(
            self._n_patch_table.index_select(0, self._frame_idx)
        )
        self._seqused_special.copy_(
            self._n_special_table.index_select(0, self._frame_idx)
        )
        if self.use_sage_attention:
            self._k_requant_start.copy_(
                self._k_requant_start_table.index_select(0, self._frame_idx)
            )
        if not self.use_flash_lse:
            self._mask_row.copy_(
                self._vis_table.index_select(0, self._frame_idx).view(1, 1, 1, -1)
            )

        self._frame_idx += 1

    def append_frame(self, block_idx: int, k: Tensor, v: Tensor) -> None:
        """Write one frame's K/V into this block's slabs.

        k/v: [tpf, H, D] with RoPE already applied to k. Token order is
        specials first, then patches (stream.py's patch_start_idx
        convention). Token-major slabs: one index_copy along dim 0 per slab,
        no transpose.
        """
        assert not self.use_sage_attention, (
            "sage quantize-on-append lives in the fused qkv-post epilogue; "
            "use_sage_attention requires the fused append path "
            "(append_qkv_fused), or the quant mirrors would go stale"
        )

        ns = self.num_special_tokens
        k_t = k.to(self.dtype)
        v_t = v.to(self.dtype)

        self.kv_special[block_idx, 0].index_copy_(0, self._write_idx_special, k_t[:ns])
        self.kv_special[block_idx, 1].index_copy_(0, self._write_idx_special, v_t[:ns])
        if self.spatial_kv_enabled:
            self.kv_current[block_idx, 0].copy_(k_t[ns:])
            self.kv_current[block_idx, 1].copy_(v_t[ns:])
        else:
            self.kv_patch[block_idx, 0].index_copy_(0, self._write_idx_patch, k_t[ns:])
            self.kv_patch[block_idx, 1].index_copy_(0, self._write_idx_patch, v_t[ns:])

    def commit_frame(self, block_idx: int) -> None:
        """Publish directly sampled current K/V before attention.

        Dense mode already published its cache and is a no-op. A rejected
        trial only restores pointers: the next trial must overwrite this
        same ring slot before any attention reads it.
        """
        if not self.spatial_kv_enabled:
            return

        for component in (0, 1):
            selected = self.kv_current[block_idx, component].index_select(
                0, self._sampled_patch_idx
            )
            self.kv_patch[block_idx, component].index_copy_(
                0, self._write_idx_patch, selected
            )

        if self.use_sage_attention and self._sage_frozen:
            _sage_scatter_v_kernel[
                (self.sampled_patches_per_frame, self.num_heads)
            ](
                self.kv_current[block_idx, 1],
                self._sampled_patch_idx,
                self._write_idx_patch,
                self.vq_patch_recp[block_idx],
                self.vq_patch[block_idx],
                self.patch_pad_len,
                self.num_heads,
                D=self.head_dim,
            )
            self._sage_requant_k(
                block_idx, self._touched_k_blocks, self._k_requant_start
            )

    def set_fused_rope(self, cos: Tensor, sin: Tensor) -> None:
        """Stash this frame's fp32 RoPE rows [tpf, D/2] for
        append_qkv_fused. Refreshed once per frame by the aggregator
        (pre-begin_frame, same device-indexed lookup as the pos3d table)."""
        self._fused_rope = (cos, sin)

    def append_qkv_fused(
        self,
        block_idx: int,
        qkv_out: Tensor,
        q_norm_w: Tensor,
        q_norm_b: Tensor,
        k_norm_w: Tensor,
        k_norm_b: Tensor,
        eps: float,
        num_heads: int,
    ) -> Tensor:
        """Fused qkv-post: qk-norm + 3D RoPE + layout + slab
        append in one Triton kernel, straight from the qkv GEMM output.

        qkv_out: [tpf, 3C] (or [1, tpf, 3C]). Returns q [tpf, H, D] ready
        for compute_attention; k/v land in this block's slabs. RoPE rows
        come from set_fused_rope.

        With use_sage_attention the call additionally maintains the
        quantized mirrors: the fused kernel's OUTPUT_MODE=1 epilogue
        writes fp8 V, and a follow-up _sage_requant_k_kernel launch
        re-quantizes the K scale blocks this frame touched (reading the
        bf16 rows the fused kernel just stored — same stream, ordered).
        Both launches are capture-safe."""
        assert self._fused_rope is not None, (
            "set_fused_rope must run before append_qkv_fused each frame"
        )

        sage = self.use_sage_attention and self._sage_frozen
        if self.use_sage_attention:
            assert self._sage_frozen, (
                "sage append requires an initialized scale burst"
            )

        cos, sin = self._fused_rope
        if self.spatial_kv_enabled:
            patch_k = self.kv_current[block_idx, 0]
            patch_v = self.kv_current[block_idx, 1]
            patch_write_idx = self._write_idx_current
        else:
            patch_k = self.kv_patch[block_idx, 0]
            patch_v = self.kv_patch[block_idx, 1]
            patch_write_idx = self._write_idx_patch

        q = fused_qkv_post(
            qkv_out,
            q_norm_w,
            q_norm_b,
            k_norm_w,
            k_norm_b,
            cos,
            sin,
            self.num_special_tokens,
            self._write_idx_special,
            patch_write_idx,
            self.kv_special[block_idx, 0],
            self.kv_special[block_idx, 1],
            patch_k,
            patch_v,
            eps=eps,
            num_heads=num_heads,
            vq_patch_slab=(
                self.vq_patch[block_idx]
                if sage and not self.spatial_kv_enabled
                else None
            ),
            vq_patch_recp=self.vq_patch_recp[block_idx] if sage else None,
        )

        if sage and not self.spatial_kv_enabled:
            self._sage_requant_k(
                block_idx,
                self._touched_k_blocks,
                self._k_requant_start,
            )

        return q

    def _sage_requant_k(
        self,
        block_idx: int,
        n_blocks: int,
        start: Tensor,
    ) -> None:
        """Launch the K requant kernel over n_blocks scale blocks starting
        at the device scalar ``start`` (see _sage_requant_k_kernel)."""
        _sage_requant_k_kernel[(n_blocks, self.num_heads)](
            self.kv_patch[block_idx, 0],
            self.km_patch[block_idx],
            self.kq_patch[block_idx],
            self.kq_patch_scale[block_idx],
            start,
            self.patch_region_len,
            self.kq_patch_scale.shape[-1],
            self.num_heads,
            D=self.head_dim,
            BLOCK=SAGE_K_SCALE_BLOCK,
        )

    def _flash_varlen(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        cu_k: Tensor,
        seqused_k: Tensor,
    ):
        """One varlen flash call (B=1). q/k/v: packed [tokens, H, D].

        The varlen form is REQUIRED: the dense form of this op silently
        ignores seqused_k on torch 2.5.1 (see module docstring).
        """
        out, lse, *_ = torch.ops.aten._flash_attention_forward(
            q,
            k,
            v,
            self._cu_q,
            cu_k,
            q.shape[0],
            k.shape[0],
            0.0,
            False,
            False,
            scale=None,
            seqused_k=seqused_k,
        )
        return out, lse  # out [tpf, H, D], lse [1, H, tpf]

    def _sage_patch_attention(self, block_idx: int, q_p: Tensor):
        """Patch-arm attention on the sm89 FP8 kernel (steady state only).

        q_p: [tpf, H, D] slab dtype. Returns (out [tpf, H, D], natural-log
        lse [1, H, tpf] fp32) — merge-compatible with the flash specials
        arm. Sequence: q-only per_warp int8 quant (in-graph Triton) ->
        raw kernel over the quantized mirrors (o caller-allocated,
        kernel lse is log2-based) -> /log2(e) + (q @ km) * sm_scale
        smooth_k correction (km frozen per window; stale-km measured
        free). All ops capture-safe.
        """
        tpf = q_p.shape[0]
        H, D = self.num_heads, self.head_dim

        q_i8 = torch.empty_like(q_p, dtype=torch.int8)
        q_s = torch.empty(
            1,
            H,
            self._q_scale_len,
            dtype=torch.float32,
            device=self.device,
        )
        _sage_quant_q_kernel[(self._q_scale_len, H)](
            q_p,
            q_i8,
            q_s,
            tpf,
            self._q_scale_len,
            H,
            D=D,
            WARP=32,
        )
        o = torch.empty(1, tpf, H, D, dtype=q_p.dtype, device=self.device)

        lse = self._sage_kernel(
            q_i8.unsqueeze(0),
            self.kq_patch[block_idx].unsqueeze(0),
            self.vq_patch[block_idx].unsqueeze(0),
            o,
            q_s,
            self.kq_patch_scale[block_idx].unsqueeze(0),
            self.vq_patch_scale[block_idx].unsqueeze(0),
            0,  # NHD
            0,  # non-causal
            2,  # per_warp
            self._sm_scale,
            1,  # lse
        )

        corr = torch.matmul(
            q_p.float().transpose(0, 1).unsqueeze(0),            # [1,H,tpf,D]
            (
                self.km_patch[block_idx].float().unsqueeze(0).unsqueeze(-1)
            ),                                                  # [1,H,D,1]
        ).squeeze(-1)                                            # [1,H,tpf]
        lse_p = lse / 1.44269504 + corr * self._sm_scale
        return o.squeeze(0), lse_p

    def compute_attention(self, block_idx: int, q: Tensor) -> Tensor:
        """Attention over the visible prefixes of both slabs.

        q: [tpf, H, D]  ->  out: [tpf, H, D]

        Flash path (default): two varlen flash calls with per-frame
        ``seqused_k`` (garbage never enters the softmax) + an exact fp32
        LSE merge of the two segments. Constant shapes — capture-safe;
        the valid lengths are device tensors read by the kernel.
        Sage path (use_sage_attention + sage_active): the patch arm runs
        the sm89 FP8 kernel over the quantized mirrors instead of flash
        (q quantized per call, smooth_k LSE correction re-added); the
        specials arm and the merge are unchanged.
        Fallback: masked SDPA over the virtual [patch | specials] concat.
        """
        if self.use_flash_lse:
            q_p = q.to(self.dtype)
            if self.use_sage_attention and self.sage_active:
                out_p, lse_p = self._sage_patch_attention(block_idx, q_p)
            else:
                out_p, lse_p = self._flash_varlen(
                    q_p,
                    self.kv_patch[block_idx, 0],
                    self.kv_patch[block_idx, 1],
                    self._cu_kp,
                    self._seqused_patch,
                )
            out_s, lse_s = self._flash_varlen(
                q_p,
                self.kv_special[block_idx, 0],
                self.kv_special[block_idx, 1],
                self._cu_ks,
                self._seqused_special,
            )

            if self.use_fused_lse_merge:
                # One-pass Triton merge; allocation inside capture is fine
                # (graph-owned, same as the eager chain's intermediates).
                out = torch.empty_like(out_p)
                tpf = out_p.shape[0]
                n_rows = tpf * self.num_heads
                block_r = 8
                grid = ((n_rows + block_r - 1) // block_r,)
                _lse_merge_kernel[grid](
                    out_p,
                    out_s,
                    lse_p,
                    lse_s,
                    out,
                    n_rows,
                    self.num_heads,
                    tpf,
                    D=self.head_dim,
                    BLOCK_R=block_r,
                )
                return out                                     # [tpf, H, D]

            # Blockwise-attention merge, fp32: exact for any logit levels.
            l_p = lse_p.float().squeeze(0).transpose(0, 1).unsqueeze(-1)  # [tpf,H,1]
            l_s = lse_s.float().squeeze(0).transpose(0, 1).unsqueeze(-1)
            m = torch.maximum(l_p, l_s)
            w_p = torch.exp(l_p - m)
            w_s = torch.exp(l_s - m)
            out = (out_p.float() * w_p + out_s.float() * w_s) / (w_p + w_s)
            return out.to(self.dtype)                          # [tpf, H, D]

        q_b = q.to(self.dtype).transpose(0, 1).unsqueeze(0)    # [1, H, tpf, D]
        k_segments = [self.kv_patch[block_idx, 0], self.kv_special[block_idx, 0]]
        v_segments = [self.kv_patch[block_idx, 1], self.kv_special[block_idx, 1]]
        k_b = torch.cat(k_segments, dim=0).transpose(0, 1).unsqueeze(0)
        v_b = torch.cat(v_segments, dim=0).transpose(0, 1).unsqueeze(0)
        out = F.scaled_dot_product_attention(q_b, k_b, v_b, attn_mask=self._mask_row)
        return out.squeeze(0).transpose(0, 1)                  # [tpf, H, D]

    # ------------------------------------------------------------------ #
    # Scale-phase bulk API (eager, once per window)
    # ------------------------------------------------------------------ #

    def append_frames_bulk(self, block_idx: int, k_all: Tensor, v_all: Tensor) -> None:
        """Write n leading frames at once (scale burst at window start).

        k_all/v_all: [n*tpf, H, D], frame-major with specials-first token
        order inside each frame. Sets the frame counter to n (idempotent
        across the per-block loop — every block writes the same n frames).
        Eager-only: the scale burst is never graph-captured.
        """
        n_tok = k_all.shape[0]
        assert n_tok % self.tokens_per_frame == 0
        n = n_tok // self.tokens_per_frame

        # Contiguous slice writes require the ring not to have wrapped, which
        # holds for the leading n frames as long as they fit the patch slab.
        assert n <= self.slab_frames

        ns, ppf = self.num_special_tokens, self.patches_per_frame
        for stream_idx, t in ((0, k_all), (1, v_all)):
            t4 = t.to(self.dtype).view(n, self.tokens_per_frame, self.num_heads, -1)
            sp = t4[:, :ns].reshape(n * ns, self.num_heads, -1)
            pa = t4[:, ns:].reshape(n * ppf, self.num_heads, -1)
            self.kv_patch[block_idx, stream_idx][: n * ppf] = pa
            self.kv_special[block_idx, stream_idx][: n * ns] = sp

        if self.use_sage_attention:
            self._sage_freeze_and_quant_burst(block_idx, n * ppf)

        self._frame_idx.fill_(n)
        self._frame_count = n

    def sage_refresh_stats(self) -> None:
        """Re-freeze km / v_scale from the FULL ring and requantize the
        mirrors — once per window, right after the append that fills the
        ring (the W->S transition), before the first sage frame.

        The burst freeze only saw the 8 scale frames; refreshing on all
        slab_frames of real content costs one eager pass per window
        (amortized < 0.1 ms/frame) and moved the 16:9 s32 E2E gate from
        marginal-fail to in-band (pose 4.08e-3 -> 3.33e-3, depth rel p50
        1.61e-3 -> 1.28e-3; b3_sage_e2e_gate_probe). Runs OUTSIDE the
        CUDA graphs; the stat/mirror buffers are read by pointer at
        replay, so in-place mutation is graph-compatible.
        """
        for b in range(self.num_blocks):
            self._sage_freeze_and_quant_burst(b, self.patch_region_len)

    def _sage_freeze_and_quant_burst(self, block_idx: int, n_rows: int) -> None:
        """Freeze this window's km / v_scale from the leading n_rows and
        fill the quantized mirrors for that prefix. Eager-only. Called at
        the scale burst (n_rows = burst patches) and by
        sage_refresh_stats (n_rows = the whole ring).

        Reads the burst content back from the bf16 patch slab so the
        quantization source is exactly what later appends and the K
        requant kernel see. The frozen km is the mean over burst patch rows,
        v_scale = burst amax * SAGE_V_HEADROOM (x4 restores fresh-scale
        error against post-burst amax overshoot). The trailing partial
        K scale block (n_rows % 64 != 0) is re-quantized by the frame
        append path when the neighbouring frame lands.
        """
        from sageattention import _fused

        pa_k = self.kv_patch[block_idx, 0, :n_rows]  # [L, H, D] slab dtype
        pa_v = self.kv_patch[block_idx, 1, :n_rows]
        H, D = self.num_heads, self.head_dim

        # --- freeze ---
        km = pa_k.mean(dim=0)                                    # [H, D]
        self.km_patch[block_idx].copy_(km)
        amax = pa_v.abs().amax(dim=0).float() * SAGE_V_HEADROOM  # [H, D]
        self.vq_patch_scale[block_idx].copy_(amax / SAGE_V_FP8_MAX)
        self.vq_patch_recp[block_idx].copy_(SAGE_V_FP8_MAX / amax)

        # --- K int8 (per 64-token block scale, km subtracted) ---
        # Same requant kernel as the per-frame appends — ONE production
        # quantizer, so burst blocks and append blocks carry identical
        # rounding (the stock CUDA helper differs by fast-math ties).
        # The prefix tail block may momentarily fold stale rows beyond
        # n_rows into its scale; the first append over that boundary
        # re-quantizes it and sage never reads before steady state.
        n_blk = (n_rows + SAGE_K_SCALE_BLOCK - 1) // SAGE_K_SCALE_BLOCK
        self._k_requant_start.zero_()
        self._sage_requant_k(block_idx, n_blk, self._k_requant_start)

        # --- V fp8 (frozen scale, transposed/permuted layout) ---
        pad64 = (n_rows + 63) // 64 * 64
        v_tp = torch.zeros(1, D, H, pad64, dtype=self.dtype, device=self.device)
        _fused.transpose_pad_permute_cuda(pa_v.unsqueeze(0).contiguous(), v_tp, 0)
        recp = self.vq_patch_recp[block_idx].t().reshape(1, D, H, 1)
        v_f8 = (
            (v_tp.float() * recp)
            .clamp(-SAGE_V_FP8_MAX, SAGE_V_FP8_MAX)
            .to(torch.float8_e4m3fn)
        )
        # Columns of tokens >= n_rows inside the pad64 window hold zeros
        # here; the per-frame append epilogue overwrites exactly those
        # interleaved positions when the next frames land.
        self.vq_patch[block_idx, :, :, :pad64].copy_(v_f8[0])
        self._sage_frozen = True

    # ------------------------------------------------------------------ #
    # Lifecycle / introspection
    # ------------------------------------------------------------------ #

    def reset(self) -> None:
        """Rewind for a new window — counter only, no zeroing.

        Stale slab content is invisible on both paths: the flash path's
        ``seqused_k`` prefixes exclude it inside the kernel, the masked
        fallback hides it behind the visibility mask. The sage mirrors
        need no zeroing either: sage only runs at steady state, when every
        slab row has been rewritten by the current window."""
        self._frame_idx.zero_()
        self._frame_count = 0
        if self.use_sage_attention:
            self._sage_frozen = False

    @property
    def num_frames(self) -> int:
        """Eager-only frame count (shadow; stale under graph replay)."""
        return self._frame_count


class StaticCameraKVCache:
    """Append-only static KV cache for ``CameraCausalHead`` streaming.

    Much simpler than :class:`StaticDenseKVCacheManager` because the camera
    head's dict cache degenerates in production:

      - each frame contributes exactly ONE token per (iteration, block)
        cache entry, so the dict path's eviction guard
        (``kv_cache[k].shape[3] > 1`` in ``CausalAttention``) never fires —
        the cache is append-only over the window, no sliding window, no
        specials stream;
      - the camera head runs fp32 (``_predict_camera`` disables autocast),
        so attention is masked SDPA over the constant-shape slab (the flash
        private op is fp16/bf16-only; at kv_len <= W the mask cost is
        negligible — capturability is the point, not the kernel);
      - no RoPE (``enable_camera_3d_rope=False`` in production builds).

    One slab per (iteration, block) pair: ``slab_idx = it * trunk_depth +
    blk``. Per-frame bookkeeping is a device counter + a mask row refreshed
    by ``begin_frame()`` (pure GPU ops, capture-safe). Garbage slots are
    hidden by the mask, so ``reset()`` only rewinds the counter.

    Calling pattern per stream frame (one token per frame):
        cache.begin_frame()                       # once, before the iter loop
        for it, blk ...:
            cache.append_frame(slab_idx, k, v)    # k/v: [1, H, 1, D]
            out = cache.compute_attention(slab_idx, q)  # [1, H, 1, D]

    Scale-phase burst (eager, once per window): the caller computes the
    bidirectional attention itself and only stores K/V here:
        cache.append_frames_bulk(slab_idx, k, v)  # k/v: [1, H, n, D]
    """

    def __init__(
        self,
        num_slabs: int,
        window_frames: int,
        num_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ):
        assert num_slabs > 0 and window_frames > 0

        self.num_slabs = num_slabs
        self.window_frames = window_frames
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.device = torch.device(device)
        self.dtype = dtype

        W = window_frames
        # [num_slabs, 2(K/V), H, W, D] — one token per frame per slab.
        self.kv = torch.zeros(
            num_slabs,
            2,
            num_heads,
            W,
            head_dim,
            dtype=dtype,
            device=self.device,
        )
        # Row i = frames 0..i visible (current frame appended before attention).
        self._vis_table = torch.tril(
            torch.ones(W, W, dtype=torch.bool)
        ).to(self.device)
        self._frame_idx = torch.zeros(1, dtype=torch.long, device=self.device)
        self._mask_row = torch.zeros(1, 1, 1, W, dtype=torch.bool, device=self.device)
        # Eager-only shadow (never read on the captured hot path).
        self._frame_count = 0

    def begin_frame(self) -> None:
        """Refresh the mask row for the incoming frame, then advance the
        frame counter. Pure GPU ops — capture-safe."""
        if not _stream_capturing():
            assert self._frame_count < self.window_frames, (
                f"window overflow: frame {self._frame_count} >= "
                f"W={self.window_frames}"
            )
            self._frame_count += 1

        self._mask_row.copy_(
            self._vis_table.index_select(0, self._frame_idx).view(1, 1, 1, -1)
        )
        self._frame_idx += 1

    def append_frame(self, slab_idx: int, k: Tensor, v: Tensor) -> None:
        """Write one frame's single-token K/V. k/v: [1, H, 1, D]."""
        idx = self._frame_idx - 1  # begin_frame already advanced the counter
        self.kv[slab_idx, 0].index_copy_(1, idx, k.to(self.dtype).squeeze(0))
        self.kv[slab_idx, 1].index_copy_(1, idx, v.to(self.dtype).squeeze(0))

    def compute_attention(self, slab_idx: int, q: Tensor) -> Tensor:
        """Masked SDPA over the full constant-shape slab.

        q: [1, H, 1, D]  ->  out: [1, H, 1, D]
        """
        return F.scaled_dot_product_attention(
            q,
            self.kv[slab_idx, 0].unsqueeze(0),
            self.kv[slab_idx, 1].unsqueeze(0),
            attn_mask=self._mask_row,
        )

    def append_frames_bulk(self, slab_idx: int, k: Tensor, v: Tensor) -> None:
        """Write the n leading frames at once (scale burst at window start).

        k/v: [1, H, n, D]. Sets the frame counter to n (idempotent across
        the per-slab loop). Eager-only: the scale burst is never captured.
        """
        n = k.shape[2]
        assert n <= self.window_frames

        self.kv[slab_idx, 0][:, :n] = k.to(self.dtype).squeeze(0)
        self.kv[slab_idx, 1][:, :n] = v.to(self.dtype).squeeze(0)

        self._frame_idx.fill_(n)
        self._frame_count = n

    def reset(self) -> None:
        """Rewind for a new window. The mask hides stale slots, so the slab
        content is left in place (no zeroing needed on the masked path)."""
        self._frame_idx.zero_()
        self._frame_count = 0

    @property
    def num_frames(self) -> int:
        """Eager-only frame count (shadow; stale under graph replay)."""
        return self._frame_count
