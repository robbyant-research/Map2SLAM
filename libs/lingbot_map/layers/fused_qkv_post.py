"""
Fused qkv-post kernel for the static-KV streaming hot path.

Replaces the eager chain that runs after the qkv linear GEMM on the
StaticSDPABlock single-frame stream step:

    reshape -> unbind -> q_norm/k_norm (LayerNorm over head_dim) ->
    3D RoPE (interleaved pairs, ``apply_rotary_emb``) ->
    squeeze/permute/contiguous x3 -> append_frame (4x index_copy_)

One Triton kernel, one program per (token, head). Each program loads its
three qkv slices once, does LayerNorm + RoPE in fp32 registers, writes q
out as [tpf, H, D] (ready for ``compute_attention``) and scatters k/v
straight into the manager's token-major slabs through the per-frame
write indices. The intermediate k_nhd/v_nhd tensors and the four
index_copy_ launches disappear.

The wrapper launches the kernel twice per call — once over the specials
segment, once over the patches segment — because the two segments land
in different slab tensors and Triton (3.1) cannot branch a store between
two pointer bases inside one program. The specials grid is tiny (ns*H
programs) and both launches record into CUDA graphs, so the extra launch
is noise.

Numerics contract:
  - v path is a pure layout move + dtype cast — bitwise-equal to eager;
  - q/k do fp32 math where eager does bf16 module math, so parity is the
    in-band criterion vs an fp64 reference (fused_lse_merge precedent):
    |fused - ref64| <= |eager - ref64| within tolerance.

RoPE convention (must match ``apply_rotary_emb``): interleaved pairs —
even/odd feature indices (2i, 2i+1) rotate with cos/sin row element i.
The cos/sin inputs are fp32 real tables derived once from the complex
pos3d table (``_get_static_pos3d_cossin_tables``); the complex ops that
torchinductor cannot codegen never touch the hot path.

``OUTPUT_MODE`` selects the quantize-on-append epilogue:

  0  write k/v in slab dtype only;
  1  additionally quantize V to fp8 into the sage kernel's
     transposed/permuted slab ([head_dim, H, padded_len]; token t lands
     at column (t//16)*16 + inv_perm(t%16)) using the window-frozen
     per-channel reciprocal. The bf16 stores REMAIN (the bf16 slab is
     authoritative: warm-up flash and the K boundary requant read it).
     K int8 is NOT produced here — its per-64-token-block scale is a
     cross-token statistic a per-(token, head) program cannot compute;
     the manager launches _sage_requant_k_kernel (static_kv_cache.py)
     right after this kernel instead.

Capture safety: all inputs are device tensors, no host syncs, no
dynamic shapes — the launches record into CUDA graphs like any other
kernel on the current stream.
"""

import torch

try:
    import triton
    import triton.language as tl
    _TRITON_AVAILABLE = True
except ImportError:
    _TRITON_AVAILABLE = False


if _TRITON_AVAILABLE:

    @triton.jit
    def _f32_to_e4m3_rn(x):
        """Single-rounding fp32 -> e4m3 (round-nearest, saturate-finite).

        Triton 3.1's own fp8 cast lowers to cvt.rz.f16.f32 + f16->e4m3 on
        sm89 — a double rounding with a round-toward-zero intermediate.
        This helper issues the direct PTX conversion instead (the same
        instruction sage's CUDA quant kernels use), so append-time codes
        match the burst quantizer (torch cast) and the stock helpers
        bitwise. The x2 form converts a pair; feeding x twice and keeping
        the low byte does one value per lane.
        """
        packed = tl.inline_asm_elementwise(
            "cvt.rn.satfinite.e4m3x2.f32 $0, $1, $1;",
            "=h,f", [x], dtype=tl.int16, is_pure=True, pack=1,
        )
        return (packed & 255).to(tl.int8)

    @triton.jit
    def _fused_qkv_post_kernel(
        qkv_ptr,                     # [N, 3C] qkv linear output
        q_w_ptr, q_b_ptr,            # q_norm affine [D]
        k_w_ptr, k_b_ptr,            # k_norm affine [D]
        cos_ptr, sin_ptr,            # [N, D//2] fp32
        q_out_ptr,                   # [N, H, D]
        k_slab_ptr, v_slab_ptr,      # this segment's slab [cap, H, D]
        widx_ptr,                    # [n_seg] int64 destination rows
        vq_ptr,                      # fp8 V slab [D, H, pad_len] (mode 1)
        vrecp_ptr,                   # frozen fp32 recp [H, D] (mode 1)
        vq_pad_len,                  # fp8 slab column count (mode 1)
        token_offset,                # segment start within the frame's tokens
        eps,
        C: tl.constexpr,             # embed dim = H * D
        H: tl.constexpr,
        D: tl.constexpr,
        OUTPUT_MODE: tl.constexpr,
    ):
        tl.static_assert(OUTPUT_MODE == 0 or OUTPUT_MODE == 1)
        t_local = tl.program_id(0)
        h = tl.program_id(1)
        t = (t_local + token_offset).to(tl.int64)
        D2: tl.constexpr = D // 2
        i = tl.arange(0, D2)

        # Even/odd interleaved loads: pair p = features (2p, 2p+1),
        # matching apply_rotary_emb's x[..., 0::2] / x[..., 1::2].
        row = qkv_ptr + t * (3 * C)
        q_e = tl.load(row + h * D + 2 * i).to(tl.float32)
        q_o = tl.load(row + h * D + 2 * i + 1).to(tl.float32)
        k_e = tl.load(row + C + h * D + 2 * i).to(tl.float32)
        k_o = tl.load(row + C + h * D + 2 * i + 1).to(tl.float32)
        v_e = tl.load(row + 2 * C + h * D + 2 * i)
        v_o = tl.load(row + 2 * C + h * D + 2 * i + 1)

        # LayerNorm over the full head vector (stats across both halves).
        q_mean = (tl.sum(q_e, axis=0) + tl.sum(q_o, axis=0)) / D
        q_ce = q_e - q_mean
        q_co = q_o - q_mean
        q_var = (tl.sum(q_ce * q_ce, axis=0) + tl.sum(q_co * q_co, axis=0)) / D
        q_rstd = 1.0 / tl.sqrt(q_var + eps)
        q_e = (
            q_ce * q_rstd * tl.load(q_w_ptr + 2 * i).to(tl.float32)
            + tl.load(q_b_ptr + 2 * i).to(tl.float32)
        )
        q_o = (
            q_co * q_rstd * tl.load(q_w_ptr + 2 * i + 1).to(tl.float32)
            + tl.load(q_b_ptr + 2 * i + 1).to(tl.float32)
        )

        k_mean = (tl.sum(k_e, axis=0) + tl.sum(k_o, axis=0)) / D
        k_ce = k_e - k_mean
        k_co = k_o - k_mean
        k_var = (tl.sum(k_ce * k_ce, axis=0) + tl.sum(k_co * k_co, axis=0)) / D
        k_rstd = 1.0 / tl.sqrt(k_var + eps)
        k_e = (
            k_ce * k_rstd * tl.load(k_w_ptr + 2 * i).to(tl.float32)
            + tl.load(k_b_ptr + 2 * i).to(tl.float32)
        )
        k_o = (
            k_co * k_rstd * tl.load(k_w_ptr + 2 * i + 1).to(tl.float32)
            + tl.load(k_b_ptr + 2 * i + 1).to(tl.float32)
        )

        # 3D RoPE: (e + i*o) * (cos + i*sin), all heads share the token row.
        cs = tl.load(cos_ptr + t * D2 + i)
        sn = tl.load(sin_ptr + t * D2 + i)
        q_re = q_e * cs - q_o * sn
        q_ro = q_e * sn + q_o * cs
        k_re = k_e * cs - k_o * sn
        k_ro = k_e * sn + k_o * cs

        out_ty = q_out_ptr.dtype.element_ty
        q_base = q_out_ptr + (t * H + h) * D
        tl.store(q_base + 2 * i, q_re.to(out_ty))
        tl.store(q_base + 2 * i + 1, q_ro.to(out_ty))

        # Scatter k/v to this segment's destination slab row.
        dest = tl.load(widx_ptr + t_local).to(tl.int64)
        slab_ty = k_slab_ptr.dtype.element_ty
        k_base = k_slab_ptr + (dest * H + h) * D
        v_base = v_slab_ptr + (dest * H + h) * D
        tl.store(k_base + 2 * i, k_re.to(slab_ty))
        tl.store(k_base + 2 * i + 1, k_ro.to(slab_ty))
        tl.store(v_base + 2 * i, v_e.to(slab_ty))
        tl.store(v_base + 2 * i + 1, v_o.to(slab_ty))

        if OUTPUT_MODE == 1:
            # V fp8 quantize-on-append epilogue: frozen per-channel recp,
            # clamp to the e4m3 range (post-burst overshoot clips — the
            # headroom-widened scale makes that rare), store into the
            # transposed/permuted sage layout. Column = destination row
            # through the inverse of the 16-element seq permute
            # [0,1,8,9,2,3,10,11,4,5,12,13,6,7,14,15].
            r = dest % 16
            p = r // 2
            col = (dest // 16) * 16 + ((p % 4) * 2 + p // 4) * 2 + (r % 2)
            recp_e = tl.load(vrecp_ptr + h * D + 2 * i)
            recp_o = tl.load(vrecp_ptr + h * D + 2 * i + 1)
            fp8 = vq_ptr.dtype.element_ty
            v_qe = _f32_to_e4m3_rn(
                tl.minimum(tl.maximum(v_e.to(tl.float32) * recp_e, -448.0), 448.0)
            )
            v_qo = _f32_to_e4m3_rn(
                tl.minimum(tl.maximum(v_o.to(tl.float32) * recp_o, -448.0), 448.0)
            )
            # (channel*H + h) * pad_len stays < 2^31; adding the int64
            # col promotes the whole address expression.
            tl.store(
                vq_ptr + ((2 * i) * H + h) * vq_pad_len + col,
                v_qe.to(fp8, bitcast=True),
            )
            tl.store(
                vq_ptr + ((2 * i + 1) * H + h) * vq_pad_len + col,
                v_qo.to(fp8, bitcast=True),
            )


def fused_qkv_post(
    qkv_out: torch.Tensor,
    q_norm_weight: torch.Tensor,
    q_norm_bias: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_special: int,
    write_idx_special: torch.Tensor,
    write_idx_patch: torch.Tensor,
    k_special_slab: torch.Tensor,
    v_special_slab: torch.Tensor,
    k_patch_slab: torch.Tensor,
    v_patch_slab: torch.Tensor,
    eps: float,
    num_heads: int,
    vq_patch_slab: torch.Tensor = None,
    vq_patch_recp: torch.Tensor = None,
) -> torch.Tensor:
    """Fused qkv-post: returns q [N, H, D]; k/v land in the slabs in-place.

    Args:
        qkv_out: [N, 3C] (or [1, N, 3C]) qkv linear output, contiguous.
        q/k_norm_weight/bias: LayerNorm(head_dim) affine params.
        cos, sin: [N, D//2] fp32 per-token RoPE tables (interleaved pairing).
        num_special: leading token count routed to the specials slab.
        write_idx_special/patch: int64 destination rows for this frame.
        *_slab: token-major [capacity, H, D] slab views for one block.
        eps: the module's LayerNorm eps.
        num_heads: H.
        vq_patch_slab/vq_patch_recp: sage fp8 V mirror [D, H, pad_len] and
            frozen per-channel reciprocal [H, D]. When given, the patches
            launch runs the OUTPUT_MODE=1 quantize-on-append epilogue
            (specials are never quantized).
    """
    if not _TRITON_AVAILABLE:
        raise RuntimeError("fused_qkv_post requires triton")
    if qkv_out.dim() == 3:
        qkv_out = qkv_out.squeeze(0)

    N, C3 = qkv_out.shape
    C = C3 // 3
    D = C // num_heads
    q_out = torch.empty(
        (N, num_heads, D), dtype=qkv_out.dtype, device=qkv_out.device,
    )
    common = (
        qkv_out, q_norm_weight, q_norm_bias, k_norm_weight, k_norm_bias,
        cos, sin, q_out,
    )

    if vq_patch_slab is None:
        # Unused in mode 0; any tensors keep the signature uniform.
        patch_mode, vq, vrecp, pad_len = 0, q_out, q_out, 0
    else:
        patch_mode, vq, vrecp = 1, vq_patch_slab, vq_patch_recp
        pad_len = vq_patch_slab.shape[-1]

    _fused_qkv_post_kernel[(num_special, num_heads)](
        *common, k_special_slab, v_special_slab, write_idx_special,
        q_out, q_out, 0, 0, eps,
        C=C, H=num_heads, D=D, OUTPUT_MODE=0, num_warps=1,
    )
    _fused_qkv_post_kernel[(N - num_special, num_heads)](
        *common, k_patch_slab, v_patch_slab, write_idx_patch,
        vq, vrecp, pad_len, num_special, eps,
        C=C, H=num_heads, D=D, OUTPUT_MODE=patch_mode, num_warps=1,
    )

    return q_out
