"""Inference-only rotary kernels with the eager path's intermediate rounding.

Only elementwise work and layout are fused. Each product is rounded to the
input dtype before addition/subtraction, and FP contraction is disabled so
BF16 inference keeps the original RoPE values. Reductions and attention stay
in PyTorch. Compilation uses the tensor expression so Inductor can fuse it
with surrounding operations; CPU and autograd retain the eager implementation.
"""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def supports_fused_rope(tokens):
    return (
        triton is not None
        and tokens.is_cuda
        and not torch.compiler.is_compiling()
        and not torch.is_grad_enabled()
        and tokens.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and tokens.ndim == 4
        and tokens.numel() > 0
        and tokens.shape[-1] % 4 == 0
    )


if triton is not None:

    @triton.jit
    def _rotary_2d_kernel(
        tokens, positions, cos, sin, output,
        token_count: tl.constexpr,
        heads: tl.constexpr,
        dim: tl.constexpr,
        stride_batch: tl.constexpr,
        stride_head: tl.constexpr,
        stride_token: tl.constexpr,
        stride_dim: tl.constexpr,
        position_batch: tl.constexpr,
        position_token: tl.constexpr,
        position_axis: tl.constexpr,
        head_block: tl.constexpr,
        dim_block: tl.constexpr,
    ):
        token = tl.program_id(1) % token_count
        batch = tl.program_id(1) // token_count
        head = tl.program_id(0) * head_block + tl.arange(0, head_block)[:, None]
        feature = tl.arange(0, dim_block)[None, :]
        valid = (head < heads) & (feature < dim)

        # Read and validate the two positions once per token, then share
        # their frequency rows across heads and features.
        position_base = positions + batch * position_batch + token * position_token
        vertical = tl.load(position_base)
        horizontal = tl.load(position_base + position_axis)
        tl.device_assert(
            (vertical >= 0) & (vertical < token_count)
            & (horizontal >= 0) & (horizontal < token_count),
            "rotary position outside frequency table",
        )
        half: tl.constexpr = dim // 2
        quarter: tl.constexpr = dim // 4
        local_feature = feature % half
        partner = tl.where(
            local_feature < quarter, feature + quarter, feature - quarter
        )
        position = tl.where(feature < half, vertical, horizontal)
        table_index = position * half + local_feature
        cos_value = tl.load(
            cos + table_index, feature < dim, other=0
        ).to(tl.float32)
        sin_value = tl.load(
            sin + table_index, feature < dim, other=0
        ).to(tl.float32)

        base = batch * stride_batch + head * stride_head + token * stride_token
        value = tl.load(
            tokens + base + feature * stride_dim, valid, other=0
        ).to(tl.float32)
        rotated = tl.load(
            tokens + base + partner * stride_dim, valid, other=0
        ).to(tl.float32)
        rotated = tl.where(local_feature < quarter, -rotated, rotated)

        first = (value * cos_value).to(output.dtype.element_ty).to(tl.float32)
        second = (rotated * sin_value).to(output.dtype.element_ty).to(tl.float32)
        destination = ((batch * heads + head) * token_count + token) * dim + feature
        tl.store(output + destination, first + second, valid)

    @triton.jit
    def _rotary_3d_kernel(
        tokens, frequencies, output,
        token_count: tl.constexpr,
        heads: tl.constexpr,
        dim: tl.constexpr,
        stride_batch: tl.constexpr,
        stride_head: tl.constexpr,
        stride_token: tl.constexpr,
        stride_dim: tl.constexpr,
        frequency_token: tl.constexpr,
        frequency_dim: tl.constexpr,
        total: tl.constexpr,
        block: tl.constexpr,
    ):
        index = tl.program_id(0) * block + tl.arange(0, block)
        valid = index < total
        feature = index % dim
        token = index // dim % token_count
        head = index // (dim * token_count) % heads
        batch = index // (dim * token_count * heads)

        base = batch * stride_batch + head * stride_head + token * stride_token
        pair = feature // 2 * 2
        first = tl.load(
            tokens + base + pair * stride_dim, valid, other=0
        ).to(tl.float32)
        second = tl.load(
            tokens + base + (pair + 1) * stride_dim, valid, other=0
        ).to(tl.float32)
        frequency = token * frequency_token + feature // 2 * frequency_dim
        cos_value = tl.load(frequencies + frequency, valid, other=0)
        sin_value = tl.load(frequencies + frequency + 1, valid, other=0)
        cos_value = cos_value.to(output.dtype.element_ty).to(tl.float32)
        sin_value = sin_value.to(output.dtype.element_ty).to(tl.float32)

        even = feature % 2 == 0
        first_product = first * tl.where(even, cos_value, sin_value)
        second_product = second * tl.where(even, sin_value, cos_value)
        first_product = first_product.to(output.dtype.element_ty).to(tl.float32)
        second_product = second_product.to(output.dtype.element_ty).to(tl.float32)
        result = tl.where(
            even, first_product - second_product, first_product + second_product
        )
        tl.store(output + index, result, valid)


def rotary_2d(tokens, positions, cos, sin):
    output = torch.empty(tokens.shape, device=tokens.device, dtype=tokens.dtype)
    head_block = min(16, triton.next_power_of_2(tokens.shape[1]))
    grid = (
        triton.cdiv(tokens.shape[1], head_block),
        tokens.shape[0] * tokens.shape[2],
    )

    _rotary_2d_kernel[grid](
        tokens, positions, cos, sin, output,
        tokens.shape[2], tokens.shape[1], tokens.shape[3],
        *tokens.stride(), *positions.stride(),
        head_block, triton.next_power_of_2(tokens.shape[3]),
        enable_fp_fusion=False,
        debug=True,
    )

    return output


def rotary_3d(tokens, frequencies):
    output = torch.empty(tokens.shape, device=tokens.device, dtype=tokens.dtype)
    real_frequencies = torch.view_as_real(frequencies)
    block = 512

    _rotary_3d_kernel[(triton.cdiv(tokens.numel(), block),)](
        tokens, real_frequencies, output,
        tokens.shape[2], tokens.shape[1], tokens.shape[3],
        *tokens.stride(), real_frequencies.stride(2), real_frequencies.stride(3),
        tokens.numel(), block,
        enable_fp_fusion=False,
    )

    return output
