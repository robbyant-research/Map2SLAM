"""CUDA FP32 Dense normal, cost and depth backsolve kernels."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


NORMAL_BLOCK_SIZE = 128
DEFAULT_NORMAL_WORKSPACE_BYTES = 2 * 1024**3


def estimate_normal_workspace_bytes(b, m, nt, nb, block=NORMAL_BLOCK_SIZE) -> int:
    """Peak bytes of FP32 tile buffers, excluding reduced outputs and resident factors."""
    edge = m * 16 * 16
    cross_and_depth = (nb * 16 + 2) * block
    schur = nb * nb * 16 * 16 + 2 * nb * 16 + 2
    return 4 * b * nt * max(edge, cross_and_depth + schur)


def plan_normal_chunks(
    b, m, nt, nb, max_workspace_bytes=DEFAULT_NORMAL_WORKSPACE_BYTES, block=NORMAL_BLOCK_SIZE,
) -> tuple[int, int]:
    """Keep whole rasters together whenever one anchor fits the workspace."""
    if max_workspace_bytes is None:
        return b, nt
    if max_workspace_bytes <= 0:
        raise ValueError('max_workspace_bytes must be positive')

    tile_bytes = estimate_normal_workspace_bytes(1, m, 1, nb, block)
    capacity = max_workspace_bytes // tile_bytes
    if capacity < 1:
        raise ValueError(f'one normal tile requires at least {tile_bytes} workspace bytes')
    if capacity >= nt:
        return min(b, capacity // nt), nt
    return 1, capacity


@triton.jit
def _jacobian(
    col,
    slot,
    K: tl.constexpr,
    x,
    y,
    z,
    qx,
    qy,
    qz,
    inv,
    a0,
    a1,
    a2,
    a3,
    a4,
    a5,
    a6,
    a7,
    a8,
    r0,
    r1,
    r2,
    r3,
    r4,
    r5,
    r6,
    r7,
    r8,
):
    c = col[:, None]
    v0 = tl.where(c == 0, a0, tl.where(c == 1, a1, tl.where(c == 2, a2, 0.)))
    v1 = tl.where(c == 0, a3, tl.where(c == 1, a4, tl.where(c == 2, a5, 0.)))
    v2 = tl.where(c == 0, a6, tl.where(c == 1, a7, tl.where(c == 2, a8, 0.)))

    v0 += tl.where(
        c == 3,
        -r1 * z + r2 * y,
        tl.where(c == 4, r0 * z - r2 * x, tl.where(c == 5, -r0 * y + r1 * x, 0.)),
    )
    v1 += tl.where(
        c == 3,
        -r4 * z + r5 * y,
        tl.where(c == 4, r3 * z - r5 * x, tl.where(c == 5, -r3 * y + r4 * x, 0.)),
    )
    v2 += tl.where(
        c == 3,
        -r7 * z + r8 * y,
        tl.where(c == 4, r6 * z - r8 * x, tl.where(c == 5, -r6 * y + r7 * x, 0.)),
    )

    w = c - 7 * (slot + 1)
    v0 += tl.where(w == 0, -a0, tl.where(w == 1, -a1, tl.where(w == 2, -a2, 0.)))
    v1 += tl.where(w == 0, -a3, tl.where(w == 1, -a4, tl.where(w == 2, -a5, 0.)))
    v2 += tl.where(w == 0, -a6, tl.where(w == 1, -a7, tl.where(w == 2, -a8, 0.)))

    v0 += tl.where(w == 4, -qz, tl.where(w == 5, qy, tl.where(w == 6, -qx, 0.)))
    v1 += tl.where(w == 3, qz, tl.where(w == 5, -qx, tl.where(w == 6, -qy, 0.)))
    v2 += tl.where(w == 3, -qy, tl.where(w == 4, qx, tl.where(w == 6, -qz, 0.)))

    v0 += tl.where(c == K - 2, -r0 * x, tl.where(c == K - 1, -r1 * y, 0.))
    v1 += tl.where(c == K - 2, -r3 * x, tl.where(c == K - 1, -r4 * y, 0.))
    v2 += tl.where(c == K - 2, -r6 * x, tl.where(c == K - 1, -r7 * y, 0.))

    return v0 * inv, v1 * inv, v2 * inv


@triton.jit
def _jacobian_dot(
    col,
    slot,
    K: tl.constexpr,
    x,
    y,
    z,
    qx,
    qy,
    qz,
    inv,
    a0,
    a1,
    a2,
    a3,
    a4,
    a5,
    a6,
    a7,
    a8,
    r0,
    r1,
    r2,
    r3,
    r4,
    r5,
    r6,
    r7,
    r8,
    vx,
    vy,
    vz,
):
    # Contract each 3D derivative before expanding the variable columns.
    t0 = a0 * vx + a3 * vy + a6 * vz
    t1 = a1 * vx + a4 * vy + a7 * vz
    t2 = a2 * vx + a5 * vy + a8 * vz

    d0 = r0 * vx + r3 * vy + r6 * vz
    d1 = r1 * vx + r4 * vy + r7 * vz
    d2 = r2 * vx + r5 * vy + r8 * vz

    c = col[:, None]
    value = tl.where(c == 0, t0, tl.where(c == 1, t1, tl.where(c == 2, t2, 0.)))
    value += tl.where(
        c == 3,
        -z * d1 + y * d2,
        tl.where(c == 4, z * d0 - x * d2, tl.where(c == 5, -y * d0 + x * d1, 0.)),
    )

    w = c - 7 * (slot + 1)
    value += tl.where(w == 0, -t0, tl.where(w == 1, -t1, tl.where(w == 2, -t2, 0.)))
    value += tl.where(w == 3, qz * vy - qy * vz, tl.where(
        w == 4,
        -qz * vx + qx * vz,
        tl.where(w == 5, qy * vx - qx * vy, tl.where(w == 6, -qx * vx - qy * vy - qz * vz, 0.)),
    ))

    value += tl.where(c == K - 2, -x * d0, tl.where(c == K - 1, -y * d1, 0.))

    return value * inv


@triton.jit
def _geometry(
    T,
    Points,
    Lengths,
    Weights,
    row,
    table,
    pixel,
    P: tl.constexpr,
    COMPACT: tl.constexpr,
    WIDTH: tl.constexpr,
    x,
    y,
    z,
    RANGE_SIGMA: tl.constexpr,
    HUBER_DELTA: tl.constexpr,
):
    a0 = tl.load(T + table)
    a1 = tl.load(T + table + 1)
    a2 = tl.load(T + table + 2)
    a3 = tl.load(T + table + 3)
    a4 = tl.load(T + table + 4)
    a5 = tl.load(T + table + 5)
    a6 = tl.load(T + table + 6)
    a7 = tl.load(T + table + 7)
    a8 = tl.load(T + table + 8)

    r0 = tl.load(T + table + 9)
    r1 = tl.load(T + table + 10)
    r2 = tl.load(T + table + 11)
    r3 = tl.load(T + table + 12)
    r4 = tl.load(T + table + 13)
    r5 = tl.load(T + table + 14)
    r6 = tl.load(T + table + 15)
    r7 = tl.load(T + table + 16)
    r8 = tl.load(T + table + 17)

    dx = r0 * x + r1 * y + r2 * z
    dy = r3 * x + r4 * y + r5 * z
    dz = r6 * x + r7 * y + r8 * z
    qx = dx + tl.load(T + table + 18)
    qy = dy + tl.load(T + table + 19)
    qz = dz + tl.load(T + table + 20)

    base = row * P + pixel
    weight = tl.load(Weights + base, pixel < P, other=0.)
    if COMPACT:
        px = (pixel % WIDTH).to(tl.float32)
        py = (pixel // WIDTH).to(tl.float32)
        camera = row * 21
        k0 = tl.load(Lengths + camera)
        k1 = tl.load(Lengths + camera + 1)
        k2 = tl.load(Lengths + camera + 2)
        k3 = tl.load(Lengths + camera + 3)
        k4 = tl.load(Lengths + camera + 4)
        k5 = tl.load(Lengths + camera + 5)
        k6 = tl.load(Lengths + camera + 6)
        k7 = tl.load(Lengths + camera + 7)
        k8 = tl.load(Lengths + camera + 8)

        predicted = tl.load(Points + base, pixel < P, other=1.)
        cx = (k0 * px + k1 * py + k2) * predicted
        cy = (k3 * px + k4 * py + k5) * predicted
        cz = (k6 * px + k7 * py + k8) * predicted

        length = tl.sqrt(cx * cx + cy * cy + cz * cz)

        p0 = (
            tl.load(Lengths + camera + 9) * cx
            + tl.load(Lengths + camera + 10) * cy
            + tl.load(Lengths + camera + 11) * cz
            + tl.load(Lengths + camera + 18)
        )
        p1 = (
            tl.load(Lengths + camera + 12) * cx
            + tl.load(Lengths + camera + 13) * cy
            + tl.load(Lengths + camera + 14) * cz
            + tl.load(Lengths + camera + 19)
        )
        p2 = (
            tl.load(Lengths + camera + 15) * cx
            + tl.load(Lengths + camera + 16) * cy
            + tl.load(Lengths + camera + 17) * cz
            + tl.load(Lengths + camera + 20)
        )
        length = tl.where(weight > 0, length, 1.)
    else:
        length = tl.load(Lengths + base, pixel < P, other=1.)
        p0 = tl.load(Points + 3 * base, pixel < P, other=0.)
        p1 = tl.load(Points + 3 * base + 1, pixel < P, other=0.)
        p2 = tl.load(Points + 3 * base + 2, pixel < P, other=0.)

    inv = 1. / (RANGE_SIGMA * length)
    rx = tl.where(weight > 0, (qx - p0) * inv, 0.)
    ry = tl.where(weight > 0, (qy - p1) * inv, 0.)
    rz = tl.where(weight > 0, (qz - p2) * inv, 0.)

    norm = tl.sqrt(rx * rx + ry * ry + rz * rz)
    loss = weight * tl.where(
        norm <= HUBER_DELTA,
        .5 * norm * norm,
        HUBER_DELTA * (norm - .5 * HUBER_DELTA),
    )

    weight *= tl.minimum(1., HUBER_DELTA / tl.maximum(norm, 1.e-20))

    return (
        a0, a1, a2, a3, a4, a5, a6, a7, a8,
        r0, r1, r2, r3, r4, r5, r6, r7, r8,
        qx, qy, qz, inv,
        rx, ry, rz, weight, loss,
        dx * inv, dy * inv, dz * inv,
    )


@triton.jit
def _cross_terms(
    T,
    Points,
    Lengths,
    Weights,
    Rays,
    Depth,
    Ids,
    Rows,
    Cross,
    HDepth,
    GDepth,
    G,
    Cost,
    Scaled,
    P: tl.constexpr,
    M: tl.constexpr,
    NT: tl.constexpr,
    K: tl.constexpr,
    NB: tl.constexpr,
    B: tl.constexpr,
    RAY_STRIDE: tl.constexpr,
    COMPACT: tl.constexpr,
    WIDTH: tl.constexpr,
    tile_start=0,
    RANGE_SIGMA: tl.constexpr=.1,
    HUBER_DELTA: tl.constexpr=1.5,
):
    tile = tl.program_id(0).to(tl.int64)
    batch = tl.program_id(1).to(tl.int64)
    block = tl.program_id(2).to(tl.int64)

    pixel = (tile_start + tile) * B + tl.arange(0, B)
    i = tl.load(Ids + batch).to(tl.int64)
    depth = tl.exp(tl.load(Depth + i * P + pixel, pixel < P, other=0.))
    rayx = tl.load(Rays + i * RAY_STRIDE + 3 * pixel, pixel < P, other=0.)
    rayy = tl.load(Rays + i * RAY_STRIDE + 3 * pixel + 1, pixel < P, other=0.)
    rayz = tl.load(Rays + i * RAY_STRIDE + 3 * pixel + 2, pixel < P, other=0.)
    x = depth * rayx
    y = depth * rayy
    z = depth * rayz

    lc = block * 16 + tl.arange(0, 16)
    gl = tl.full((16,), 0., tl.float32)
    cross_l = tl.full((16, B), 0., tl.float32)

    hd = tl.full((B,), 0., tl.float32)
    gd = tl.full((B,), 0., tl.float32)
    cost = tl.full((B,), 0., tl.float32)

    for slot in range(M):
        row = tl.load(Rows + batch * M + slot).to(tl.int64)
        (a0, a1, a2, a3, a4, a5, a6, a7, a8, r0, r1, r2, r3, r4, r5, r6, r7, r8,
         qx, qy, qz, inv, rx, ry, rz, w, loss, dx, dy, dz) = _geometry(
            T, Points, Lengths, Weights, row, (batch * M + slot) * 21, pixel, P, COMPACT,
            WIDTH, x, y, z, RANGE_SIGMA, HUBER_DELTA,
        )

        gradient = _jacobian_dot(
            lc, slot, K, x, y, z, qx, qy, qz, inv, a0, a1, a2, a3, a4, a5, a6, a7, a8,
            r0, r1, r2, r3, r4, r5, r6, r7, r8, rx, ry, rz,
        )

        # The shared log-depth Jacobian is depth times the metric-depth
        # Jacobian. Its common depth factor cancels from Schur elimination;
        # removing it avoids FP32 underflow for nearly collapsed pixels.
        mx = (r0 * rayx + r1 * rayy + r2 * rayz) * inv
        my = (r3 * rayx + r4 * rayy + r5 * rayz) * inv
        mz = (r6 * rayx + r7 * rayy + r8 * rayz) * inv
        dl = _jacobian_dot(
            lc, slot, K, x, y, z, qx, qy, qz, inv, a0, a1, a2, a3, a4, a5, a6, a7, a8,
            r0, r1, r2, r3, r4, r5, r6, r7, r8, mx, my, mz,
        )

        gl += tl.sum(gradient * w, 1)
        cross_l += dl * w
        hd += (mx * mx + my * my + mz * mz) * w
        gd += (rx * mx + ry * my + rz * mz) * w
        cost += loss

    cross_offset = (
        (((batch * NT + tile) * NB + block) * 16 + tl.arange(0, 16)[:, None]) * B
        + tl.arange(0, B)[None, :]
    )
    tl.store(Cross + cross_offset, cross_l)

    gradient_offset = ((batch * NT + tile) * NB + block) * 16 + tl.arange(0, 16)
    tl.store(G + gradient_offset, gl)

    if block == 0:
        depth_offset = (batch * NT + tile) * B + tl.arange(0, B)
        tl.store(HDepth + depth_offset, hd)
        tl.store(GDepth + depth_offset, gd)
        tl.store(Cost + batch * NT + tile, tl.sum(cost, 0))
        tl.store(
            Scaled + batch * NT + tile,
            tl.max(tl.abs(gd) / tl.maximum(tl.sqrt(hd), 1.e-15), 0),
        )


@triton.jit
def _schur_pairs(
    Cross,
    HDepth,
    GDepth,
    C,
    Correction,
    NT: tl.constexpr,
    NB: tl.constexpr,
    B: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    batch = tl.program_id(1).to(tl.int64)
    pair = tl.program_id(2).to(tl.int64)
    left = ((tl.sqrt((8 * pair + 1).to(tl.float32)) - 1) * .5).to(tl.int64)
    right = pair - left * (left + 1) // 2

    pixel = tl.arange(0, B)
    left_offset = (
        (((batch * NT + tile) * NB + left) * 16 + tl.arange(0, 16)[:, None]) * B
        + pixel[None, :]
    )
    right_offset = (
        (((batch * NT + tile) * NB + right) * 16 + tl.arange(0, 16)[:, None]) * B
        + pixel[None, :]
    )
    cross_l = tl.load(Cross + left_offset)
    cross_r = tl.load(Cross + right_offset)

    depth_offset = (batch * NT + tile) * B + pixel
    hd = tl.load(HDepth + depth_offset)
    gd = tl.load(GDepth + depth_offset)

    inverse = tl.where(hd > 0, 1. / hd, 0.)
    c = tl.dot(cross_l, tl.trans(cross_r * inverse), input_precision='ieee')
    correction = tl.sum(cross_l * (gd * inverse), 1)

    block = ((batch * NT + tile) * NB * NB + left * NB + right) * 256
    offsets = tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :]
    tl.store(C + block + offsets, c)
    if left != right:
        other = ((batch * NT + tile) * NB * NB + right * NB + left) * 256
        tl.store(C + other + offsets, tl.trans(c))

    if right == 0:
        offset = ((batch * NT + tile) * NB + left) * 16 + tl.arange(0, 16)
        tl.store(Correction + offset, correction)


@triton.jit
def _edge_hessian(
    T,
    Points,
    Lengths,
    Weights,
    Rays,
    Depth,
    Ids,
    Rows,
    H,
    P: tl.constexpr,
    M: tl.constexpr,
    NT: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    RAY_STRIDE: tl.constexpr,
    COMPACT: tl.constexpr,
    WIDTH: tl.constexpr,
    tile_start=0,
    RANGE_SIGMA: tl.constexpr=.1,
    HUBER_DELTA: tl.constexpr=1.5,
):
    tile = tl.program_id(0).to(tl.int64)
    batch = tl.program_id(1).to(tl.int64)
    slot = tl.program_id(2).to(tl.int64)

    pixel = (tile_start + tile) * B + tl.arange(0, B)
    i = tl.load(Ids + batch).to(tl.int64)
    depth = tl.exp(tl.load(Depth + i * P + pixel, pixel < P, other=0.))
    x = depth * tl.load(Rays + i * RAY_STRIDE + 3 * pixel, pixel < P, other=0.)
    y = depth * tl.load(Rays + i * RAY_STRIDE + 3 * pixel + 1, pixel < P, other=0.)
    z = depth * tl.load(Rays + i * RAY_STRIDE + 3 * pixel + 2, pixel < P, other=0.)

    row = tl.load(Rows + batch * M + slot).to(tl.int64)
    (a0, a1, a2, a3, a4, a5, a6, a7, a8, r0, r1, r2, r3, r4, r5, r6, r7, r8,
     qx, qy, qz, inv, rx, ry, rz, w, loss, dx, dy, dz) = _geometry(
        T, Points, Lengths, Weights, row, (batch * M + slot) * 21, pixel, P, COMPACT, WIDTH,
        x, y, z, RANGE_SIGMA, HUBER_DELTA,
    )

    col = tl.arange(0, 16)
    global_col = tl.where(col < 7, col, tl.where(col < 9, K - 2 + col - 7, 7 * (slot + 1) + col - 9))

    jx, jy, jz = _jacobian(
        global_col, slot, K, x, y, z, qx, qy, qz, inv, a0, a1, a2, a3, a4, a5, a6, a7,
        a8, r0, r1, r2, r3, r4, r5, r6, r7, r8,
    )

    h = tl.dot(jx, tl.trans(jx * w), input_precision='ieee')
    h += tl.dot(jy, tl.trans(jy * w), input_precision='ieee')
    h += tl.dot(jz, tl.trans(jz * w), input_precision='ieee')

    off = ((
        ((batch * M + slot) * NT + tile) * 256
        + tl.arange(0, 16)[:, None] * 16
        + tl.arange(0, 16)[None, :]
    ))
    tl.store(H + off, h)


@triton.jit
def _cost_back(
    T,
    Points,
    Lengths,
    Weights,
    Rays,
    Depth,
    Ids,
    Rows,
    Step,
    Delta,
    Cost,
    Dot,
    Norm,
    Cross,
    Damping,
    P: tl.constexpr,
    M: tl.constexpr,
    K: tl.constexpr,
    NT: tl.constexpr,
    B: tl.constexpr,
    BACK: tl.constexpr,
    RAY_STRIDE: tl.constexpr,
    COMPACT: tl.constexpr,
    WIDTH: tl.constexpr,
    STEP_LIMIT: tl.constexpr,
    DIRECT: tl.constexpr,
    RANGE_SIGMA: tl.constexpr=.1,
    HUBER_DELTA: tl.constexpr=1.5,
):
    tile = tl.program_id(0).to(tl.int64)
    batch = tl.program_id(1).to(tl.int64)

    pixel = tile * B + tl.arange(0, B)
    i = tl.load(Ids + batch).to(tl.int64)
    depth = tl.exp(tl.load(Depth + i * P + pixel, pixel < P, other=0.))
    x = depth * tl.load(Rays + i * RAY_STRIDE + 3 * pixel, pixel < P, other=0.)
    y = depth * tl.load(Rays + i * RAY_STRIDE + 3 * pixel + 1, pixel < P, other=0.)
    z = depth * tl.load(Rays + i * RAY_STRIDE + 3 * pixel + 2, pixel < P, other=0.)

    hd = tl.full((B,), 0., tl.float32)
    gd = tl.full((B,), 0., tl.float32)
    cross = tl.full((B,), 0., tl.float32)
    cost = tl.full((B,), 0., tl.float32)

    if BACK:
        s = batch * K
        tx = tl.load(Step + s)
        ty = tl.load(Step + s + 1)
        tz = tl.load(Step + s + 2)
        ox = tl.load(Step + s + 3)
        oy = tl.load(Step + s + 4)
        oz = tl.load(Step + s + 5)
        fx = tl.load(Step + s + K - 2)
        fy = tl.load(Step + s + K - 1)

        ux = oy * z - oz * y - fx * x
        uy = oz * x - ox * z - fy * y
        uz = ox * y - oy * x

    for slot in range(M):
        row = tl.load(Rows + batch * M + slot).to(tl.int64)
        (a0, a1, a2, a3, a4, a5, a6, a7, a8, r0, r1, r2, r3, r4, r5, r6, r7, r8,
         qx, qy, qz, inv, rx, ry, rz, w, loss, dx, dy, dz) = _geometry(
            T, Points, Lengths, Weights, row, (batch * M + slot) * 21, pixel, P, COMPACT,
            WIDTH, x, y, z, RANGE_SIGMA, HUBER_DELTA,
        )
        cost += loss

        if BACK:
            off = s + 7 * (slot + 1)
            vx = tx - tl.load(Step + off)
            vy = ty - tl.load(Step + off + 1)
            vz = tz - tl.load(Step + off + 2)
            wx = tl.load(Step + off + 3)
            wy = tl.load(Step + off + 4)
            wz = tl.load(Step + off + 5)
            scale = tl.load(Step + off + 6)

            jx = (
                a0 * vx + a1 * vy + a2 * vz
                + r0 * ux + r1 * uy + r2 * uz
                + qy * wz - qz * wy - qx * scale
            ) * inv
            jy = (
                a3 * vx + a4 * vy + a5 * vz
                + r3 * ux + r4 * uy + r5 * uz
                + qz * wx - qx * wz - qy * scale
            ) * inv
            jz = (
                a6 * vx + a7 * vy + a8 * vz
                + r6 * ux + r7 * uy + r8 * uz
                + qx * wy - qy * wx - qz * scale
            ) * inv

            hd += (dx * dx + dy * dy + dz * dz) * w
            gd += (rx * dx + ry * dy + rz * dz) * w
            cross += (jx * dx + jy * dy + jz * dz) * w

    if BACK:
        tl.store(Cost + batch * NT + tile, tl.sum(cost, 0))
    else:
        invalid = tl.sum(
            (
                (pixel < P)
                & ~((depth > 0.) & (depth <= 3.4028234663852886e38))
            ).to(tl.int32),
            0,
        ) > 0
        tl.store(Cost + batch * NT + tile, tl.where(invalid, float('inf'), tl.sum(cost, 0)))

    if BACK:
        damping = tl.load(Damping)
        delta = tl.where(hd > 0, -(gd + cross) / hd / (1. + damping), 0.)

        if STEP_LIMIT > 0:
            delta = tl.minimum(tl.maximum(delta, -STEP_LIMIT), STEP_LIMIT)

        if DIRECT:
            current = tl.load(Depth + i * P + pixel, pixel < P, other=0.)
            tl.store(Delta + i * P + pixel, current + delta, pixel < P)
        else:
            tl.store(Delta + batch * P + pixel, delta, pixel < P)

        tl.store(Dot + batch * NT + tile, tl.sum(delta * gd, 0))
        tl.store(Norm + batch * NT + tile, tl.sum(delta * delta * hd, 0))
        tl.store(Cross + batch * NT + tile, tl.sum(delta * cross, 0))


def tables(
    rotations,
    positions,
    logs,
    ids,
    windows,
):
    a = rotations[windows].transpose(-1, -2) / logs[windows].exp()[..., None, None]
    ar = a @ rotations[ids, None]
    offset = (a @ (positions[ids, None] - positions[windows])[..., None]).squeeze(-1)

    return torch.cat((a.flatten(-2), ar.flatten(-2), offset), -1).contiguous()


def fused_normals(
    rotations,
    positions,
    logs,
    ids,
    windows,
    rows,
    points,
    rays,
    depth,
    lengths,
    weights,
    device,
    normal_dtype,
    *,
    compact=False,
    width=0,
    relative_range_sigma=.1,
    huber_delta=1.5,
    max_workspace_bytes=DEFAULT_NORMAL_WORKSPACE_BYTES,
):
    b, m = rows.shape
    p = depth.shape[1]
    k = 7 * (m + 1) + 2
    block = NORMAL_BLOCK_SIZE
    nt = triton.cdiv(p, block)
    nb = triton.cdiv(k, 16)

    b_eff, tile_chunk = plan_normal_chunks(b, m, nt, nb, max_workspace_bytes, block)

    def normal_chunk(table, ids, rows, tile_start, chunk_nt):
        size = len(ids)
        options = dict(
            RAY_STRIDE=rays.stride(0),
            COMPACT=compact,
            WIDTH=width,
            tile_start=tile_start,
            RANGE_SIGMA=relative_range_sigma,
            HUBER_DELTA=huber_delta,
            num_warps=4,
        )
        edge_h = depth.new_empty((size, m, chunk_nt, 16, 16))
        _edge_hessian[(chunk_nt, size, m)](
            table, points, lengths, weights, rays, depth, ids, rows, edge_h,
            p, m, chunk_nt, k, block, **options,
        )
        edge_sum = edge_h.sum(2)
        del edge_h

        cross = depth.new_empty((size, chunk_nt, nb, 16, block))
        hd = depth.new_empty((size, chunk_nt, block))
        gd = torch.empty_like(hd)
        g = depth.new_empty((size, chunk_nt, nb, 16))
        cost = depth.new_empty((size, chunk_nt))
        scaled = torch.empty_like(cost)
        _cross_terms[(chunk_nt, size, nb)](
            table, points, lengths, weights, rays, depth, ids, rows, cross, hd, gd, g,
            cost, scaled, p, m, chunk_nt, k, nb, block, **options,
        )

        c = depth.new_empty((size, chunk_nt, nb, nb, 16, 16))
        correction = torch.empty_like(g)
        _schur_pairs[(chunk_nt, size, nb * (nb + 1) // 2)](
            cross, hd, gd, c, correction, chunk_nt, nb, block, num_warps=4,
        )
        del cross, hd, gd

        c_sum = c.sum(1)
        del c
        g_sum = g.sum(1)
        del g
        correction_sum = correction.sum(1)
        del correction
        cost_sum = cost.sum(dtype=torch.float64)
        scaled_max = scaled.max()
        del cost, scaled
        return edge_sum, c_sum, g_sum, correction_sum, cost_sum, scaled_max

    if (b_eff, tile_chunk) == (b, nt):
        table = tables(rotations, positions, logs, ids, windows)
        edge_h, c, g, correction, cost, scaled = normal_chunk(table, ids, rows, 0, nt)
    else:
        batches = []
        for b0 in range(0, b, b_eff):
            batch = slice(b0, b0 + b_eff)
            batch_ids = ids[batch]
            batch_rows = rows[batch]
            table = tables(rotations, positions, logs, batch_ids, windows[batch])
            totals = normal_chunk(table, batch_ids, batch_rows, 0, tile_chunk)
            for tile_start in range(tile_chunk, nt, tile_chunk):
                parts = normal_chunk(
                    table, batch_ids, batch_rows, tile_start, min(tile_chunk, nt - tile_start),
                )
                for total, part in zip(totals[:5], parts[:5]):
                    total.add_(part)
                torch.maximum(totals[5], parts[5], out=totals[5])
                del parts, part
            batches.append(totals)

        edges, matrices, gradients, corrections, costs, maxima = zip(*batches)
        edge_h, c, g, correction = map(torch.cat, (edges, matrices, gradients, corrections))
        cost = torch.stack(costs).sum()
        scaled = torch.stack(maxima).max()

    h = torch.zeros((b, k, k), device=device)
    h[:, :9, :9] = edge_h[:, :, :9, :9].sum(1)
    h[:, :9, 9:] = edge_h[:, :, :9, 9:].permute(0, 2, 1, 3).reshape(b, 9, 7 * m)
    h[:, 9:, :9] = h[:, :9, 9:].transpose(-1, -2)
    for slot in range(m):
        section = slice(9 + 7 * slot, 16 + 7 * slot)
        h[:, section, section] = edge_h[:, slot, 9:, 9:]

    order = torch.cat(
        (
            torch.arange(7, device=device),
            torch.arange(9, k, device=device),
            torch.arange(7, 9, device=device),
        )
    )
    h = h[:, order][:, :, order]

    return (
        h,
        c.permute(0, 1, 3, 2, 4).reshape(b, nb * 16, nb * 16)[:, :k, :k],
        g.reshape(b, -1)[:, :k],
        correction.reshape(b, -1)[:, :k],
        None,
        None,
        None,
        None,
        cost,
        scaled,
    )
