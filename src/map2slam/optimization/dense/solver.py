"""Shared-depth/focal reference and fused Dense solvers with exact LM/Schur."""
from __future__ import annotations

from functools import partial
from typing import Callable
import time
import warnings

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import MatrixRankWarning, spsolve

from map2slam.optimization.dense.observations import (
    completed_dense_jobs,
    prepare_dense_gpu,
    tensor_skew,
    validate_cameras,
)
from map2slam.optimization.dense.observations import DenseAnchorResult
from map2slam.scene.trajectory import OnlineTrajectoryResult


class _SingularReducedSystem(Exception):
    """The CPU sparse factorization failed for this LM damping value."""


def _solve_free_system(matrix, rhs):
    with warnings.catch_warnings():
        warnings.simplefilter('error', MatrixRankWarning)
        try:
            return spsolve(matrix, rhs, permc_spec='MMD_AT_PLUS_A')
        except (MatrixRankWarning, np.linalg.LinAlgError) as exc:
            raise _SingularReducedSystem() from exc
        except RuntimeError as exc:
            # SuperLU can also report a singular factorization as RuntimeError.
            if 'singular' not in str(exc).lower():
                raise
            raise _SingularReducedSystem() from exc


def joint_residual_jacobian(
    rotations,
    positions,
    logs,
    anchors,
    windows,
    points,
    rays,
    log_depth,
    lengths,
    jacobian=True,
    relative_range_sigma=.1,
):
    """Broadcast shape is (anchor batch, occurrences, pixels, coordinates).

    Camera log-scale columns are unused: actual pixel depth owns that freedom.
    Camera/window translation is additive world, rotation is right SO3.
    Residuals and Jacobians use relative_range_sigma times observed ray length.
    """
    camera = log_depth.exp()[..., None] * rays
    world_vector = torch.einsum('bij,bpj->bpi', rotations[anchors], camera)
    world = positions[anchors, None] + world_vector

    a = rotations[windows].transpose(-1, -2) / logs[windows].exp()[..., None, None]
    q = torch.einsum('bmij,bmpj->bmpi', a, world[:, None] - positions[windows][..., None, :])
    denominator = relative_range_sigma * lengths
    residual = (q - points) / denominator[..., None]
    if not jacobian:
        return residual

    shape = q.shape[:-1] + (3, 7)
    ji = torch.zeros(shape, dtype=q.dtype, device=q.device)
    jw = torch.zeros_like(ji)
    ji[..., :3] = a[..., None, :, :]
    ji[..., 3:6] = -(a @ rotations[anchors, None])[..., None, :, :] @ tensor_skew(camera[:, None])

    jw[..., :3] = -a[..., None, :, :]
    jw[..., 3:6] = tensor_skew(q)
    jw[..., 6] = -q

    jd = torch.einsum('bmij,bpj->bmpi', a, world_vector)

    return (
        residual,
        ji / denominator[..., None, None],
        jw / denominator[..., None, None],
        jd / denominator[..., None],
    )


def robust_terms(residual, base_weight, huber_delta=1.5):
    """Return vector-Huber cost and IRLS weights in normalized residual units."""
    norm = torch.linalg.vector_norm(residual, dim=-1)
    loss = torch.where(
        norm <= huber_delta,
        .5 * norm.square(),
        huber_delta * (norm - .5 * huber_delta),
    )

    weight = base_weight * torch.minimum(
        torch.ones_like(norm),
        huber_delta / norm.clamp_min(1e-20),
    )

    return (loss * base_weight).sum(), weight


def summed_outer(left, right, chunk_size=1024):
    """Sum row outer products without tiny per-pixel GEMMs or a serial long K.

    Inputs end in (rows, columns). Splitting the row reduction exposes enough
    independent small output matrices to occupy the GPU. All products and both
    reduction levels retain the input precision, including float64 normals.
    """
    rows = left.shape[-2]
    if left.device.type != 'cuda' or rows <= chunk_size:
        return left.transpose(-1, -2) @ right

    padding = (-rows) % chunk_size
    if padding:
        left = torch.nn.functional.pad(left, (0, 0, 0, padding))
        right = torch.nn.functional.pad(right, (0, 0, 0, padding))

    left = left.reshape(*left.shape[:-2], -1, chunk_size, left.shape[-1])
    right = right.reshape(*right.shape[:-2], -1, chunk_size, right.shape[-1])

    return (left.transpose(-1, -2) @ right).sum(dim=-3)


def group_normals(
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
    free_depth=None,
    *,
    relative_range_sigma=.1,
    huber_delta=1.5,
):
    residual, ji, jw, jd = joint_residual_jacobian(
        rotations, positions, logs, ids, windows, points[rows], rays[ids], depth[ids],
        lengths[rows],
        relative_range_sigma=relative_range_sigma,
    )

    active = weights[rows] > 0
    residual = torch.where(active[..., None], residual, 0.)
    ji = torch.where(active[..., None, None], ji, 0.)
    jw = torch.where(active[..., None, None], jw, 0.)
    jd = torch.where(active[..., None], jd, 0.)

    if free_depth is not None:
        # Fixed depths are constants, not nuisance variables to eliminate.
        # Keep their camera/query residual blocks in h and g.
        jd = torch.where(free_depth[ids, None, None, None], jd, 0.)

    cost, weight = robust_terms(residual, weights[rows], huber_delta)

    # Use the requested normal precision; compact host blocks become float64.
    residual, ji, jw, jd, weight = [
        value.to(normal_dtype)
        for value in (residual, ji, jw, jd, weight)
    ]

    b, m, p = weight.shape
    k = 7 * (m + 1)

    # Accumulate the unreduced camera/window normal blocks.
    h = torch.zeros((b, k, k), device=device, dtype=normal_dtype)
    g = torch.zeros((b, k), device=device, dtype=normal_dtype)

    # Apply weights before contraction; contracting Jacobians first
    # materializes one 7x7 outer product per pixel in a three-input einsum.
    weighted_ji = ji * weight[..., None, None]
    weighted_jw = jw * weight[..., None, None]
    flat_ji, flat_jw = ji.flatten(2, 3), jw.flatten(2, 3)
    flat_wji, flat_wjw = weighted_ji.flatten(2, 3), weighted_jw.flatten(2, 3)
    h[:, :7, :7] = summed_outer(flat_ji, flat_wji).sum(dim=1)
    g[:, :7] = (weighted_ji * residual[..., None]).sum(dim=(1, 2, 3))
    cross = summed_outer(flat_ji, flat_wjw)
    wh = summed_outer(flat_jw, flat_wjw)
    wg = (weighted_jw * residual[..., None]).sum(dim=(2, 3))

    for j in range(m):
        section = slice(7 * (j + 1), 7 * (j + 2))
        h[:, :7, section] = cross[:, j]
        h[:, section, :7] = cross[:, j].transpose(-1, -2)
        h[:, section, section] = wh[:, j]
        g[:, section] = wg[:, j]

    # One depth scalar per anchor pixel, shared across every query.
    weighted_jd = jd * weight[..., None]
    hd = (jd * weighted_jd).sum(dim=(1, 3))
    gd = (residual * weighted_jd).sum(dim=(1, 3))
    cross_depth = torch.empty((b, p, k), device=device, dtype=normal_dtype)
    cross_depth[..., :7] = (ji * weighted_jd[..., None]).sum(dim=(1, 3))
    wc = (jw * weighted_jd[..., None]).sum(dim=3)
    cross_depth[..., 7:] = wc.permute(0, 2, 1, 3).reshape(b, p, 7 * m)

    inverse = torch.where(hd > 0, hd.reciprocal(), torch.zeros_like(hd))
    normalized_cross = cross_depth * inverse[..., None]
    normalized_gradient = gd * inverse
    c = summed_outer(cross_depth, normalized_cross)
    correction = (cross_depth * normalized_gradient[..., None]).sum(dim=1)
    depth_scaled = (gd.abs() / hd.sqrt().clamp_min(1e-15)).max()

    return (
        h,
        c,
        g,
        correction,
        normalized_cross,
        normalized_gradient,
        hd,
        gd,
        cost,
        depth_scaled,
    )


def group_cost(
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
    *,
    relative_range_sigma=.1,
    huber_delta=1.5,
):
    residual = joint_residual_jacobian(
        rotations, positions, logs, ids, windows, points[rows], rays[ids], depth[ids],
        lengths[rows], False, relative_range_sigma,
    )

    residual = torch.where((weights[rows] > 0)[..., None], residual, 0.)

    return robust_terms(residual, weights[rows], huber_delta)[0]


def depth_update(
    cross,
    gradient,
    local,
    diagonal,
    rhs,
    damping,
):
    delta = -(gradient + (cross * local[:, None]).sum(-1)) / (1 + damping)

    return delta, (delta * rhs).sum(), (delta.square() * diagonal).sum()


class JointDepthGeometry:
    def __init__(
        self,
        *,
        points,
        rays,
        lengths,
        weights,
        first,
        second,
        anchors,
        windows,
        device='cuda:0',
        dtype=torch.float32,
        batch_size=4,
        factor_placement='resident',
        compact_depth=None,
        compact_camera=None,
        compact_width=None,
        fixed_window_sim3=False,
        relative_range_sigma=.1,
        huber_delta=1.5,
    ):
        for name, value in (
            ('relative_range_sigma', relative_range_sigma),
            ('huber_delta', huber_delta),
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')

        self.relative_range_sigma = float(relative_range_sigma)
        self.huber_delta = float(huber_delta)
        self.device, self.dtype = torch.device(device), dtype

        if factor_placement not in ('resident', 'compact'):
            raise ValueError('unknown anchor factor placement')

        self.compact = factor_placement == 'compact'
        self.compact_width = compact_width
        self.normal_dtype = dtype if self.device.type == 'cuda' else torch.float64

        self.group_normals = group_normals
        self.group_cost = group_cost
        self.depth_update = depth_update
        self.n, self.w = anchors, windows

        if self.compact:
            if compact_depth is None or compact_camera is None or not compact_width:
                raise ValueError('compact factors require depth, camera and raster width')

            if (
                np.shape(compact_depth) != np.shape(weights)
                or np.shape(compact_camera) != (len(first), 21)
            ):
                raise ValueError('compact factor shape mismatch')

            self.points = torch.as_tensor(compact_depth, device=device, dtype=dtype)
            self.lengths = torch.as_tensor(compact_camera, device=device, dtype=dtype)
        else:
            self.points = torch.as_tensor(points, device=device, dtype=dtype)
            self.lengths = torch.as_tensor(lengths, device=device, dtype=dtype)

        self.rays = torch.as_tensor(rays, device=device, dtype=dtype)
        self.weights = torch.as_tensor(weights, device=device, dtype=dtype)

        self.groups = []
        first, second = np.asarray(first), np.asarray(second)
        by_degree = {}
        for i in range(anchors):
            rows = np.flatnonzero(first == i)
            by_degree.setdefault(len(rows), []).append((i, rows))

        for degree, items in sorted(by_degree.items()):
            if degree == 0:
                raise ValueError('anchor has no query identity')

            for start in range(0, len(items), batch_size):
                batch = items[start:start + batch_size]
                ids = np.array([item[0] for item in batch])
                rows = np.array([item[1] for item in batch])
                nodes = np.column_stack((ids, second[rows]))
                columns = (7 * nodes[..., None] + np.arange(7)).reshape(len(ids), -1)

                self.groups.append(
                    dict(
                        ids=torch.as_tensor(ids, device=device),
                        rows=torch.as_tensor(rows, device=device),
                        windows=torch.as_tensor(second[rows], device=device),
                        columns=columns,
                    )
                )

        self.size = 7 * (anchors + windows)
        free = np.ones(self.size, dtype=bool)
        free[6:7 * anchors:7] = False
        free[:6] = False
        free[7 * anchors + 6] = False

        if fixed_window_sim3:
            free[7 * anchors:7 * (anchors + windows)] = False

        self.fixed_window_sim3 = bool(fixed_window_sim3)
        self.free = free

    def tensors(self, state):
        return [
            torch.as_tensor(a, device=self.device, dtype=self.dtype)
            for a in (state.rotations, state.positions, state.log_scales)
        ]

    def cost(self, state, depth):
        metric_depth = depth.exp()

        if not bool(torch.isfinite(metric_depth).all() and (metric_depth > 0).all()):
            return float('inf')

        del metric_depth

        args = self.tensors(state)
        costs = []
        for group in self.groups:
            ids = group['ids']
            rows, points, lengths, weights = group['rows'], self.points, self.lengths, self.weights
            costs.append(self.group_cost(
                *args, ids, group['windows'], rows, points, self.rays, depth, lengths,
                weights,
                relative_range_sigma=self.relative_range_sigma,
                huber_delta=self.huber_delta,
            ))

        return float(torch.stack(costs).cpu().numpy().astype(np.float64).sum())

    def linearize(self, state, depth):
        args = self.tensors(state)
        costs = []
        hs, cs, gs, bs, backs, ds, depth_gradients = [], [], [], [], [], [], []
        depth_scaled = []
        for group in self.groups:
            ids = group['ids']
            rows, points, lengths, weights = group['rows'], self.points, self.lengths, self.weights

            h, c, g, correction, ncross, ngrad, hd, gd, cost, dscaled = self.group_normals(
                *args, ids, group['windows'], rows, points, self.rays, depth, lengths,
                weights, self.device, self.normal_dtype,
                relative_range_sigma=self.relative_range_sigma,
                huber_delta=self.huber_delta,
            )

            costs.append(cost)
            hs.append(h)
            cs.append(c)
            gs.append(g)
            bs.append(correction)
            ds.append(hd)
            depth_gradients.append(gd)
            backs.append((ncross, ngrad))
            depth_scaled.append(dscaled)

        def host_blocks(blocks):
            packed = torch.cat([v.reshape(-1) for v in blocks]).cpu().numpy().astype(np.float64)
            pieces = np.split(packed, np.cumsum([v.numel() for v in blocks])[:-1])

            return [v.reshape(t.shape) for v, t in zip(pieces, blocks)]

        hs, cs, gs, bs = [host_blocks(v) for v in (hs, cs, gs, bs)]

        def assemble(blocks):
            rr, cc, vv = [], [], []
            for group, block in zip(self.groups, blocks):
                columns = group['columns']
                k = columns.shape[1]
                rr.append(
                    np.broadcast_to(columns[:, :, None], (len(columns), k, k)).ravel(),
                )
                cc.append(
                    np.broadcast_to(columns[:, None, :], (len(columns), k, k)).ravel(),
                )
                vv.append(block.ravel())

            return sparse.coo_matrix(
                (np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))),
                shape=(self.size, self.size),
            ).tocsc()

        def gradient(blocks):
            return np.bincount(
                np.concatenate([g['columns'].ravel() for g in self.groups]),
                weights=np.concatenate([v.ravel() for v in blocks]),
                minlength=self.size,
            )

        h, c = assemble(hs), assemble(cs)
        g, correction = gradient(gs), gradient(bs)

        diag = h.diagonal()
        pose_gradient = np.max(
            np.abs(g[self.free]) / np.sqrt(np.maximum(diag[self.free], 1e-30))
        )
        depth_gradient = float(torch.stack(depth_scaled).max().cpu())

        return dict(
            cost=float(torch.stack(costs).cpu().numpy().astype(np.float64).sum()),
            h=h,
            c=c,
            g=g,
            correction=correction,
            backs=backs,
            depth_diagonal=ds,
            depth_gradient=depth_gradients,
            pose_scaled_gradient=float(pose_gradient),
            depth_scaled_gradient=depth_gradient,
        )

    def schur_step(self, linear, damping, candidate=None):
        h, c, g, b = [linear[k] for k in ('h', 'c', 'g', 'correction')]

        # Depth damping is lambda*Hdd, so its inverse rescales by 1/(1+lambda).
        diagonal = np.maximum(h.diagonal(), 1e-20)
        reduced = h + sparse.diags(damping * diagonal) - c / (1 + damping)
        rhs = -g + b / (1 + damping)

        step_free = _solve_free_system(reduced[self.free][:, self.free], rhs[self.free])

        step = np.zeros(self.size)
        step[self.free] = step_free

        depth_steps = []
        dot_parts = []
        norm_parts = []
        device_damping = torch.as_tensor(damping, device=self.device, dtype=self.normal_dtype)
        for group, (cross, gradient), hd, gd in zip(
            self.groups,
            linear['backs'],
            linear['depth_diagonal'],
            linear['depth_gradient'],
        ):
            local = torch.as_tensor(
                step[group['columns']],
                device=self.device,
                dtype=cross.dtype,
            )

            delta, dot_part, norm_part = self.depth_update(
                cross, gradient, local, hd, gd, device_damping,
            )

            depth_steps.append(delta)
            dot_parts.append(dot_part)
            norm_parts.append(norm_part)

        dot = float(step @ g) + float(torch.stack(dot_parts).cpu().numpy().astype(np.float64).sum())
        damping_norm = (
            float((step * diagonal) @ step)
            + float(torch.stack(norm_parts).cpu().numpy().astype(np.float64).sum())
        )
        predicted = .5 * (damping * damping_norm - dot)

        return step, depth_steps, predicted

    def solve(
        self,
        state,
        depth,
        *,
        iterations=100,
        callback=None,
        final_diagnostics=True,
        clone_depth=True,
    ):
        """Omit terminal gradients only when the caller does not need them."""
        depth = torch.as_tensor(depth, device=self.device, dtype=self.dtype)
        if clone_depth:
            depth = depth.clone()
        candidate = torch.empty_like(depth)

        start = time.perf_counter()
        initial_cost = self.cost(state, depth)
        cost = initial_cost
        trace = []
        damping = 1e-3
        nu = 2.
        reason = 'iteration_limit'
        attempts = 0
        timings = dict(
            linearization=0.,
            schur_solve=0.,
            trial=0.,
            final_linearization=0.,
        )
        final = None

        for iteration in range(iterations):
            at = time.perf_counter()
            linear = self.linearize(state, depth)
            timings['linearization'] += time.perf_counter() - at

            linearization_cost = linear['cost']
            largest_diagonal = float(np.max(np.maximum(linear['h'].diagonal(), 1e-20)))
            damping_limit = (np.finfo(np.float64).max / 4) / max(1., largest_diagonal)

            accepted = False
            gain = None
            decrease = 0.
            trial = 0

            while attempts < iterations:
                if not np.isfinite(damping) or damping >= damping_limit:
                    reason = 'numerical_failure'
                    break

                attempts += 1
                trial += 1

                at = time.perf_counter()
                try:
                    step, depth_steps, predicted = self.schur_step(linear, damping, candidate)
                except _SingularReducedSystem:
                    timings['schur_solve'] += time.perf_counter() - at
                    damping *= nu
                    nu *= 2
                    continue

                timings['schur_solve'] += time.perf_counter() - at

                if not np.isfinite(step).all() or not np.isfinite(predicted) or predicted <= 0:
                    damping *= nu
                    nu *= 2
                    continue

                proposal = state.retract(step)
                if depth_steps is not None:
                    candidate.copy_(depth)
                    for group, delta in zip(self.groups, depth_steps):
                        candidate[group['ids']] += delta

                at = time.perf_counter()
                if np.isfinite(proposal.matrices()).all():
                    candidate_cost = self.cost(proposal, candidate)
                else:
                    candidate_cost = np.inf

                timings['trial'] += time.perf_counter() - at

                decrease = cost - candidate_cost
                gain = decrease / predicted
                if np.isfinite(candidate_cost) and decrease > 0:
                    state, depth, candidate, cost = proposal, candidate, depth, candidate_cost
                    reduction = (1 / 3 if gain >= 1 else max(1 / 3, 1 - (2 * gain - 1) ** 3))
                    damping = max(damping * reduction, 1e-10)
                    nu = 2.
                    accepted = True
                    break

                damping *= nu
                nu *= 2

            row = dict(
                iteration=iteration,
                cost=cost,
                linearization_cost=linearization_cost,
                accepted=accepted,
                trials=trial,
                attempts=attempts,
                damping=damping if np.isfinite(damping) else None,
                gain_ratio=gain if gain is None or np.isfinite(gain) else None,
                pose_scaled_gradient=linear['pose_scaled_gradient'],
                depth_scaled_gradient=linear['depth_scaled_gradient'],
                seconds=time.perf_counter() - start,
            )
            trace.append(row)

            if callback:
                callback(state, depth, row)

            if not accepted:
                final = linear
                break

            del linear
            if attempts == iterations:
                break

        if final is None and final_diagnostics:
            at = time.perf_counter()
            final = self.linearize(state, depth)
            timings['final_linearization'] = time.perf_counter() - at

        info = dict(
            reason=reason,
            initial_cost=initial_cost,
            cost=cost,
            final_linearization_cost=final['cost'] if final is not None else cost,
            trace=trace,
            pose_scaled_gradient=final['pose_scaled_gradient'] if final is not None else None,
            depth_scaled_gradient=final['depth_scaled_gradient'] if final is not None else None,
            seconds=time.perf_counter() - start,
            timings=timings,
            trial_attempts=attempts,
            accepted_updates=sum((row['accepted'] for row in trace)),
        )

        return state, depth, info


def focal_jacobian(
    rotations,
    logs,
    ids,
    windows,
    rays,
    depth,
    lengths,
    relative_range_sigma=.1,
):
    """Derivative with respect to shared log fx/fy at the current rays."""
    camera = depth[ids].exp()[..., None] * rays[ids]
    a = rotations[windows].transpose(-1, -2) / logs[windows].exp()[..., None, None]
    ar = a @ rotations[ids, None]

    return (
        -ar[..., None, :, :2] * camera[:, None, :, None, :2]
        / (relative_range_sigma * lengths)[..., None, None]
    )


def shared_focal_normals(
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
    relative_range_sigma=.1,
    huber_delta=1.5,
):
    """Append global focal columns, including all depth-mediated cross blocks."""
    h, c, g, correction, ncross, ngrad, hd, gd, cost, scaled = group_normals(
        rotations, positions, logs, ids, windows, rows, points, rays, depth, lengths,
        weights, device, normal_dtype,
        relative_range_sigma=relative_range_sigma,
        huber_delta=huber_delta,
    )

    residual, ji, jw, jd = joint_residual_jacobian(
        rotations, positions, logs, ids, windows, points[rows], rays[ids], depth[ids],
        lengths[rows],
        relative_range_sigma=relative_range_sigma,
    )

    jk = focal_jacobian(
        rotations, logs, ids, windows, rays, depth, lengths[rows],
        relative_range_sigma,
    )

    active = weights[rows] > 0
    residual = torch.where(active[..., None], residual, 0.)
    ji, jw, jk = [
        torch.where(active[..., None, None], value, 0.)
        for value in (ji, jw, jk)
    ]
    jd = torch.where(active[..., None], jd, 0.)

    _, weight = robust_terms(residual, weights[rows], huber_delta)

    residual, ji, jw, jd, jk, weight = [
        value.to(normal_dtype)
        for value in (residual, ji, jw, jd, jk, weight)
    ]

    b, m, p = weight.shape
    k = h.shape[-1]
    augmented_h = torch.zeros((b, k + 2, k + 2), device=device, dtype=normal_dtype)
    augmented_h[:, :k, :k] = h

    wjk = jk * weight[..., None, None]
    ik = summed_outer(ji.flatten(2, 3), wjk.flatten(2, 3)).sum(1)
    wk = summed_outer(jw.flatten(2, 3), wjk.flatten(2, 3)).reshape(b, 7 * m, 2)
    hk = torch.cat((ik, wk), dim=1)
    augmented_h[:, :k, k:] = hk
    augmented_h[:, k:, :k] = hk.transpose(-1, -2)
    augmented_h[:, k:, k:] = summed_outer(jk.flatten(2, 3), wjk.flatten(2, 3)).sum(1)

    gk = (wjk * residual[..., None]).sum((1, 2, 3))

    cross_k = (wjk * jd[..., None]).sum((1, 3))
    inverse = torch.where(hd > 0, hd.reciprocal(), torch.zeros_like(hd))
    ncross_k = cross_k * inverse[..., None]

    augmented_c = torch.zeros_like(augmented_h)
    augmented_c[:, :k, :k] = c
    ck = summed_outer(ncross, cross_k)
    augmented_c[:, :k, k:] = ck
    augmented_c[:, k:, :k] = ck.transpose(-1, -2)
    augmented_c[:, k:, k:] = summed_outer(cross_k, ncross_k)

    correction_k = (cross_k * ngrad[..., None]).sum(1)

    return (
        augmented_h,
        augmented_c,
        torch.cat((g, gk), -1),
        torch.cat((correction, correction_k), -1),
        torch.cat((ncross, ncross_k), -1),
        ngrad,
        hd,
        gd,
        cost,
        scaled,
    )


class SharedFocalJointDepthGeometry(JointDepthGeometry):
    """Reuse sparse assembly, LM acceptance and exact shared-depth back substitution."""

    def __init__(
        self,
        *,
        relative_range_sigma=.1,
        huber_delta=1.5,
        **kwargs,
    ):
        super().__init__(
            relative_range_sigma=relative_range_sigma,
            huber_delta=huber_delta,
            **kwargs,
        )

        self.reference_rays = self.rays
        columns = np.arange(self.size, self.size + 2)
        for group in self.groups:
            group['columns'] = np.column_stack(
                (
                    group['columns'],
                    np.broadcast_to(columns, (len(group['columns']), 2)),
                )
            )

        self.size += 2
        self.free = np.r_[self.free, True, True]

        self.group_normals = shared_focal_normals

    def set_camera(self, state):
        ratios = np.exp(np.r_[state.log_focal_ratios, 0.])

        if not np.isfinite(ratios).all() or np.any(ratios <= 0):
            return False

        scale = torch.as_tensor(ratios, device=self.device, dtype=self.dtype)
        self.rays = self.reference_rays / scale

        return True

    def cost(self, state, depth):
        if not self.set_camera(state):
            return float('inf')

        return super().cost(state, depth)

    def linearize(self, state, depth):
        if not self.set_camera(state):
            raise ValueError('nonfinite/nonpositive shared focal ratios')

        return super().linearize(state, depth)


class FusedSharedFocalJointDepthGeometry(SharedFocalJointDepthGeometry):
    """Fuse the shared-focal joint-depth objective without changing its factors.

    Compact and resident factors use this CUDA FP32 implementation. Both
    Free and Fixed query alignment reuse the same kernels.
    """

    def __init__(
        self,
        *,
        relative_range_sigma=.1,
        huber_delta=1.5,
        max_workspace_bytes=None,
        **kwargs,
    ):
        self.max_log_depth_step = kwargs.pop('max_log_depth_step', None)

        if self.max_log_depth_step is not None and (
            not np.isfinite(self.max_log_depth_step)
            or self.max_log_depth_step <= 0
        ):
            raise ValueError('max_log_depth_step must be finite and positive')

        # A shared K and raster produce identical ray grids. Retain one exact
        # grid instead of allocating a copy for every anchor and LM trial.
        rays = kwargs['rays']
        if isinstance(rays, torch.Tensor):
            shared = rays.stride(0) == 0 or torch.equal(rays, rays[:1].expand_as(rays))
        else:
            shared = rays.strides[0] == 0 or all(
                np.array_equal(
                    rays[start:start + 32],
                    np.broadcast_to(rays[:1], rays[start:start + 32].shape),
                )
                for start in range(0, len(rays), 32)
            )

        if shared:
            first_grid = rays[:1]
            if isinstance(first_grid, np.ndarray) and not first_grid.flags.writeable:
                first_grid = first_grid.copy()

            grid = torch.as_tensor(
                first_grid,
                device=kwargs.get('device', 'cuda:0'),
                dtype=kwargs.get('dtype', torch.float32),
            ).clone()
            kwargs['rays'] = grid.expand(len(rays), -1, -1)

        super().__init__(
            relative_range_sigma=relative_range_sigma,
            huber_delta=huber_delta,
            **kwargs,
        )

        if self.device.type != 'cuda' or self.dtype != torch.float32:
            raise ValueError('fused research backend requires CUDA FP32')

        from map2slam.optimization.dense.kernels import DEFAULT_NORMAL_WORKSPACE_BYTES, fused_normals

        self.group_normals = partial(
            fused_normals,
            compact=self.compact,
            width=self.compact_width or 0,
            max_workspace_bytes=(
                DEFAULT_NORMAL_WORKSPACE_BYTES if max_workspace_bytes is None else max_workspace_bytes
            ),
        )

    def set_camera(self, state):
        if self.reference_rays.stride(0) != 0:
            return super().set_camera(state)

        ratios = np.exp(np.r_[state.log_focal_ratios, 0.])

        if not np.isfinite(ratios).all() or np.any(ratios <= 0):
            return False

        scale = torch.as_tensor(ratios, device=self.device, dtype=self.dtype)
        self.rays = (self.reference_rays[:1] / scale).expand(self.n, -1, -1)

        return True

    def linearize(self, state, depth):
        with torch.cuda.device(self.device):
            result = super().linearize(state, depth)

            # Trial costs may change self.rays; backsolve must use this exact point.
            result['backsub_inputs'] = (*self.tensors(state), self.rays, depth)

        return result

    def cost(self, state, depth):
        with torch.cuda.device(self.device):
            return self._cost_on_device(state, depth)

    def _cost_on_device(self, state, depth):
        from map2slam.optimization.dense import kernels

        if not self.set_camera(state):
            return float('inf')

        rotations, positions, logs = self.tensors(state)
        parts = []
        p = depth.shape[1]
        block = 256
        nt = kernels.triton.cdiv(p, block)
        for group in self.groups:
            ids, windows = group['ids'], group['windows']
            rows, points, lengths, weights = group['rows'], self.points, self.lengths, self.weights
            b, m = rows.shape

            table = kernels.tables(rotations, positions, logs, ids, windows)

            cost = torch.empty((b, nt), device=self.device)

            kernels._cost_back[(nt, b)](
                table, points, lengths, weights, self.rays, depth, ids, rows, depth,
                depth, cost, cost, cost, cost, depth, p, m, 7 * (m + 1) + 2, nt, block,
                False,
                RAY_STRIDE=self.rays.stride(0),
                COMPACT=self.compact,
                WIDTH=self.compact_width or 0,
                STEP_LIMIT=0.,
                DIRECT=False,
                RANGE_SIGMA=self.relative_range_sigma,
                HUBER_DELTA=self.huber_delta,
                num_warps=4,
            )

            parts.append(cost.sum(dtype=torch.float64))
            del table, cost

        return float(torch.stack(parts).sum().cpu())

    def schur_step(self, linear, damping, candidate=None):
        with torch.cuda.device(self.device):
            return self._schur_on_device(linear, damping, candidate)

    def _schur_on_device(self, linear, damping, candidate):
        from map2slam.optimization.dense import kernels

        h, c, g, correction = [linear[k] for k in ('h', 'c', 'g', 'correction')]

        diagonal = np.maximum(h.diagonal(), 1e-20)
        reduced = h + sparse.diags(damping * diagonal) - c / (1 + damping)
        rhs = -g + correction / (1 + damping)

        step_free = _solve_free_system(reduced[self.free][:, self.free], rhs[self.free])

        step = np.zeros(self.size)
        step[self.free] = step_free

        rotations, positions, logs, rays, depth = linear['backsub_inputs']
        p = depth.shape[1]
        block = 256
        nt = kernels.triton.cdiv(p, block)
        device_damping = torch.tensor(damping, device=self.device, dtype=self.dtype)

        updates = []
        dots = []
        norms = []
        crosses = []
        for group in self.groups:
            ids, windows = group['ids'], group['windows']
            rows, points, lengths, weights = group['rows'], self.points, self.lengths, self.weights
            b, m = rows.shape
            k = 7 * (m + 1) + 2

            table = kernels.tables(rotations, positions, logs, ids, windows)

            local = torch.as_tensor(
                step[group['columns']],
                device=self.device,
                dtype=self.dtype,
            )
            delta = (
                candidate if candidate is not None
                else torch.empty((b, p), device=self.device)
            )

            cost = torch.empty((b, nt), device=self.device)
            dot = torch.empty_like(cost)
            norm = torch.empty_like(cost)
            cross = torch.empty_like(cost)

            kernels._cost_back[(nt, b)](
                table, points, lengths, weights, rays, depth, ids, rows, local, delta,
                cost, dot, norm, cross, device_damping, p, m, k, nt, block, True,
                RAY_STRIDE=rays.stride(0),
                COMPACT=self.compact,
                WIDTH=self.compact_width or 0,
                STEP_LIMIT=self.max_log_depth_step or 0.,
                DIRECT=candidate is not None,
                RANGE_SIGMA=self.relative_range_sigma,
                HUBER_DELTA=self.huber_delta,
                num_warps=4,
            )

            if candidate is None:
                updates.append(delta)

            dots.append(dot.sum(dtype=torch.float64))
            norms.append(norm.sum(dtype=torch.float64))
            crosses.append(cross.sum(dtype=torch.float64))
            del table, local, delta, cost, dot, norm, cross

        depth_dot = float(torch.stack(dots).sum().cpu())
        depth_quadratic = float(torch.stack(norms).sum().cpu())
        mixed_quadratic = float(torch.stack(crosses).sum().cpu())
        predicted = -(
            float(step @ g) + depth_dot + .5 * (
                float(step @ (h @ step))
                + 2 * mixed_quadratic + depth_quadratic
            )
        )

        return step, updates if candidate is None else None, predicted


def solve_dense(
    online: OnlineTrajectoryResult,
    *,
    device='cuda:0',
    iterations=20,
    batch_size=4,
    max_log_depth_step=2.,
    relative_range_sigma=.1,
    huber_delta=1.5,
    min_confidence=1.,
    fixed_window_sim3=True,
    progress_callback: Callable[[int], None] | None = None,
) -> DenseAnchorResult:
    """Solve compact factors with fixed or freely refined query Sim(3)."""
    if online.dense is None:
        raise ValueError('dense anchor solve requires completed Prefix observations')

    for name, value in (
        ('relative_range_sigma', relative_range_sigma),
        ('huber_delta', huber_delta),
    ):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and positive')

    if not np.isfinite(min_confidence) or min_confidence < 1:
        raise ValueError('min_confidence must be finite and at least 1')

    iterations = 20 if iterations is None else iterations

    if max_log_depth_step is None:
        max_log_depth_step = 2.
    elif max_log_depth_step == 0:
        max_log_depth_step = None

    jobs = completed_dense_jobs(online.dense, online.final_graph)
    ids = np.asarray(online.anchor_ids, dtype=np.int64)
    poses = online.anchor_poses_c2w
    observations = online.anchor_observations

    if (
        not np.array_equal(observations['frame_ids'], online.frame_ids)
        or not np.array_equal(observations['anchor_ids'], ids)
    ):
        raise ValueError('canonical anchor observation identities differ')

    confidence = np.asarray(observations['anchor_confidence'], dtype=np.float32)

    if (
        confidence.ndim != 3 or confidence.shape[0] != len(ids)
        or min(confidence.shape[1:]) <= 0
        or not np.isfinite(confidence).all() or np.any(confidence <= 0)
    ):
        raise ValueError('canonical anchor confidence population is invalid')

    height, width = confidence.shape[1:]

    def load(job):
        return online.dense.prepared_queries[job['index']]

    started = time.perf_counter()
    kwargs, state, depth, camera = prepare_dense_gpu(
        ids, poses, jobs, load, online.dense.seed_observation,
        device=device,
        min_confidence=min_confidence,
    )
    preparation_seconds = time.perf_counter() - started

    kwargs.update(
        fixed_window_sim3=fixed_window_sim3,
        relative_range_sigma=relative_range_sigma,
        huber_delta=huber_delta,
    )

    if max_log_depth_step is not None:
        kwargs['max_log_depth_step'] = max_log_depth_step

    solve_device = torch.device(device)
    if solve_device.type == 'cuda':
        torch.cuda.synchronize(solve_device)

    model = FusedSharedFocalJointDepthGeometry(
        **kwargs,
        device=device,
        batch_size=batch_size,
        factor_placement='compact',
    )

    depth = torch.as_tensor(depth, device=device, dtype=model.dtype)

    if solve_device.type == 'cuda':
        torch.cuda.synchronize(solve_device)

    solve_started = time.perf_counter()

    def report_progress(_state, _depth, row):
        # Attempts include rejected LM trials; result assembly owns the final 100%.
        progress_callback(min(99, int(100 * row['attempts'] / iterations)))

    state, depth, info = model.solve(
        state,
        depth,
        iterations=iterations,
        callback=report_progress if progress_callback is not None else None,
        final_diagnostics=iterations != 20,
        clone_depth=False,
    )

    if solve_device.type == 'cuda':
        torch.cuda.synchronize(solve_device)

    solve_seconds = time.perf_counter() - solve_started

    del model, kwargs

    camera = camera.copy()
    camera[[0, 1], [0, 1]] *= np.exp(state.log_focal_ratios)
    cameras = np.repeat(camera[None], len(ids), axis=0)

    validate_cameras(cameras)

    depth.exp_()
    final_depth = depth.cpu().numpy().reshape(len(ids), height, width)
    del depth

    final_sim3 = state.matrices()[:len(ids)]

    stats = {
        name: info[name] for name in (
            'reason', 'initial_cost', 'cost', 'trial_attempts', 'accepted_updates'
        )
    }

    stats.update(preparation_seconds=preparation_seconds, solve_seconds=solve_seconds)

    return DenseAnchorResult(
        anchor_ids=tuple(map(int, ids)),
        sim3=final_sim3,
        intrinsics=cameras,
        depth=final_depth,
        confidence=confidence,
        solver_stats=stats,
    )
