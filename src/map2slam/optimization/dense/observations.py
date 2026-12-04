"""Dense observation contracts, geometry preparation and completed results."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
from typing import Any
import numpy as np
from map2slam.scene.trajectory import immutable_handoff
from contextlib import contextmanager
import torch
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class CompletedDenseState:
    """Joined Dense observations and final authoritative query membership."""

    frame_ids: tuple[int, ...]
    anchor_ids: tuple[int, ...]
    jobs: tuple[Mapping[str, Any], ...]
    active_query_indices: tuple[int, ...]
    final_loop_owners: tuple[str, ...]
    prepared_queries: Mapping[int, Mapping[str, Any]]
    seed_observation: Mapping[str, np.ndarray] | None

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            object.__setattr__(self, name, immutable_handoff(getattr(self, name)))

        active = set(self.active_query_indices)
        job_indices = tuple(job["index"] for job in self.jobs)
        completed = {
            job["index"] for job in self.jobs if job.get("status") == "complete"
        }

        if len(active) != len(self.active_query_indices):
            raise ValueError("EOS Prefix active query identities must be unique")

        if len(set(job_indices)) != len(job_indices):
            raise ValueError("EOS Prefix job identities must be unique")

        if len(set(self.final_loop_owners)) != len(self.final_loop_owners):
            raise ValueError("EOS Prefix loop owners must be unique")

        if not active <= completed:
            raise ValueError("EOS Prefix active queries must be complete")

        if set(self.prepared_queries) != active or self.seed_observation is None:
            raise ValueError("EOS Prefix observation population is incomplete")


@dataclass(frozen=True)
class DenseAnchorResult:
    """Final anchor Sim(3), shared cameras and local dense observations.

    ``sim3`` retains each anchor's scale. Depth remains in its solver chart;
    confidence is the original FP32 observation, without scale transport.
    """

    anchor_ids: tuple[int, ...]
    sim3: np.ndarray
    intrinsics: np.ndarray
    depth: np.ndarray
    confidence: np.ndarray
    solver_stats: Mapping[str, Any]

    def __post_init__(self) -> None:
        from map2slam.scene.geometry import CanonicalSimilarity3

        anchors = tuple(self.anchor_ids)
        count = len(anchors)

        if (
            not count
            or any(
                isinstance(anchor, bool)
                or not isinstance(anchor, (int, np.integer))
                or anchor < 0
                for anchor in anchors
            )
            or any(left >= right for left, right in zip(anchors, anchors[1:]))
        ):
            raise ValueError("Dense anchor identities must be ordered nonnegative integers")

        sim3 = np.asarray(self.sim3, dtype=np.float64)
        intrinsics = np.asarray(self.intrinsics, dtype=np.float64)
        depth = np.asarray(self.depth, dtype=np.float32)
        confidence = np.asarray(self.confidence, dtype=np.float32)

        if (
            sim3.shape != (count, 4, 4)
            or intrinsics.shape != (count, 3, 3)
            or depth.ndim != 3
            or depth.shape[0] != count
            or min(depth.shape[1:]) <= 0
            or confidence.shape != depth.shape
        ):
            raise ValueError("Dense anchor geometry and raster populations differ")

        for matrix in sim3:
            state = CanonicalSimilarity3.from_matrix(matrix)
            if not np.allclose(matrix, state.matrix(), atol=1e-7, rtol=0):
                raise ValueError("Dense anchor matrices must encode proper Sim(3)")

        if (
            not np.isfinite(intrinsics).all()
            or np.any(intrinsics[:, (0, 1), (0, 1)] <= 0)
            or not np.array_equal(intrinsics, np.broadcast_to(intrinsics[0], intrinsics.shape))
            or not np.allclose(intrinsics[:, 2], (0., 0., 1.), atol=1e-9, rtol=0)
        ):
            raise ValueError("Dense anchors require one shared valid camera")

        if any(
            not np.isfinite(array).all() or np.any(array <= 0)
            for array in (depth, confidence)
        ):
            raise ValueError("Dense anchor depth and confidence must be finite and positive")

        values = dict(
            anchor_ids=anchors,
            sim3=sim3,
            intrinsics=intrinsics,
            depth=depth,
            confidence=confidence,
            solver_stats=self.solver_stats,
        )

        for name, value in values.items():
            object.__setattr__(self, name, immutable_handoff(value))


@dataclass
class GeometryState:
    """Shared rotation, translation and log-scale state for dense geometry."""

    rotations: np.ndarray
    positions: np.ndarray
    log_scales: np.ndarray

    def arrays(self):
        return vars(self)

    def matrices(self):
        result = np.tile(np.eye(4), (len(self.positions), 1, 1))
        result[:, :3, :3] = np.exp(self.log_scales)[:, None, None] * self.rotations
        result[:, :3, 3] = self.positions
        return result

    @classmethod
    def from_matrices(cls, matrices):
        matrices = np.asarray(matrices, dtype=float)
        scales = np.cbrt(np.linalg.det(matrices[:, :3, :3]))

        if not np.isfinite(matrices).all() or np.any(scales <= 0):
            raise ValueError('finite positive Sim3 inputs required')

        return cls(
            matrices[:, :3, :3] / scales[:, None, None],
            matrices[:, :3, 3].copy(),
            np.log(scales),
        )

    def retract(self, step):
        step = np.asarray(step).reshape(-1, 7)

        return GeometryState(
            self.rotations @ Rotation.from_rotvec(step[:, 3:6]).as_matrix(),
            self.positions + step[:, :3],
            self.log_scales + step[:, 6],
        )


def tensor_skew(x):
    zero = torch.zeros_like(x[..., 0])
    a, b, c = x.unbind(-1)

    return torch.stack(
        (zero, -c, b, c, zero, -a, -b, a, zero),
        -1,
    ).reshape(x.shape[:-1] + (3, 3))


@dataclass
class SharedFocalState(GeometryState):
    # Log ratios relative to the fixed seed K, not absolute focal lengths.
    log_focal_ratios: np.ndarray

    def retract(self, step):
        step = np.asarray(step)
        geometry = GeometryState(self.rotations, self.positions, self.log_scales)
        updated = geometry.retract(step[:-2])

        return SharedFocalState(
            **updated.arrays(),
            log_focal_ratios=self.log_focal_ratios + step[-2:],
        )


def project_rotation(matrix):
    u, _, vt = np.linalg.svd(matrix)
    sign = np.ones(matrix.shape[:-2] + (3,))
    sign[..., -1] = np.linalg.det(u @ vt)

    return (u * sign[..., None, :]) @ vt


def validate_cameras(cameras):
    cameras = np.asarray(cameras)

    if (
        cameras.shape[-2:] != (3, 3)
        or not np.isfinite(cameras).all()
        or np.any(cameras[..., [0, 1], [0, 1]] <= 0)
        or not np.all(cameras[..., 2, :] == [0, 0, 1])
        or np.any(cameras[..., 0, 1] != 0)
        or np.any(cameras[..., 1, 0] != 0)
    ):
        raise ValueError('finite positive pinhole cameras required')


QUERY_OBSERVATION_FIELDS = (
    'frame_ids',
    'rope_positions',
    'poses',
    'intrinsics',
    'depth',
    'depth_conf',
)


def completed_dense_jobs(dense_state: CompletedDenseState, final_graph):
    """Select final authoritative dense queries from the joined memory state."""
    owners = {
        edge['owner'] for edge in final_graph['edges'] if edge['class'] == 'loop'
    }

    if owners != set(dense_state.final_loop_owners):
        raise ValueError('prefix membership differs from the final authoritative graph')

    jobs = [
        job
        for job in dense_state.jobs
        if job['sequential'] or owners.intersection(job.get('owners', ()))
    ]

    if {job['index'] for job in jobs} != set(dense_state.active_query_indices):
        raise ValueError('active query population mismatch')

    if any(job.get('status') != 'complete' for job in jobs):
        raise ValueError('active query lacks a completed dense observation')

    represented = {owner for job in jobs for owner in job.get('owners', ())}

    if not owners <= represented:
        raise ValueError('accepted loop lacks its dense observation')

    return jobs


def validate_query_observation(observation, frame_ids):
    """Validate query identity and metadata without expanding pixel geometry."""
    if not np.array_equal(observation['frame_ids'], frame_ids):
        raise ValueError('prediction frame identity/order mismatch')

    count = len(frame_ids)

    if not np.array_equal(observation['rope_positions'], np.arange(count)):
        raise ValueError('prediction local RoPE identity mismatch')

    depth = np.asarray(observation['depth'])
    conf = np.asarray(observation['depth_conf'])
    poses = np.asarray(observation['poses'])
    cameras = np.asarray(observation['intrinsics'])

    if (
        depth.ndim != 4
        or depth.shape[0] != count
        or depth.shape[-1] != 1
        or conf.shape != depth.shape[:-1]
        or poses.shape != (count, 4, 4)
        or cameras.shape != (count, 3, 3)
    ):
        raise ValueError('prediction frame/raster shape mismatch')

    validate_cameras(cameras)

    if not np.isfinite(poses).all():
        raise ValueError('undefined predicted poses')

    return depth, conf, poses, cameras


def immutable_query_observation(prediction, frame_ids, *, freeze_prediction=False):
    """Retain the unmodified dense maps for the canonical EOS GPU handoff."""
    result = {key: prediction[key] for key in QUERY_OBSERVATION_FIELDS}

    validate_query_observation(result, frame_ids)

    for array in result.values():
        if not isinstance(array, np.ndarray):
            raise ValueError('resident query fields must be NumPy arrays')

        array.setflags(write=False)

    if freeze_prediction:
        # Retained fields were frozen above; preserve extra predictor-array
        # ownership without setting their readonly flags a second time.
        for key, array in prediction.items():
            if key not in result and isinstance(array, np.ndarray):
                array.setflags(write=False)

    return result


def query_alignment(local, target):
    rotation_sum = np.sum(
        target[:, :3, :3] @ local[:, :3, :3].transpose(0, 2, 1),
        axis=0,
    )
    rotation = project_rotation(rotation_sum)

    rotated = local[:, :3, 3] @ rotation.T
    x = rotated - rotated.mean(axis=0)
    y = target[:, :3, 3] - target[:, :3, 3].mean(axis=0)
    denominator = np.sum(x * x)

    scale = np.sum(x * y) / denominator if denominator > 0 else 1.
    if scale <= 0:
        scale = max(float(np.sqrt(np.sum(y * y) / denominator)), 1e-12)

    result = np.eye(4)
    result[:3, :3] = scale * rotation
    result[:3, 3] = target[:, :3, 3].mean(axis=0) - scale * rotated.mean(axis=0)
    return result


@contextmanager
def _cuda_preparation_phase(device):
    """Synchronize the device before and after one CUDA preparation phase."""
    torch.cuda.synchronize(device)

    try:
        yield
    finally:
        torch.cuda.synchronize(device)


def prepare_dense_gpu(
    ids,
    poses,
    jobs,
    load,
    seed,
    *,
    device,
    min_confidence=1.,
):
    """Prepare CUDA FP32 factors using finite confidence >= min_confidence."""
    if not np.isfinite(min_confidence) or min_confidence < 1:
        raise ValueError('min_confidence must be finite and at least 1')

    target = torch.device(device)

    if target.type != 'cuda':
        raise ValueError('GPU dense preparation requires a CUDA device')

    ids = np.asarray(ids)
    poses = np.asarray(poses)
    n = len(ids)

    if (
        not n
        or len(set(ids)) != n
        or poses.shape != (n, 4, 4)
        or not np.isfinite(poses).all()
    ):
        raise ValueError('undefined anchor initialization')

    rotations = poses[:, :3, :3]

    np.testing.assert_allclose(
        rotations.transpose(0, 2, 1) @ rotations,
        np.broadcast_to(np.eye(3), (n, 3, 3)),
        atol=1e-6,
    )

    if np.any(np.linalg.det(rotations) <= 0):
        raise ValueError('anchor initialization must contain SE3 rotations')

    jobs = sorted(jobs, key=lambda job: (not job['sequential'], job['index']))

    if not jobs or not jobs[0]['sequential']:
        raise ValueError('first query scale gauge requires a sequential query')

    lookup = {int(frame): index for index, frame in enumerate(ids)}

    try:
        indices = [[lookup[frame] for frame in job['frame_ids']] for job in jobs]
    except KeyError as exc:
        raise ValueError('query frame identity outside anchor population') from exc

    first = np.concatenate(indices)
    second = np.repeat(
        np.arange(n, n + len(jobs)),
        [len(value) for value in indices],
    )

    coverage = np.bincount(first, minlength=n)
    choices = np.full(n, -1)
    distances = np.full(n, np.inf)
    for query, job in enumerate(jobs):
        if job['sequential']:
            for slot, anchor in enumerate(indices[query]):
                distance = abs(slot - (len(indices[query]) - 1) / 2)
                if distance < distances[anchor]:
                    choices[anchor] = query
                    distances[anchor] = distance

    if np.any(choices < 0):
        raise ValueError('sequential queries do not cover every anchor')

    seed_depth, _, _, seed_cameras = validate_query_observation(seed, seed['frame_ids'])

    if len(seed['frame_ids']) != 8 or not np.array_equal(seed['frame_ids'], ids[:8]):
        raise ValueError('camera seed must be the eight structural anchors')

    height, width = seed_depth.shape[1:3]
    pixels = height * width

    seed_k = np.median(seed_cameras, axis=0)
    seed_k[0, 2] = width / 2
    seed_k[1, 2] = height / 2

    validate_cameras(seed_k)

    observations = []
    alignments = []
    scales = []
    for query, job in enumerate(jobs):
        observation = load(job)

        depth, _, local_poses, _ = validate_query_observation(
            observation, job['frame_ids']
        )

        if depth.shape[1:3] != (height, width):
            raise ValueError('resident query raster mismatch')

        arrays = [
            value
            for value in observation.values()
            if isinstance(value, np.ndarray)
        ]

        if any(value.flags.writeable for value in arrays):
            raise ValueError('resident query must contain immutable arrays')

        alignment = query_alignment(local_poses, poses[indices[query]])
        scale = np.cbrt(np.linalg.det(alignment[:3, :3]))

        observations.append(observation)
        alignments.append(alignment)
        scales.append(scale)

    rows = len(first)

    with torch.cuda.device(target):
        with _cuda_preparation_phase(target):
            yy, xx = torch.meshgrid(
                torch.arange(height, device=target, dtype=torch.float32),
                torch.arange(width, device=target, dtype=torch.float32),
                indexing='ij',
            )
            pixel = torch.stack(
                (
                    xx.reshape(-1),
                    yy.reshape(-1),
                    torch.ones(pixels, device=target, dtype=torch.float32),
                ),
                dim=-1,
            )

            factor_depth = torch.empty(
                (rows, pixels), device=target, dtype=torch.float32
            )
            factor_camera = torch.empty(
                (rows, 21), device=target, dtype=torch.float32
            )
            confidence_logs = torch.empty(
                (rows, pixels), device=target, dtype=torch.float32
            )
            valid_counts = torch.empty(
                (rows,), device=target, dtype=torch.float32
            )

            offset = 0
            for query, observation in enumerate(observations):
                count = len(indices[query])
                end = offset + count

                depth = torch.tensor(
                    observation['depth'], device=target, dtype=torch.float32
                ).reshape(count, pixels)
                confidence = torch.tensor(
                    observation['depth_conf'], device=target, dtype=torch.float32
                ).reshape(count, pixels)
                cameras = torch.tensor(
                    observation['intrinsics'], device=target, dtype=torch.float32
                )
                local_poses = torch.tensor(
                    observation['poses'], device=target, dtype=torch.float32
                )

                inverse_cameras = torch.linalg.inv(cameras)
                rays = pixel @ inverse_cameras.transpose(-1, -2)
                camera_points = rays * depth[..., None]
                points = (
                    camera_points @ local_poses[:, :3, :3].transpose(-1, -2)
                    + local_poses[:, None, :3, 3]
                )

                lengths = torch.linalg.vector_norm(camera_points, dim=-1)

                keep = (
                    torch.isfinite(points).all(dim=-1)
                    & torch.isfinite(lengths)
                    & (lengths > 0)
                    & torch.isfinite(depth)
                    & (depth > 0)
                    & torch.isfinite(confidence)
                    & (confidence >= min_confidence)
                )

                valid_counts[offset:end] = keep.sum(dim=1, dtype=torch.float32)
                factor_depth[offset:end] = torch.where(
                    keep, depth, torch.ones_like(depth)
                )
                factor_camera[offset:end] = torch.cat(
                    (
                        inverse_cameras.reshape(count, 9),
                        local_poses[:, :3, :3].reshape(count, 9),
                        local_poses[:, :3, 3],
                    ),
                    dim=1,
                )
                confidence_logs[offset:end] = torch.where(
                    keep, torch.log(confidence), torch.zeros_like(confidence)
                )
                offset = end

        with _cuda_preparation_phase(target):
            divisors = torch.tensor(
                pixels * coverage[first], device=target, dtype=torch.float32
            ).unsqueeze(1)
            confidence_logs.div_(divisors)
            weights = confidence_logs
            del confidence_logs

            mass = (valid_counts / divisors.squeeze(1)).sum()
            del valid_counts

            log_mass = weights.sum()
            mean = torch.where(
                mass > 0, log_mass / mass, torch.zeros_like(log_mass)
            )
            if bool(mean > 0):
                weights.div_(mean)
            else:
                weights.zero_()

            reference_rows = np.full(n, -1, dtype=np.int64)
            offset = 0
            for query, current in enumerate(indices):
                for slot, anchor in enumerate(current):
                    if choices[anchor] == query:
                        reference_rows[anchor] = offset + slot

                offset += len(current)

            if np.any(reference_rows < 0):
                raise ValueError('reference query row is undefined')

            reference = torch.tensor(reference_rows, device=target, dtype=torch.long)
            reference_scale = torch.tensor(
                [scales[choices[anchor]] for anchor in range(n)],
                device=target,
                dtype=torch.float32,
            ).unsqueeze(1)

            log_depth = factor_depth[reference]
            log_depth.mul_(reference_scale)
            log_depth.log_()

            seed_inverse = torch.linalg.inv(
                torch.tensor(seed_k, device=target, dtype=torch.float32)
            )
            ray_grid = pixel @ seed_inverse.transpose(-1, -2)
            anchor_rays = ray_grid.unsqueeze(0).expand(n, -1, -1)

    geometry = GeometryState.from_matrices(np.concatenate((poses, alignments)))
    state = SharedFocalState(**geometry.arrays(), log_focal_ratios=np.zeros(2))

    kwargs = dict(
        points=None,
        lengths=None,
        weights=weights,
        rays=anchor_rays,
        compact_depth=factor_depth,
        compact_camera=factor_camera,
        compact_width=width,
        first=first,
        second=second,
        anchors=n,
        windows=len(jobs),
    )

    return kwargs, state, log_depth, seed_k


def collect_anchor_depth_observations(frame_ids, anchor_ids, tracking_frames):
    """Borrow owner depth and canonical-anchor confidence until completion."""
    frames = tuple(map(int, frame_ids))
    anchors = tuple(map(int, anchor_ids))

    if tuple(tracking_frames) != frames or not anchors or len(set(anchors)) != len(anchors):
        raise ValueError('anchor depth tracking population differs from trajectory')

    positions = {frame_id: i for i, frame_id in enumerate(frames)}

    if any(anchor not in positions for anchor in anchors):
        raise ValueError('anchor depth identity differs from trajectory')

    owners = []
    for index, anchor in enumerate(anchors):
        next_position = (
            positions[anchors[index + 1]]
            if index + 1 < len(anchors) else len(frames)
        )
        if positions[anchor] + 1 < next_position:
            owners.append(anchor)

    raster = tracking_frames[frames[0]].depth.shape
    anchor_confidence = []
    for anchor in anchors:
        observation = tracking_frames[anchor]

        if (
            observation.frame_id != anchor
            or observation.depth.shape != raster
            or observation.confidence.shape != raster
        ):
            raise ValueError(f'anchor depth observation mismatch for frame {anchor}')

        anchor_confidence.append(observation.confidence)

    depth = []
    confidence = []
    for anchor in owners:
        observation = tracking_frames[anchor]

        if (
            observation.frame_id != anchor
            or observation.depth.shape != raster
            or observation.confidence.shape != raster
        ):
            raise ValueError(f'anchor depth observation mismatch for frame {anchor}')

        depth.append(observation.depth)
        confidence.append(observation.confidence)

    return {
        "frame_ids": np.asarray(frames, dtype=np.int64),
        "anchor_ids": np.asarray(anchors, dtype=np.int64),
        "owner_ids": np.asarray(owners, dtype=np.int64),
        "raster": raster,
        "depth": tuple(depth),
        "confidence": tuple(confidence),
        "anchor_confidence": tuple(anchor_confidence),
    }
