"""Projective anchor selection, inverse-depth overlap and frontend alignment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


ANCHOR_MOTION_THRESHOLD = 0.075


@torch.no_grad()
def projective_mean_flow(
    depth_ref: torch.Tensor,
    K_ref: np.ndarray,
    T_ref_c2w: np.ndarray,
    T_cur_c2w: np.ndarray,
    K_cur: np.ndarray | None = None,
    stride: int = 8,
    min_depth: float = 1e-3,
) -> float:
    """Return mean Map reprojection displacement normalized by image W/H.

    Each point contributes sqrt((du/W)^2 + (dv/H)^2), with equal weight.
    Positive-depth projections outside the image remain in the population.
    """
    if depth_ref.dim() != 2:
        raise ValueError(f"expected [H, W] depth, got {tuple(depth_ref.shape)}")

    height, width = depth_ref.shape[-2:]
    K_cur = K_ref if K_cur is None else K_cur
    device = depth_ref.device

    depth = depth_ref[::stride, ::stride].float()
    vs, us = torch.meshgrid(
        torch.arange(0, height, stride, device=device, dtype=torch.float32),
        torch.arange(0, width, stride, device=device, dtype=torch.float32),
        indexing="ij",
    )

    valid = depth > min_depth
    if int(valid.sum()) < 8:
        return 0.0

    u0, v0, z0 = us[valid], vs[valid], depth[valid]
    K_ref_t = torch.as_tensor(np.asarray(K_ref), dtype=torch.float32, device=device)
    K_cur_t = torch.as_tensor(np.asarray(K_cur), dtype=torch.float32, device=device)
    relative = np.linalg.inv(np.asarray(T_cur_c2w, dtype=np.float64)) @ np.asarray(
        T_ref_c2w, dtype=np.float64
    )
    rotation = torch.as_tensor(
        relative[:3, :3], dtype=torch.float32, device=device
    )
    translation = torch.as_tensor(
        relative[:3, 3], dtype=torch.float32, device=device
    )

    x = (u0 - K_ref_t[0, 2]) / K_ref_t[0, 0] * z0
    y = (v0 - K_ref_t[1, 2]) / K_ref_t[1, 1] * z0
    points = torch.stack([x, y, z0], dim=-1) @ rotation.T + translation
    z1 = points[:, 2]
    front = z1 > min_depth
    if int(front.sum()) < 8:
        return 0.0

    u1 = points[front, 0] / z1[front] * K_cur_t[0, 0] + K_cur_t[0, 2]
    v1 = points[front, 1] / z1[front] * K_cur_t[1, 1] + K_cur_t[1, 2]

    scale_h = 1.0 / float(height)
    scale_w = 1.0 / float(width)
    du = (u1 - u0[front]) * scale_w
    dv = (v1 - v0[front]) * scale_h

    return float(torch.sqrt(du * du + dv * dv).mean())


def selects_anchor(
    flow: float,
    threshold: float = ANCHOR_MOTION_THRESHOLD,
) -> bool:
    """The sole production anchor decision: strict projective flow threshold."""
    flow = float(flow)
    threshold = float(threshold)

    if not np.isfinite(flow) or not np.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("flow and positive threshold must be finite")

    return flow > threshold


def apply_sim3(
    pose_c2w_local: np.ndarray,
    depth_local: np.ndarray | None,
    sim3: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Lift one SE(3) pose and optional depth map through a Sim(3) gauge."""
    pose = np.asarray(pose_c2w_local, dtype=np.float64)
    transform = np.asarray(sim3, dtype=np.float64)

    if pose.shape != (4, 4) or transform.shape != (4, 4):
        raise ValueError("pose and Sim(3) must both be [4, 4]")

    scale = float(np.cbrt(np.linalg.det(transform[:3, :3])))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("Sim(3) scale must be positive")

    rotation = transform[:3, :3] / scale
    lifted = np.eye(4, dtype=np.float64)
    lifted[:3, :3] = rotation @ pose[:3, :3]
    lifted[:3, 3] = transform[:3, :3] @ pose[:3, 3] + transform[:3, 3]

    depth = (
        None
        if depth_local is None
        else np.ascontiguousarray(np.asarray(depth_local) * scale)
    )

    return lifted, depth


def pose_c2a(frame_pose_c2w: np.ndarray, anchor_pose_c2w: np.ndarray) -> np.ndarray:
    """Relative measurement mapping frame-camera coordinates to anchor."""
    return np.linalg.inv(np.asarray(anchor_pose_c2w, dtype=np.float64)) @ np.asarray(
        frame_pose_c2w, dtype=np.float64
    )


@dataclass(frozen=True)
class DenseInverseDepthInitialization:
    """Positive additive inverse depth plus the original LMap-valid mask."""

    inverse_depth: np.ndarray
    valid_mask: np.ndarray

    def __post_init__(self) -> None:
        inverse_depth = np.asarray(self.inverse_depth, dtype=np.float64)
        valid = np.asarray(self.valid_mask, dtype=np.bool_)

        if not np.all(np.isfinite(inverse_depth)):
            raise ValueError("inverse_depth must be finite")

        if inverse_depth.shape != valid.shape:
            raise ValueError("inverse_depth and valid_mask shapes differ")

        if np.any(inverse_depth <= 0.0):
            raise ValueError("inverse depth must remain positive")

        inverse_depth = inverse_depth.copy()
        valid = valid.copy()
        inverse_depth.setflags(write=False)
        valid.setflags(write=False)

        object.__setattr__(self, "inverse_depth", inverse_depth)
        object.__setattr__(self, "valid_mask", valid)


def initialize_additive_inverse_depth(
    lmap_depth: np.ndarray,
    *,
    minimum_inverse_depth: float = 1e-4,
    maximum_inverse_depth: float = 10.0,
) -> DenseInverseDepthInitialization:
    """Initialize positive additive inverse depth without a log-state alias."""
    depth = np.asarray(lmap_depth, dtype=np.float64)

    if depth.ndim != 2:
        raise ValueError("LMap depth must have shape [H,W]")

    if not (
        np.isfinite(minimum_inverse_depth)
        and np.isfinite(maximum_inverse_depth)
        and 0.0 < minimum_inverse_depth < maximum_inverse_depth
    ):
        raise ValueError("inverse-depth bounds are invalid")

    valid = np.isfinite(depth) & (depth > 0.0)
    if not np.any(valid):
        raise ValueError("LMap depth contains no valid pixel")

    inverse_depth = np.empty_like(depth)
    inverse_depth[valid] = 1.0 / depth[valid]
    if not np.all(valid):
        inverse_depth[~valid] = float(np.median(inverse_depth[valid]))

    inverse_depth = np.clip(
        inverse_depth,
        minimum_inverse_depth,
        maximum_inverse_depth,
    )

    return DenseInverseDepthInitialization(inverse_depth, valid)


def estimate_overlap_log_scale(
    current_inverse_depth: np.ndarray,
    current_valid: np.ndarray,
    canonical_inverse_depth: np.ndarray,
    canonical_valid: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Estimate one window scale from shared-anchor inverse-depth ratios."""
    current = np.asarray(current_inverse_depth, dtype=np.float64)
    current_mask = np.asarray(current_valid, dtype=bool)
    canonical = np.asarray(canonical_inverse_depth, dtype=np.float64)
    canonical_mask = np.asarray(canonical_valid, dtype=bool)

    if (
        current.ndim != 3
        or current.shape != current_mask.shape
        or current.shape != canonical.shape
        or current.shape != canonical_mask.shape
        or current.shape[0] == 0
    ):
        raise ValueError(
            "overlap inverse-depth arrays must be matching nonempty [N,H,W]"
        )

    if np.any(current <= 0.0) or np.any(canonical <= 0.0):
        raise ValueError("overlap inverse depth must be positive")

    ratios = []
    for index in range(current.shape[0]):
        common = current_mask[index] & canonical_mask[index]
        if not np.any(common):
            raise ValueError("window overlap has no common valid depth")

        ratios.append(
            float(
                np.median(
                    np.log(current[index][common])
                    - np.log(canonical[index][common])
                )
            )
        )

    ratio_array = np.asarray(ratios, dtype=np.float64)
    return float(np.median(ratio_array)), ratio_array


def _intrinsics_from_pose_fov(
    pose_enc: np.ndarray,
    image_hw: tuple[int, int],
) -> np.ndarray:
    """Convert lingbot-map's per-frame FOV pair into camera intrinsics."""
    pose = np.asarray(pose_enc, dtype=np.float64).reshape(-1)

    if pose.shape != (9,):
        raise ValueError(f"pose_enc must be [9], got {pose.shape}")

    height, width = map(int, image_hw)
    fov_h, fov_w = float(pose[7]), float(pose[8])

    if not 0.0 < fov_h < np.pi or not 0.0 < fov_w < np.pi:
        raise ValueError(f"invalid pose FOV ({fov_h}, {fov_w})")

    fy = (height / 2.0) / np.tan(fov_h / 2.0)
    fx = (width / 2.0) / np.tan(fov_w / 2.0)

    return np.array(
        [
            [fx, 0.0, width / 2.0],
            [0.0, fy, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
