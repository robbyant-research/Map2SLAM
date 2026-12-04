"""Stage 3 mini-window forward and directional reprojection verification.

For a retrieved query/history pair, run a fresh two-frame LingBot-Map
forward over cached block-23 DINO features. With verification enabled,
``estimate_fmin_cascade_features`` requires both directional scores to meet
its threshold (0.40 by default). Successful output includes measurement
arrays and native endpoint cameras for direct Sim(3) loop registration.
Each mini-window starts from an empty model context.
"""

from __future__ import annotations

from contextlib import nullcontext
import math
import time

import numpy as np
from map2slam.inference.encoder import PrecomputedPatchEmbed


def validate_directional_score(score):
    if not np.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("verification requires finite directional scores in [0, 1]")


class TwoFrameMiniWindowEstimator:
    """Stage 3 mini-window forward + production CPU f_min cascade.

    The model handle is held by reference; lifecycle ownership belongs to
    the orchestrator. The estimator resets the model's KV cache before
    each call so successive Stage 3 inferences don't bleed context.

    Successful output carries NumPy ``pose_enc`` [2,9], ``depth`` and
    ``depth_conf`` [2,H,W], plus native ``intrinsics`` [2,3,3] ordered as
    query then historical match. The pipeline forwards these arrays to the
    direct Sim3 measurement consumer. Rejections retain scores, camera
    diagnostics and stage timings, with measurement arrays set to None.
    """

    def __init__(
        self,
        model,
        device: str = "cuda",
        *,
        relative_depth_error_threshold: float = 0.10,
    ) -> None:
        from map2slam.inference.lingbot import remove_fresh_global_cache

        self.model = model
        self.device = device

        self.relative_depth_error_threshold = float(relative_depth_error_threshold)
        if (
            not math.isfinite(self.relative_depth_error_threshold)
            or self.relative_depth_error_threshold <= 0
        ):
            raise ValueError("Relative depth error threshold must be positive finite")

        aggregator = getattr(self.model, "aggregator", None)
        if aggregator is None or not hasattr(aggregator, "patch_embed"):
            raise ValueError("cached-feature estimator requires patch_embed")

        if isinstance(aggregator.patch_embed, PrecomputedPatchEmbed):
            self._patch_bridge = aggregator.patch_embed
        else:
            self._patch_bridge = PrecomputedPatchEmbed().to(self.device)
            aggregator.patch_embed = self._patch_bridge
        self._fresh_hooks = remove_fresh_global_cache(self.model)

        # Camera values vary per mini-window; only pixel grids are reusable.
        self._reprojection_workspaces: dict[tuple[int, int], tuple[object, object]] = {}

    def estimate_fmin_cascade_features(
        self,
        feature_a: "object",
        feature_b: "object",
        image_hw: tuple[int, int],
        *,
        verification_threshold: float = 0.40,
        verification_enabled: bool = True,
    ) -> dict[str, object]:
        """Run the native-camera CPU cascade over fresh cached-feature output.

        Test historical-to-query consistency first, then query-to-history.
        Rejected pairs do not copy confidence or expose measurement arrays.
        Disabling the gate retains both scores and measurement arrays.
        """
        threshold = float(verification_threshold)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("verification_threshold must be in [0, 1]")

        timing = {
            "forward": 0.0,
            "d2h_pose_depth": 0.0,
            "f_ba_cpu": 0.0,
            "f_ab_cpu": 0.0,
            "pass_materialize": 0.0,
        }

        started = time.perf_counter()
        pose_enc, depth, depth_conf = self._forward_two_frame_features(
            feature_a,
            feature_b,
            image_hw,
        )
        timing["forward"] = time.perf_counter() - started

        return self._finish_fmin_cascade(
            pose_enc,
            depth,
            depth_conf,
            threshold=threshold,
            timing=timing,
            verification_enabled=verification_enabled,
        )

    def _finish_fmin_cascade(
        self,
        pose_enc: "object",
        depth: "object",
        depth_conf: "object",
        *,
        threshold: float,
        timing: dict[str, float],
        verification_enabled: bool = True,
    ) -> dict[str, object]:
        """Apply the frozen CPU acceptance cascade to one forward result."""
        import numpy as np
        import torch
        from map2slam.inference.lingbot import pose_enc_to_K
        from map2slam.inference.lingbot import pose_enc_to_se3

        started = time.perf_counter()
        pose_elements = int(pose_enc.numel())
        packed = (
            torch.cat(
                (pose_enc.reshape(-1), depth.reshape(-1)),
                dim=0,
            )
            .detach().float().cpu().numpy().astype(np.float32, copy=False)
        )
        pose_np = packed[:pose_elements].reshape(tuple(pose_enc.shape))
        depth_np = packed[pose_elements:].reshape(tuple(depth.shape))
        timing["d2h_pose_depth"] = time.perf_counter() - started

        if (
            pose_np.shape != (2, 9)
            or not np.isfinite(pose_np[:, 7:9]).all()
            or np.any(pose_np[:, 7:9] <= 0)
            or np.any(pose_np[:, 7:9] >= np.pi)
        ):
            raise ValueError("native mini cameras require FOV in (0, pi)")

        cameras = np.stack([pose_enc_to_K(p, depth_np[0].shape) for p in pose_np])
        camera_mode = "mini_per_endpoint_lmap_fov"
        if (
            cameras.shape != (2, 3, 3)
            or not np.isfinite(cameras).all()
            or np.any(cameras[:, (0, 1), (0, 1)] <= 0)
        ):
            raise ValueError("mini cameras must be finite [2,3,3] with positive focal lengths")

        K_a, K_b = cameras
        T_a_c2w = pose_enc_to_se3(pose_np[0])
        T_b_c2w = pose_enc_to_se3(pose_np[1])
        T_a_w2c = np.linalg.inv(T_a_c2w)
        T_b_w2c = np.linalg.inv(T_b_c2w)

        workspace_b = self._reprojection_workspace(depth_np[1].shape, K_b)

        started = time.perf_counter()
        f_ba = _reproj_consistency_one_way(
            depth_src=depth_np[1],
            T_src_c2w=T_b_c2w,
            depth_dst=depth_np[0],
            T_dst_w2c=T_a_w2c,
            K=K_b,
            K_dst=K_a,
            tol=self.relative_depth_error_threshold,
            workspace=workspace_b,
        )
        timing["f_ba_cpu"] = time.perf_counter() - started
        validate_directional_score(f_ba)

        if verification_enabled and f_ba < threshold:
            return self._cascade_reject(
                f_ab=None,
                f_ba=f_ba,
                f_min=None,
                f_max=None,
                decision_stage="f_ba_short_circuit",
                threshold=threshold,
                timing=timing,
                intrinsics=cameras,
                camera_mode=camera_mode,
            )

        started = time.perf_counter()
        f_ab = _reproj_consistency_one_way(
            depth_src=depth_np[0],
            T_src_c2w=T_a_c2w,
            depth_dst=depth_np[1],
            T_dst_w2c=T_b_w2c,
            K=K_a,
            K_dst=K_b,
            tol=self.relative_depth_error_threshold,
            workspace=self._reprojection_workspace(depth_np[0].shape, K_a),
        )
        timing["f_ab_cpu"] = time.perf_counter() - started
        validate_directional_score(f_ab)

        f_min = float(min(f_ab, f_ba))
        f_max = float(max(f_ab, f_ba))
        if verification_enabled and f_ab < threshold:
            return self._cascade_reject(
                f_ab=f_ab,
                f_ba=f_ba,
                f_min=f_min,
                f_max=f_max,
                decision_stage="f_ab_rejected",
                threshold=threshold,
                timing=timing,
                intrinsics=cameras,
                camera_mode=camera_mode,
            )

        started = time.perf_counter()
        depth_conf_np = (
            depth_conf.detach().float().cpu().numpy().astype(
                np.float32,
                copy=False,
            )
        )
        timing["pass_materialize"] = time.perf_counter() - started

        return {
            "pose_enc": pose_np,
            "intrinsics": cameras,
            "camera_mode": camera_mode,
            "depth": depth_np,
            "depth_conf": depth_conf_np,
            "f_ab": float(f_ab),
            "f_ba": float(f_ba),
            "f_min": f_min,
            "f_max": f_max,
            "verification_stat": "f_min",
            "verification_score": f_min,
            "verification_threshold": threshold,
            "verification_enabled": verification_enabled,
            "verification_passed": True,
            "decision_stage": (
                "passed" if verification_enabled else "geometry_gate_disabled"
            ),
            "stage3_timing_s": timing,
        }

    def _clear_model_context(self) -> None:
        if hasattr(self.model, "clean_kv_cache"):
            self.model.clean_kv_cache()


    def _post_dino_two_frame(self, images: "object", tokens: "object") -> dict:
        from map2slam.inference.lingbot import forward_complete_bidirectional

        assert self._patch_bridge is not None

        return forward_complete_bidirectional(
            self.model,
            images,
            tokens,
            self._patch_bridge,
        )

    def _forward_two_frame_features(
        self,
        feature_a: "object",
        feature_b: "object",
        image_hw: tuple[int, int],
    ) -> tuple["object", "object", "object"]:
        """Run one isolated two-frame LMap forward without invoking DINO."""
        import torch

        height, width = (int(image_hw[0]), int(image_hw[1]))
        if height <= 0 or width <= 0:
            raise ValueError(f"invalid two-frame image shape {image_hw}")

        tokens = torch.stack([feature_a, feature_b], dim=0).to(
            device=self.device,
            dtype=torch.float32,
        )
        images = torch.zeros(
            (1, 2, 3, height, width),
            device=self.device,
            dtype=torch.float32,
        )

        self._clear_model_context()

        if hasattr(self.model, "modules"):
            for module in self.model.modules():
                if hasattr(module, "kv_cache_scale_frames"):
                    module.kv_cache_scale_frames = 2

        autocast = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if str(self.device).startswith("cuda")
            else nullcontext()
        )

        with torch.no_grad(), autocast:
            output = self._post_dino_two_frame(images, tokens)

        pose_enc = output["pose_enc"][0]
        raw_depth = output["depth"][0]
        depth = raw_depth.squeeze(-1) if raw_depth.ndim == 4 else raw_depth

        return pose_enc, depth, output["depth_conf"][0]

    def _reprojection_workspace(
        self,
        shape: tuple[int, ...],
        K: "object",
    ) -> tuple["object", "object", float, float, float, float]:
        """Cache only pixel grids; expand the current camera on every call."""
        import numpy as np

        if len(shape) != 2:
            raise ValueError(f"depth must be [H, W], got {shape}")

        height, width = (int(shape[0]), int(shape[1]))
        intrinsics = np.asarray(K, dtype=np.float64)
        key = (height, width)
        workspace = self._reprojection_workspaces.get(key)
        if workspace is None:
            us, vs = np.meshgrid(
                np.arange(width, dtype=np.float32),
                np.arange(height, dtype=np.float32),
                indexing="xy",
            )
            workspace = (
                us.reshape(-1),
                vs.reshape(-1),
            )
            self._reprojection_workspaces[key] = workspace

        return (
            *workspace,
            float(intrinsics[0, 0]),
            float(intrinsics[1, 1]),
            float(intrinsics[0, 2]),
            float(intrinsics[1, 2]),
        )

    @staticmethod
    def _cascade_reject(
        *,
        f_ab: float | None,
        f_ba: float,
        f_min: float | None,
        f_max: float | None,
        decision_stage: str,
        threshold: float,
        timing: dict[str, float],
        intrinsics: object | None = None,
        camera_mode: str | None = None,
    ) -> dict[str, object]:
        return {
            "pose_enc": None,
            "intrinsics": intrinsics,
            "camera_mode": camera_mode,
            "depth": None,
            "depth_conf": None,
            "f_ab": None if f_ab is None else float(f_ab),
            "f_ba": float(f_ba),
            "f_min": None if f_min is None else float(f_min),
            "f_max": None if f_max is None else float(f_max),
            "verification_stat": "f_min",
            "verification_score": None if f_min is None else float(f_min),
            "verification_threshold": threshold,
            "verification_enabled": True,
            "verification_passed": False,
            "decision_stage": decision_stage,
            "stage3_timing_s": timing,
        }


def _reproj_consistency_one_way(
    depth_src,       # [H, W] np.float32
    T_src_c2w,       # [4, 4] np.float64
    depth_dst,       # [H, W] np.float32
    T_dst_w2c,       # [4, 4] np.float64
    K,               # [3, 3]
    tol: float,
    workspace=None,
    *,
    K_dst=None,
) -> float:
    """One-way fraction of source pixels whose predicted depth in dst
    matches dst's actual depth within ``tol`` (relative).

    The denominator counts all positive source-depth pixels, including
    pixels projected outside the destination. Fewer than 50 retained
    projections produces a zero score. The computation uses NumPy on CPU.
    """
    return float(
        reprojection_observations_one_way(
            depth_src=depth_src,
            T_src_c2w=T_src_c2w,
            depth_dst=depth_dst,
            T_dst_w2c=T_dst_w2c,
            K=K,
            tol=tol,
            workspace=workspace,
            K_dst=K_dst,
        )["score"]
    )


def reprojection_observations_one_way(
    depth_src,
    T_src_c2w,
    depth_dst,
    T_dst_w2c,
    K,
    tol: float,
    workspace=None,
    *,
    K_dst=None,
) -> dict[str, object]:
    """Unproject with source K and project with K_dst (shared K if omitted)."""
    import numpy as np

    H, W = depth_src.shape
    H_dst, W_dst = depth_dst.shape
    target_K = K if K_dst is None else K_dst
    if workspace is None:
        us, vs = np.meshgrid(
            np.arange(W, dtype=np.float32),
            np.arange(H, dtype=np.float32),
            indexing="xy",
        )
        us = us.reshape(-1)
        vs = vs.reshape(-1)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    else:
        us, vs, fx, fy, cx, cy = workspace

    d_src = depth_src.reshape(-1)
    valid_src = np.isfinite(d_src) & (d_src > 0)
    if not valid_src.any():
        return {
            "score": 0.0,
            "source_pixels_xy": np.empty((0, 2), dtype=np.float64),
            "target_pixels_xy": np.empty((0, 2), dtype=np.float64),
            "consistent": np.empty((0,), dtype=bool),
            "relative_depth_error": np.empty((0,), dtype=np.float64),
            "valid_source_count": 0,
        }

    d_src = np.where(valid_src, d_src, 0)

    # Unproject src → 3D in src camera frame.
    x = (us - cx) * d_src / fx
    y = (vs - cy) * d_src / fy
    pts_cam_src = np.stack([x, y, d_src, np.ones_like(d_src)], axis=1)   # [HW, 4]

    # Cam_src → world → cam_dst.
    pts_world = (T_src_c2w @ pts_cam_src.T).T               # [HW, 4]
    pts_cam_dst = (T_dst_w2c @ pts_world.T).T               # [HW, 4]

    d_dst_pred = pts_cam_dst[:, 2]
    in_front = np.isfinite(d_dst_pred) & (d_dst_pred > 1e-3)

    u_d = (
        (pts_cam_dst[:, 0] / np.clip(d_dst_pred, 1e-6, None)) * target_K[0, 0]
        + target_K[0, 2]
    )
    v_d = (
        (pts_cam_dst[:, 1] / np.clip(d_dst_pred, 1e-6, None)) * target_K[1, 1]
        + target_K[1, 2]
    )

    in_image = (u_d >= 0) & (u_d < W_dst - 1) & (v_d >= 0) & (v_d < H_dst - 1)
    keep = valid_src & in_front & in_image
    if keep.sum() < 50:
        return {
            "score": 0.0,
            "source_pixels_xy": np.empty((0, 2), dtype=np.float64),
            "target_pixels_xy": np.empty((0, 2), dtype=np.float64),
            "consistent": np.empty((0,), dtype=bool),
            "relative_depth_error": np.empty((0,), dtype=np.float64),
            "valid_source_count": int(valid_src.sum()),
        }

    u_d_k = u_d[keep]
    v_d_k = v_d[keep]
    d_pred_k = d_dst_pred[keep]

    # Bilinear sample dst depth at (u_d, v_d).
    u0 = np.floor(u_d_k).astype(np.int32)
    v0 = np.floor(v_d_k).astype(np.int32)
    u1 = u0 + 1
    v1 = v0 + 1
    du = u_d_k - u0
    dv = v_d_k - v0
    with np.errstate(invalid="ignore"):
        d_sample = (
            depth_dst[v0, u0] * (1 - du) * (1 - dv)
            + depth_dst[v0, u1] * du * (1 - dv)
            + depth_dst[v1, u0] * (1 - du) * dv
            + depth_dst[v1, u1] * du * dv
        )
    valid_dst = np.isfinite(d_sample) & (d_sample > 0)
    if not valid_dst.any():
        return {
            "score": 0.0,
            "source_pixels_xy": np.stack((us[keep], vs[keep]), axis=1),
            "target_pixels_xy": np.stack((u_d_k, v_d_k), axis=1),
            "consistent": np.zeros(len(u_d_k), dtype=bool),
            "relative_depth_error": np.full(len(u_d_k), np.inf),
            "valid_source_count": int(valid_src.sum()),
        }

    rel_err = np.full(d_sample.shape, np.inf)
    sample = d_sample[valid_dst]
    rel_err[valid_dst] = np.abs(d_pred_k[valid_dst] - sample) / np.clip(sample, 1e-6, None)
    consistent = (rel_err < tol) & valid_dst

    return {
        "score": float(consistent.sum()) / float(valid_src.sum()),
        "source_pixels_xy": np.stack((us[keep], vs[keep]), axis=1),
        "target_pixels_xy": np.stack((u_d_k, v_d_k), axis=1),
        "consistent": consistent,
        "relative_depth_error": rel_err,
        "valid_source_count": int(valid_src.sum()),
    }
