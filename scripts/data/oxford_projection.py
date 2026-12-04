"""Project Oxford Spires TLS maps into rectified cam0 images.

Adapted from the LingBot-Map Oxford preprocessor and iralab visibility filter.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _visibility_extension():
    from torch.utils.cpp_extension import load

    source = Path(__file__).parent / "points_visibility"
    files = ("visibility.cpp", "visibility_kernel.cu", "frustum_cull.cu")
    return load(
        name="map2slam_oxford_visibility",
        sources=[str(source / name) for name in files],
        verbose=False,
    )


def select_tls_source(root, sequence, resolution="1cm"):
    site = sequence[11:].rsplit("-", 1)[0]
    directory = Path(root) / "ground_truth_map" / site
    candidates = (
        f"merged-cloud-{resolution}.pcd",
        f"merged-cloud-{resolution}-without-color.pcd",
        f"merged-clouds-{resolution}.pcd",
        f"merged-clouds-{resolution}-no-colour.pcd",
        f"merged-cloud-{resolution}.ply",
    )
    for name in candidates:
        path = directory / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"No {resolution} TLS map under {directory}")


def frustum_cull_and_project(
    pts_world, C2W, fx, fy, cx, cy, W, H, near_plane=0.1, far_plane=200.0, pts_gpu=None,
):
    """Return camera Z and the nearest TLS point ID per pixel (0 and -1 if empty)."""
    world_to_camera = np.linalg.inv(C2W).astype(np.float32)
    rotation = world_to_camera[:3, :3]
    translation = world_to_camera[:3, 3]
    if pts_gpu is not None:
        import torch

        with torch.cuda.device(pts_gpu.device):
            depth, winners = _visibility_extension().frustum_cull(
                pts_gpu, torch.as_tensor(rotation, device=pts_gpu.device),
                torch.as_tensor(translation, device=pts_gpu.device),
                fx, fy, cx, cy, W, H, near_plane, far_plane,
            )
            return depth.cpu().numpy(), winners.cpu().numpy()

    camera = (rotation @ np.asarray(pts_world, dtype=np.float32).T).T + translation
    z = camera[:, 2]
    in_range = (z > near_plane) & (z < far_plane)
    ids = np.flatnonzero(in_range)
    u = (camera[ids, 0] / z[ids] * fx + cx).astype(np.int32)
    v = (camera[ids, 1] / z[ids] * fy + cy).astype(np.int32)
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    ids = ids[inside]
    pixels = v[inside].astype(np.int64) * W + u[inside]

    depth = np.zeros((H, W), dtype=np.float32)
    winners = np.full((H, W), -1, dtype=np.int32)
    if len(ids):
        # The CUDA packed key orders equal-depth candidates by original point ID.
        order = np.lexsort((ids, z[ids], pixels))
        first = order[np.r_[True, np.diff(pixels[order]) != 0]]
        depth.flat[pixels[first]] = z[ids[first]]
        winners.flat[pixels[first]] = ids[first]
    return depth, winners


def apply_visibility_filter(
    depth_map, fx, fy, cx, cy, threshold=2.5, radius=20, *, device="cpu",
):
    """Remove occlusions using the maximum view-direction cosine in each quadrant."""
    if device != "cpu":
        import torch

        with torch.cuda.device(device):
            depth = torch.as_tensor(depth_map, dtype=torch.float32, device=device).contiguous()
            intrinsics = depth.new_tensor([fx, fy, cx, cy])
            output = depth.clone()
            height, width = depth.shape
            _visibility_extension().visibility2(
                depth, intrinsics, output, width, height, threshold, radius,
            )
            return output.cpu().numpy()

    depth = np.asarray(depth_map, dtype=np.float32)
    height, width = depth.shape
    rows = np.arange(height, dtype=np.float32)[:, None]
    cols = np.arange(width, dtype=np.float32)[None, :]
    x = (cols - cx) * depth / fx
    y = (rows - cy) * depth / fy
    length = np.sqrt(x * x + y * y + depth * depth)
    length[length == 0] = 1
    toward_x, toward_y, toward_z = -x / length, -y / length, -depth / length
    maxima = np.full((2, 2, height, width), -1, dtype=np.float32)

    # Compare overlapping raster slices. Axis-aligned offsets belong to both quadrants.
    row_radius = min(radius, height - 1)
    col_radius = min(radius, width - 1)
    for dy in range(-row_radius, row_radius + 1):
        center_rows = slice(max(0, -dy), min(height, height - dy))
        neighbor_rows = slice(max(0, dy), min(height, height + dy))
        for dx in range(-col_radius, col_radius + 1):
            center = (center_rows, slice(max(0, -dx), min(width, width - dx)))
            neighbor = (neighbor_rows, slice(max(0, dx), min(width, width + dx)))
            delta_x = x[neighbor] - x[center]
            delta_y = y[neighbor] - y[center]
            delta_z = depth[neighbor] - depth[center]
            norm = np.sqrt(delta_x * delta_x + delta_y * delta_y + delta_z * delta_z)
            valid = (depth[neighbor] > 0) & (norm > 0)
            norm[~valid] = 1
            cosine = (
                delta_x / norm * toward_x[center]
                + delta_y / norm * toward_y[center]
                + delta_z / norm * toward_z[center]
            )
            cosine[~valid] = -1
            for horizontal, x_sign in enumerate((-1, 1)):
                for vertical, y_sign in enumerate((-1, 1)):
                    if dx * x_sign >= 0 and dy * y_sign >= 0:
                        quadrant = maxima[horizontal, vertical][center]
                        np.maximum(quadrant, cosine, out=quadrant)

    output = depth.copy()
    total = maxima[0, 0] + maxima[0, 1] + maxima[1, 0] + maxima[1, 1]
    output[total >= threshold] = 0
    return output


class GroundTruthExporter:
    """Accumulate original TLS points that survive projection in at least one frame."""

    def __init__(self, root, sequence, destination, matrix, image_mask, device, tls_resolution):
        import open3d as o3d

        path = select_tls_source(root, sequence, tls_resolution)
        cloud = o3d.io.read_point_cloud(str(path))
        self.source_points = np.array(cloud.points)
        del cloud
        self.points = self.source_points.astype(np.float32)
        if not len(self.points) or not np.isfinite(self.points).all():
            raise ValueError(f"TLS map must contain finite points: {path}")
        if len(self.points) >= np.iinfo(np.int32).max:
            raise ValueError("TLS map exceeds the projection kernel's int32 point IDs")

        self.points_gpu = None
        if device != "cpu":
            import torch

            if torch.device(device).type != "cuda" or not torch.cuda.is_available():
                raise ValueError("CUDA projection requires CUDA. Use --geometry-device cpu for NumPy.")
            self.points_gpu = torch.from_numpy(self.points).to(device)

        self.intrinsics = (matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2])
        self.image_mask = np.array(image_mask, dtype=bool, copy=True)
        self.image_mask[:20, :] = False
        self.image_mask[-20:, :] = False
        self.image_mask[:, :20] = False
        self.image_mask[:, -20:] = False
        self.device = device
        self.visible = np.zeros(len(self.points), dtype=bool)
        self.destination = Path(destination)
        (self.destination / "valid_masks").mkdir(parents=True)

    def add(self, frame_id, pose):
        import cv2

        height, width = self.image_mask.shape
        valid = np.zeros((height, width), dtype=bool)
        if np.isfinite(pose).all():
            depth, winners = frustum_cull_and_project(
                self.points, pose, *self.intrinsics, width, height,
                near_plane=0.1, far_plane=200.0, pts_gpu=self.points_gpu,
            )
            depth = apply_visibility_filter(
                depth, *self.intrinsics, threshold=2.5, radius=20, device=self.device,
            )
            valid = self.image_mask & (depth > 0)
            self.visible[winners[valid]] = True

        path = self.destination / "valid_masks" / f"{frame_id:06d}.png"
        if not cv2.imwrite(str(path), valid.astype(np.uint8) * 255):
            raise OSError(f"Mask write failed: {path}")

    def finish(self):
        import open3d as o3d

        if not self.visible.any():
            raise ValueError("No visible TLS points. Check calibration, poses, and map coverage.")
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(self.source_points[self.visible])
        path = self.destination / "ground_truth.ply"
        temporary = path.with_suffix(".tmp.ply")
        if not o3d.io.write_point_cloud(str(temporary), cloud, write_ascii=False):
            raise OSError(f"GT cloud write failed: {path}")
        temporary.replace(path)
