"""Render one global scene using only final run keyframes and trajectories."""

from __future__ import annotations

import argparse
import os

import numpy as np


from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from map2slam.evaluation.trajectory import align_points
from map2slam.scene.trajectory import KeyframeResult
from map2slam.io.run import (
    load_keyframes,
    read_trajectory_csv,
    run_artifact,
)
from map2slam.visualization.view import (
    apply_transform,
    canonical_display_transform,
    choose_top_axes,
)


_TURBO_STOPS = np.asarray([
    [0.000000, 0.18995000, 0.07176000, 0.23217000],
    [0.062500, 0.25107000, 0.25237000, 0.63374000],
    [0.125000, 0.27628000, 0.42118000, 0.89123000],
    [0.187500, 0.25862000, 0.57958000, 0.99876000],
    [0.250000, 0.15844000, 0.73551000, 0.92305000],
    [0.312500, 0.09267000, 0.86554000, 0.76230000],
    [0.375000, 0.19659000, 0.94901000, 0.59466000],
    [0.437500, 0.42778000, 0.99419000, 0.38575000],
    [0.500000, 0.64362000, 0.98999000, 0.23356000],
    [0.562500, 0.80473000, 0.92452000, 0.20459000],
    [0.625000, 0.93301000, 0.81236000, 0.22667000],
    [0.687500, 0.99314000, 0.67408000, 0.20348000],
    [0.750000, 0.98360000, 0.49291000, 0.12849000],
    [0.812500, 0.92105000, 0.31489000, 0.05475000],
    [0.875000, 0.81608000, 0.18462000, 0.01809000],
    [0.937500, 0.66449000, 0.08436000, 0.00424000],
    [1.000000, 0.47960000, 0.01583000, 0.01055000],
])


@dataclass(frozen=True)
class ViewBasis:
    right: np.ndarray
    up: np.ndarray
    forward: np.ndarray

    def coordinates(self, points: np.ndarray) -> np.ndarray:
        return np.column_stack(
            (
                points @ self.right,
                points @ self.up,
                points @ self.forward,
            )
        )


class VoxelTree:
    """Logarithmic merge tree backed by Open3D voxel_down_sample()."""

    def __init__(self, voxel_size: float, open3d):
        self.o3d = open3d
        self.voxel_size = voxel_size
        self.levels = []

    def add(self, points: np.ndarray, colors: np.ndarray) -> None:
        if not len(points):
            return

        cloud = self.o3d.geometry.PointCloud()
        cloud.points = self.o3d.utility.Vector3dVector(points)
        cloud.colors = self.o3d.utility.Vector3dVector(colors)

        cloud = cloud.voxel_down_sample(self.voxel_size)

        level = 0
        while True:
            if level == len(self.levels):
                self.levels.append(cloud)
                return

            if self.levels[level] is None:
                self.levels[level] = cloud
                return

            cloud = (self.levels[level] + cloud).voxel_down_sample(
                self.voxel_size
            )

            self.levels[level] = None
            level += 1

    def finish(self, point_cap: int):
        clouds = [cloud for cloud in self.levels if cloud is not None]

        if not clouds:
            raise ValueError("no valid points were reconstructed")

        result = clouds[0]
        for cloud in clouds[1:]:
            result = (result + cloud).voxel_down_sample(self.voxel_size)

        effective = self.voxel_size
        while len(result.points) > point_cap:
            ratio = len(result.points) / point_cap
            candidate = effective * max(1.08, 1.03 * ratio ** (1.0 / 3.0))
            reduced = result.voxel_down_sample(candidate)

            if len(reduced.points) >= len(result.points):
                candidate = effective * 1.25
                reduced = result.voxel_down_sample(candidate)

            result = reduced
            effective = candidate

        return result, effective


def make_view_basis(
    centers: np.ndarray,
    top_down: bool = True,
    top_axes: tuple[int, int] = (0, 2),
) -> ViewBasis:
    right, ground_up = np.eye(3)[list(top_axes)]
    normal = np.cross(right, ground_up)

    if top_down:
        return ViewBasis(right, ground_up, normal)

    ground = centers[:, top_axes] - centers[:, top_axes].mean(axis=0)

    if len(centers) < 2 or np.linalg.norm(ground) == 0:
        horizontal = right.copy()
    else:
        _, _, vt = np.linalg.svd(ground, full_matrices=False)
        horizontal = vt[0, 0] * right + vt[0, 1] * ground_up

    horizontal /= np.linalg.norm(horizontal)

    if horizontal[top_axes[0]] > 0:
        horizontal *= -1

    ground_vertical = np.cross(normal, horizontal)
    up = 0.72 * ground_vertical + 0.42 * normal
    up /= np.linalg.norm(up)
    forward = np.cross(horizontal, up)
    forward /= np.linalg.norm(forward)

    return ViewBasis(horizontal, up, forward)


def roll_view_basis(basis: ViewBasis, degrees: float) -> ViewBasis:
    radians = np.deg2rad(degrees)
    cosine = float(np.cos(radians))
    sine = float(np.sin(radians))

    return ViewBasis(
        right=cosine * basis.right - sine * basis.up,
        up=sine * basis.right + cosine * basis.up,
        forward=basis.forward,
    )


def time_color(fraction: float) -> np.ndarray:
    fraction = float(np.clip(fraction, 0.0, 1.0))

    return np.asarray(
        [
            np.interp(
                fraction,
                _TURBO_STOPS[:, 0],
                _TURBO_STOPS[:, channel],
            )
            for channel in range(1, 4)
        ]
    )


def cumulative_distance_fractions(centers: np.ndarray) -> np.ndarray:
    if not len(centers):
        return np.empty(0, dtype=np.float64)

    distance = np.concatenate(
        (
            np.zeros(1, dtype=np.float64),
            np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1)),
        )
    )

    if distance[-1] <= np.finfo(np.float64).eps:
        return np.linspace(0.0, 1.0, len(centers))
    return distance / distance[-1]


def tone_map_point_colors(
    colors: np.ndarray,
    scale: float,
    gamma: float,
    lift: float,
) -> np.ndarray:
    mapped = np.power(np.clip(colors * scale, 0.0, 1.0), gamma)
    return lift + (1.0 - lift) * mapped


def project_to_pixels(
    points: np.ndarray,
    basis: ViewBasis,
    camera: dict,
    image_size: tuple[int, int],
) -> np.ndarray:
    coordinates = basis.coordinates(points)

    centered = coordinates[:, :2] - np.asarray(camera["center_coordinates"][:2])

    pixels = np.empty_like(centered)
    pixels[:, 0] = (
        (centered[:, 0] - camera["left"])
        / (camera["right"] - camera["left"]) * image_size[0]
    )
    pixels[:, 1] = (
        (camera["top"] - centered[:, 1])
        / (camera["top"] - camera["bottom"]) * image_size[1]
    )

    return pixels


def draw_frusta_overlay(
    image,
    indices: np.ndarray,
    rotations: np.ndarray,
    centers: np.ndarray,
    distance_fractions: np.ndarray,
    scale: float,
    basis: ViewBasis,
    camera: dict,
    line_width: float,
    intrinsics: np.ndarray,
    raster_shape: tuple[int, int],
    antialias: int = 2,
):
    """Draw calibrated projected frusta with screen-space line widths."""
    from PIL import Image, ImageDraw

    image_size = image.size
    overlay = Image.new(
        "RGBA",
        (image_size[0] * antialias, image_size[1] * antialias),
        (0, 0, 0, 0),
    )
    draw = ImageDraw.Draw(overlay)
    width = max(1, int(round(line_width * antialias)))

    height, raster_width = raster_shape
    corners = np.asarray(
        [
            [0, 0, 1],
            [raster_width - 1, 0, 1],
            [raster_width - 1, height - 1, 1],
            [0, height - 1, 1],
        ]
    )

    for slot in indices:
        rays = corners @ np.linalg.inv(intrinsics[slot]).T
        local = np.vstack((np.zeros((1, 3)), rays * scale))
        world = local @ rotations[slot].T + centers[slot]

        pixels = project_to_pixels(world, basis, camera, image_size) * antialias
        pixel_tuples = [tuple(point) for point in pixels]

        rgb = np.rint(
            255 * time_color(float(distance_fractions[slot]))
        ).astype(np.uint8)
        color = (int(rgb[0]), int(rgb[1]), int(rgb[2]), 255)

        for corner in range(1, 5):
            draw.line(
                (pixel_tuples[0], pixel_tuples[corner]),
                fill=color,
                width=width,
            )

        draw.line(
            pixel_tuples[1:] + [pixel_tuples[1]],
            fill=color,
            width=width,
            joint="curve",
        )

    overlay = overlay.resize(image_size, Image.Resampling.LANCZOS)

    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


def orthographic_camera(
    cloud,
    basis: ViewBasis,
    image_size: tuple[int, int],
    view_limits: tuple[tuple[float, float], tuple[float, float]],
    cloud_view_percentiles: tuple[float, float] | None = None,
    cloud_view_padding_fraction: float = 0.0,
) -> dict:
    """Build a fixed-aspect camera, optionally expanded around the point cloud."""
    coordinates = basis.coordinates(np.asarray(cloud.points))
    depth_low = float(np.percentile(coordinates[:, 2], 0.15))
    depth_high = float(np.percentile(coordinates[:, 2], 99.85))

    x_limits = tuple(float(value) for value in view_limits[0])
    y_limits = tuple(float(value) for value in view_limits[1])
    cloud_xy_low = None
    cloud_xy_high = None

    if cloud_view_percentiles is not None:
        lower_percentile, upper_percentile = cloud_view_percentiles

        if not 0.0 <= lower_percentile < upper_percentile <= 100.0:
            raise ValueError("cloud view percentiles must be ordered within [0, 100]")

        if cloud_view_padding_fraction < 0.0:
            raise ValueError("cloud view padding must be nonnegative")

        cloud_xy_low, cloud_xy_high = np.percentile(
            coordinates[:, :2],
            [lower_percentile, upper_percentile],
            axis=0,
        )

        lower = np.minimum(
            np.asarray([x_limits[0], y_limits[0]]), cloud_xy_low
        )
        upper = np.maximum(
            np.asarray([x_limits[1], y_limits[1]]), cloud_xy_high
        )

        span = np.maximum(upper - lower, 1e-3)
        lower -= cloud_view_padding_fraction * span
        upper += cloud_view_padding_fraction * span

        center_xy = 0.5 * (lower + upper)
        xspan, yspan = upper - lower
        expected_aspect = image_size[0] / image_size[1]
        if xspan / yspan < expected_aspect:
            xspan = yspan * expected_aspect
        else:
            yspan = xspan / expected_aspect

        x_limits = (
            float(center_xy[0] - xspan / 2),
            float(center_xy[0] + xspan / 2),
        )
        y_limits = (
            float(center_xy[1] - yspan / 2),
            float(center_xy[1] + yspan / 2),
        )

    xspan = float(x_limits[1] - x_limits[0])
    yspan = float(y_limits[1] - y_limits[0])

    if xspan <= 0.0 or yspan <= 0.0:
        raise ValueError("fixed view limits must have positive extent")

    expected_aspect = image_size[0] / image_size[1]

    if not np.isclose(xspan / yspan, expected_aspect, rtol=1e-6, atol=1e-9):
        raise ValueError("fixed view limits must match the output image aspect")

    center_coordinates = np.asarray(
        [
            0.5 * (x_limits[0] + x_limits[1]),
            0.5 * (y_limits[0] + y_limits[1]),
            0.5 * (depth_low + depth_high),
        ]
    )
    center = (
        center_coordinates[0] * basis.right
        + center_coordinates[1] * basis.up
        + center_coordinates[2] * basis.forward
    )

    depth_span = max(depth_high - depth_low, 1.0)
    distance = depth_span + max(xspan, yspan)

    camera = {
        "center": center,
        "eye": center + basis.forward * distance,
        "left": -xspan / 2,
        "right": xspan / 2,
        "bottom": -yspan / 2,
        "top": yspan / 2,
        "near": 0.01,
        "far": 2 * distance + depth_span,
        "center_coordinates": center_coordinates,
    }

    if cloud_xy_low is not None and cloud_xy_high is not None:
        camera["cloud_xy_low"] = cloud_xy_low
        camera["cloud_xy_high"] = cloud_xy_high

    return camera


def validate_arguments(args: argparse.Namespace) -> None:
    for name in ("width", "height"):
        if getattr(args, name) < 32:
            raise ValueError(f"--{name} must be at least 32")

    for name in ("max_points", "keyframe_stride", "pixel_stride", "frustum_stride"):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be at least 1")

    for name in (
        "voxel_size",
        "frustum_scale",
        "point_size",
        "max_depth",
        "point_color_scale",
        "point_color_gamma",
    ):
        value = getattr(args, name)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be finite and positive")

    for name in ("min_depth", "min_confidence"):
        value = getattr(args, name)
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be finite and nonnegative")

    if args.min_depth >= args.max_depth:
        raise ValueError("--min-depth must be less than --max-depth")

    if not np.isfinite(args.roll):
        raise ValueError("--roll must be finite")

    if not np.isfinite(args.point_color_lift) or not 0 <= args.point_color_lift < 1:
        raise ValueError("--point-color-lift must be in [0, 1)")

    if args.view not in ("top-down", "oblique"):
        raise ValueError("--view must be top-down or oblique")

    if args.output.suffix.lower() != ".png":
        raise ValueError("--output must have a .png extension")

    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(f"Output already exists: {args.output}")


def prepare_scene_frame(
    root: Path,
    keyframes: KeyframeResult,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, tuple[int, int]]:
    trajectory = read_trajectory_csv(run_artifact(root, "trajectory.csv"))

    if not np.isin(keyframes.frame_ids, trajectory.frame_ids).all():
        raise ValueError("Keyframe IDs must belong to the final trajectory")

    estimate = trajectory.poses_c2w[:, :3, 3]
    reference = None
    metric = np.eye(4)

    reference_path = run_artifact(root, "reference.csv")
    if reference_path.exists():
        truth = read_trajectory_csv(reference_path, allow_missing=True)

        reference = truth.poses_c2w[:, :3, 3].copy()
        finite = np.isfinite(reference).all(axis=1)
        records = dict(zip(truth.frame_ids[finite], reference[finite], strict=True))

        matched = [
            index
            for index, frame_id in enumerate(trajectory.frame_ids)
            if frame_id in records
        ]

        if len(matched) < 3:
            raise ValueError("Reference requires at least three finite matching poses for Sim(3)")

        targets = np.stack(
            [records[trajectory.frame_ids[index]] for index in matched]
        )
        scale, rotation, translation = align_points(estimate[matched], targets)

        metric[:3, :3] = scale * rotation
        metric[:3, 3] = translation

        estimate = apply_transform(estimate, metric)

        # Preserve gaps in the complete reference instead of joining missing IDs.
        gaps = np.flatnonzero(np.diff(truth.frame_ids) != 1) + 1
        reference = np.insert(reference, gaps, np.nan, axis=0)

    orientation = reference if reference is not None else estimate

    axes = choose_top_axes(orientation)
    try:
        display = canonical_display_transform(orientation, axes)
    except ValueError:
        display = np.eye(4)
        display[:3, 3] = -np.nanmedian(orientation, axis=0)

    return (
        display @ metric,
        apply_transform(estimate, display),
        apply_transform(reference, display) if reference is not None else None,
        axes,
    )


def reconstruct_keyframe(
    keyframes: KeyframeResult,
    slot: int,
    transform: np.ndarray,
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray]:
    depth = keyframes.depth[slot, ::args.pixel_stride, ::args.pixel_stride]
    confidence = keyframes.confidence[slot, ::args.pixel_stride, ::args.pixel_stride]
    keep = (
        (depth > args.min_depth)
        & (depth <= args.max_depth)
        & (confidence > args.min_confidence)
    )

    rows, columns = np.nonzero(keep)
    z = np.asarray(depth[keep], dtype=np.float64)
    pixels = np.column_stack(
        (
            columns * args.pixel_stride,
            rows * args.pixel_stride,
            np.ones(len(z)),
        )
    )

    rays = pixels @ np.linalg.inv(keyframes.intrinsics[slot]).T
    camera = rays * z[:, None]

    world = apply_transform(camera, keyframes.sim3[slot])
    displayed = apply_transform(world, transform)

    rgb = keyframes.rgb[slot, ::args.pixel_stride, ::args.pixel_stride]
    colors = np.asarray(rgb[keep], dtype=np.float64) / 255.0

    return displayed, colors


def _draw_paths(image, estimate, reference, basis, camera):
    from PIL import ImageDraw

    draw = ImageDraw.Draw(image)
    for path, color in ((reference, "#1f77b4"), (estimate, "#ff7f0e")):
        if path is None:
            continue

        pixels = project_to_pixels(path, basis, camera, image.size)
        finite = np.isfinite(pixels).all(axis=1)

        for index in np.flatnonzero(finite[:-1] & finite[1:]):
            draw.line(
                (tuple(pixels[index]), tuple(pixels[index + 1])),
                fill=color,
                width=max(1, round(image.width / 1000)),
            )


def render_scene(cloud, keyframes, transform, estimate, reference, axes, args, o3d):
    from PIL import Image

    size = (args.width, args.height)

    sim3 = transform[None] @ keyframes.sim3
    centers = sim3[:, :3, 3]
    scales = np.cbrt(np.linalg.det(sim3[:, :3, :3]))
    rotations = sim3[:, :3, :3] / scales[:, None, None]

    basis = make_view_basis(estimate, args.view == "top-down", axes)
    basis = roll_view_basis(basis, args.roll)

    paths = estimate
    if reference is not None:
        finite_reference = reference[np.isfinite(reference).all(axis=1)]
        paths = np.concatenate((paths, finite_reference))

    xy = basis.coordinates(paths)[:, :2]
    lower = xy.min(axis=0)
    upper = xy.max(axis=0)
    span = np.maximum(upper - lower, 0.02)
    center = (lower + upper) / 2
    span *= 1.1
    aspect = args.width / args.height
    span[0] = max(span[0], span[1] * aspect)
    span[1] = span[0] / aspect
    bounds = tuple(zip(center - span / 2, center + span / 2, strict=True))

    camera = orthographic_camera(
        cloud,
        basis,
        size,
        bounds,
        (0.05, 99.95),
        0.03,
    )

    colors = np.asarray(cloud.colors)
    colors[:] = tone_map_point_colors(
        colors,
        args.point_color_scale,
        args.point_color_gamma,
        args.point_color_lift,
    )

    renderer = None
    try:
        renderer = o3d.visualization.rendering.OffscreenRenderer(*size)
        renderer.scene.set_background(np.asarray([1.0, 1.0, 1.0, 1.0]))
        renderer.scene.view.set_post_processing(False)

        material = o3d.visualization.rendering.MaterialRecord()
        material.shader = "defaultUnlit"
        material.point_size = args.point_size

        renderer.scene.add_geometry("cloud", cloud, material)

        renderer.scene.camera.look_at(
            camera["center"].astype(np.float32),
            camera["eye"].astype(np.float32),
            basis.up.astype(np.float32),
        )
        renderer.scene.camera.set_projection(
            o3d.visualization.rendering.Camera.Projection.Ortho,
            camera["left"],
            camera["right"],
            camera["bottom"],
            camera["top"],
            camera["near"],
            camera["far"],
        )

        image = Image.fromarray(
            np.asarray(renderer.render_to_image()).copy()
        ).convert("RGB")
    finally:
        if renderer is not None:
            try:
                renderer.scene.clear_geometry()
            finally:
                del renderer

    _draw_paths(image, estimate, reference, basis, camera)

    indices = np.arange(0, len(centers), args.frustum_stride)
    if indices[-1] != len(centers) - 1:
        indices = np.append(indices, len(centers) - 1)

    world_per_pixel = (camera["right"] - camera["left"]) / args.width
    image = draw_frusta_overlay(
        image,
        indices,
        rotations,
        centers,
        cumulative_distance_fractions(centers),
        args.frustum_scale * world_per_pixel,
        basis,
        camera,
        1.0,
        keyframes.intrinsics,
        keyframes.depth.shape[1:],
    )

    return image


def plot_scene(args: argparse.Namespace) -> None:
    """Write only one new PNG; metric and display transforms precede voxelization."""
    args = argparse.Namespace(**vars(args))
    args.output = Path(args.output).expanduser()
    validate_arguments(args)

    root = args.run.expanduser().resolve()
    keyframes = load_keyframes(root)

    transform, estimate, reference, axes = prepare_scene_frame(root, keyframes)

    os.environ.setdefault("EGL_PLATFORM", "surfaceless")
    try:
        import open3d as o3d
    except ImportError as exc:
        raise ImportError('Install visualization dependencies: pip install -e ".[viz]"') from exc

    accumulator = VoxelTree(args.voxel_size, o3d)
    for slot in range(0, len(keyframes.frame_ids), args.keyframe_stride):
        points, colors = reconstruct_keyframe(keyframes, slot, transform, args)
        accumulator.add(points, colors)

    cloud, _effective_voxel = accumulator.finish(args.max_points)

    image = render_scene(
        cloud,
        keyframes,
        transform,
        estimate,
        reference,
        axes,
        args,
        o3d,
    )

    with BytesIO() as buffer:
        image.save(buffer, format="PNG", compress_level=9)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            stream.write(buffer.getbuffer())
