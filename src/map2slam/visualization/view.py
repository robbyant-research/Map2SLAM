"""Display geometry, cameras and dashboard composition."""

from __future__ import annotations

import numpy as np
import cv2


from dataclasses import dataclass
from map2slam.visualization.scene import (
    Bounds3D,
    DenseScene,
    SceneDelta,
)


def trajectory_bounds(
    points: np.ndarray,
    axes: tuple[int, int],
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Use a shared 4:3 viewport with five percent reference padding."""
    values = points[:, axes]
    values = values[np.isfinite(values).all(axis=1)]

    if not len(values):
        raise ValueError("no finite points for trajectory bounds")

    lower = values.min(axis=0)
    upper = values.max(axis=0)
    span = upper - lower
    reference = max(float(span.max()), 1.0)
    span = np.maximum(span, reference * 0.02)
    lower -= span * 0.05
    upper += span * 0.05

    center = 0.5 * (lower + upper)
    width, height = upper - lower
    target_aspect = 4.0 / 3.0
    if width / max(height, 1e-12) > target_aspect:
        height = width / target_aspect
    else:
        width = height * target_aspect

    return (
        (float(center[0] - width / 2), float(center[0] + width / 2)),
        (float(center[1] - height / 2), float(center[1] + height / 2)),
    )


def canonical_display_transform(
    gt_xyz: np.ndarray,
    top_axes: tuple[int, int],
) -> np.ndarray:
    """Return a display SE(3) that makes the dominant Manhattan axis horizontal."""
    points = np.asarray(gt_xyz, dtype=np.float64)
    finite = np.isfinite(points).all(axis=1)

    if finite.sum() < 2:
        raise ValueError("at least two finite GT points are required")

    valid = points[finite]
    center = np.median(valid, axis=0)

    pair_mask = finite[:-1] & finite[1:]
    deltas = points[1:, top_axes] - points[:-1, top_axes]
    deltas = deltas[pair_mask]
    lengths = np.linalg.norm(deltas, axis=1)
    moving = np.isfinite(lengths) & (lengths > 1e-8)

    if moving.sum() < 2:
        raise ValueError("at least two moving GT segments are required")

    deltas = deltas[moving]
    lengths = lengths[moving]
    weights = np.minimum(lengths, np.percentile(lengths, 99.0))
    angles = np.arctan2(deltas[:, 1], deltas[:, 0])

    # Directions separated by 90 degrees describe the same Manhattan frame.
    # Find a robust weighted mode modulo pi/2, then refine it with the standard
    # fourth-angle circular mean.  The mode prevents curved portions from
    # rotating the result away from the dominant straight-road direction.
    period = np.pi / 2.0
    wrapped = (angles + period / 2.0) % period - period / 2.0
    edges = np.linspace(-period / 2.0, period / 2.0, 181)
    histogram, _ = np.histogram(wrapped, bins=edges, weights=weights)
    smoothing = np.asarray([1, 2, 3, 4, 5, 4, 3, 2, 1], dtype=np.float64)
    smoothed = sum(
        coefficient * np.roll(histogram, offset)
        for offset, coefficient in zip(range(-4, 5), smoothing, strict=True)
    )

    peak = int(np.argmax(smoothed))
    peak_angle = float((edges[peak] + edges[peak + 1]) / 2.0)
    residual = (wrapped - peak_angle + period / 2.0) % period - period / 2.0
    inliers = np.abs(residual) <= np.deg2rad(12.0)
    if not inliers.any():
        inliers = np.ones(len(angles), dtype=bool)

    phasor = np.sum(weights[inliers] * np.exp(4j * angles[inliers]))
    if abs(phasor) <= 1e-12:
        raise ValueError("GT segments do not define a Manhattan direction")

    heading = float(np.angle(phasor) / 4.0)
    major = np.asarray([np.cos(heading), np.sin(heading)], dtype=np.float64)
    minor = np.asarray([-major[1], major[0]], dtype=np.float64)

    rotation = np.eye(3, dtype=np.float64)
    first, second = top_axes
    rotation[first, first] = major[0]
    rotation[first, second] = major[1]
    rotation[second, first] = minor[0]
    rotation[second, second] = minor[1]

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = -(rotation @ center)

    return transform


def apply_transform(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Apply a column-vector affine transform to row-major 3D points."""
    values = np.asarray(points, dtype=np.float64)
    matrix = np.asarray(transform, dtype=np.float64)

    if values.shape[-1] != 3 or matrix.shape != (4, 4):
        raise ValueError("expected [...,3] points and a 4x4 transform")

    return values @ matrix[:3, :3].T + matrix[:3, 3]


def choose_top_axes(points: np.ndarray) -> tuple[int, int]:
    """Choose the two largest spatial spans using finite reference positions."""
    valid = np.asarray(points)[np.isfinite(points).all(axis=1)]

    if not len(valid):
        raise ValueError("no finite points for display axes")

    spans = np.percentile(valid, 99.5, axis=0) - np.percentile(valid, 0.5, axis=0)
    return tuple(sorted(np.argsort(spans)[-2:].tolist()))


BACKGROUND = (3, 4, 5)
PANEL_BACKGROUND = (22, 27, 28)
ACCENT = (51, 242, 122)
DIM = (133, 153, 156)
LOOP_ORANGE = (255, 116, 24)

DEPTH_INVERSE_MIN = 0.25
DEPTH_INVERSE_MAX = 6.25

CONFIDENCE_MIN = 1.0
CONFIDENCE_MAX = 32.0

DISPLAY_ORIENTATION_POSES = 24
DISPLAY_FOV_Y_DEGREES = 60.0
DISPLAY_MARGIN = 1.08


def _opencv_rgb_lut(colormap: int) -> np.ndarray:
    ramp = np.arange(256, dtype=np.uint8).reshape(256, 1)
    bgr = cv2.applyColorMap(ramp, colormap)[:, 0, :]

    rgb = np.ascontiguousarray(bgr[:, ::-1])

    rgb.setflags(write=False)

    return rgb


_TURBO_RGB = _opencv_rgb_lut(cv2.COLORMAP_TURBO)
_MAGMA_RGB = _opencv_rgb_lut(cv2.COLORMAP_MAGMA)


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class DashboardLayout:
    status: Rect
    metrics: Rect
    scene: Rect
    rgb_label: Rect
    rgb: Rect
    depth_label: Rect
    depth: Rect
    confidence_label: Rect
    confidence: Rect
    loop: Rect

    @classmethod
    def for_size(cls, width: int, height: int) -> "DashboardLayout":
        header = max(36, round(height * 0.055))
        footer = max(22, round(height * 0.036))
        gutter = max(8, round(width * 0.009))
        side = max(round(width * 0.29), min(360, width // 2))
        main_width = width - side - gutter
        label_h = max(16, round(height * 0.024))
        image_h = max(
            1,
            (height - gutter - footer - 2 * gutter - 3 * label_h) // 3,
        )

        sx = main_width + gutter
        panel_width = width - sx - gutter
        y = max(10, gutter)
        rgb_label = Rect(sx, y, panel_width, label_h)
        rgb = Rect(sx, y + label_h, panel_width, image_h)
        y += label_h + image_h + gutter

        depth_label = Rect(sx, y, panel_width, label_h)
        depth = Rect(sx, y + label_h, panel_width, image_h)
        y += label_h + image_h + gutter

        confidence_label = Rect(sx, y, panel_width, label_h)
        confidence = Rect(sx, y + label_h, panel_width, image_h)

        status_width = max(1, round((main_width - 3 * gutter) * 0.28))
        metrics_x = 2 * gutter + status_width

        return cls(
            status=Rect(gutter, gutter, status_width, label_h),
            metrics=Rect(
                metrics_x,
                gutter,
                max(1, main_width - metrics_x - gutter),
                label_h,
            ),
            scene=Rect(0, header, main_width, max(1, height - header)),
            rgb_label=rgb_label,
            rgb=rgb,
            depth_label=depth_label,
            depth=depth,
            confidence_label=confidence_label,
            confidence=confidence,
            loop=Rect(sx, height - footer, panel_width, footer),
        )


@dataclass(frozen=True)
class DashboardText:
    status: str
    metrics: str
    rgb_label: str
    depth_label: str
    confidence_label: str
    loop: str


@dataclass(frozen=True)
class SceneBounds:
    minimum: np.ndarray
    maximum: np.ndarray
    center: np.ndarray
    half_extent: float


@dataclass(frozen=True)
class DisplayCamera:
    """Shared oblique overview camera in the canonical world chart."""

    center: np.ndarray
    eye: np.ndarray
    right: np.ndarray
    up: np.ndarray
    forward: np.ndarray
    half_height: float
    distance: float
    fov_y_degrees: float

    def __post_init__(self) -> None:
        for name in ("center", "eye", "right", "up", "forward"):
            value = np.array(getattr(self, name), dtype=np.float64, copy=True)

            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError(f"display camera {name} must be a finite 3-vector")

            value.setflags(write=False)
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class DisplayOrientation:
    right: np.ndarray
    up: np.ndarray
    forward: np.ndarray

    def __post_init__(self) -> None:
        for name in ("right", "up", "forward"):
            value = np.array(getattr(self, name), dtype=np.float64, copy=True)

            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError(f"display orientation {name} must be a finite 3-vector")

            value.setflags(write=False)
            object.__setattr__(self, name, value)


class DisplayCameraTracker:
    """Freeze display orientation at the first complete 24-pose prefix."""

    def __init__(self) -> None:
        self._orientation: DisplayOrientation | None = None
        self._locked = False

    @property
    def locked(self) -> bool:
        return self._locked

    def observe(self, poses_c2w: np.ndarray) -> DisplayOrientation:
        poses = _display_poses(poses_c2w)

        if self._orientation is None or not self._locked:
            self._orientation = display_orientation(poses)
            if len(poses) >= DISPLAY_ORIENTATION_POSES:
                self._locked = True

        return self._orientation

    def camera(
        self,
        bounds: SceneBounds,
        poses_c2w: np.ndarray,
        *,
        aspect: float = 16.0 / 9.0,
        fov_y_degrees: float = DISPLAY_FOV_Y_DEGREES,
    ) -> DisplayCamera:
        return frame_display_camera(
            bounds,
            self.observe(poses_c2w),
            aspect=aspect,
            fov_y_degrees=fov_y_degrees,
        )


def image_uint8(value: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.clip(value, 0, 255).astype(np.uint8))


def _colorize_unit(unit: np.ndarray, valid: np.ndarray, lut: np.ndarray) -> np.ndarray:
    indices = np.rint(np.clip(unit, 0.0, 1.0) * 255.0).astype(np.uint8)

    rgb = np.array(lut[indices], copy=True, order="C")

    rgb[~valid] = 0

    return rgb


def depth_image(value: np.ndarray) -> np.ndarray:
    """Map fixed LMap inverse-depth units to Turbo without frame statistics."""
    source = np.asarray(value)
    valid = np.isfinite(source) & (source > 0.0)

    unit = np.zeros(source.shape, dtype=np.float32)
    inverse = np.zeros(source.shape, dtype=np.float32)

    np.divide(1.0, source, out=inverse, where=valid)
    unit[valid] = (
        inverse[valid] - DEPTH_INVERSE_MIN
    ) / (DEPTH_INVERSE_MAX - DEPTH_INVERSE_MIN)

    return _colorize_unit(unit, valid, _TURBO_RGB)


def confidence_image(value: np.ndarray) -> np.ndarray:
    """Map fixed raw LMap confidence units to log-scaled Magma."""
    source = np.asarray(value)
    valid = np.isfinite(source) & (source >= CONFIDENCE_MIN)

    unit = np.zeros(source.shape, dtype=np.float32)
    logged = np.zeros(source.shape, dtype=np.float32)

    np.log2(source, out=logged, where=valid)
    unit[valid] = logged[valid] / np.log2(CONFIDENCE_MAX)

    return _colorize_unit(unit, valid, _MAGMA_RGB)


def trajectory_colors(point_count: int) -> np.ndarray:
    count = max(0, int(point_count) - 1)

    if not count:
        return np.empty((0, 3), dtype=np.float64)

    age = np.linspace(0.0, 1.0, count)
    return np.column_stack(
        (0.18 + 0.04 * age, 0.26 + 0.69 * age, 0.27 + 0.21 * age)
    )


def scene_bounds(
    world_bounds: Bounds3D | None,
    trajectory_points: np.ndarray,
) -> SceneBounds:
    """Frame the full retained cloud and trajectory."""
    minima: list[np.ndarray] = []
    maxima: list[np.ndarray] = []

    if world_bounds is not None:
        minima.append(world_bounds.minimum)
        maxima.append(world_bounds.maximum)

    if len(trajectory_points):
        points = np.asarray(trajectory_points)
        minima.append(points.min(axis=0))
        maxima.append(points.max(axis=0))

    if minima:
        minimum = np.min(minima, axis=0)
        maximum = np.max(maxima, axis=0)
    else:
        minimum = np.full(3, -1.0)
        maximum = np.full(3, 1.0)

    extent = maximum - minimum
    padding = np.maximum(extent * 0.05, 0.1)
    padded_minimum = minimum - padding
    padded_maximum = maximum + padding

    center = (padded_minimum + padded_maximum) * 0.5
    half_extent = max(1.0, float(np.max(padded_maximum - padded_minimum)) * 0.5)

    return SceneBounds(padded_minimum, padded_maximum, center, half_extent)


def bounds_corners(bounds: SceneBounds) -> np.ndarray:
    return np.array(
        [
            [x, y, z]
            for x in (bounds.minimum[0], bounds.maximum[0])
            for y in (bounds.minimum[1], bounds.maximum[1])
            for z in (bounds.minimum[2], bounds.maximum[2])
        ],
        dtype=np.float64,
    )


def _unit_vector(value: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(value))

    if np.isfinite(norm) and norm > 1e-9:
        return np.asarray(value, dtype=np.float64) / norm
    return np.asarray(fallback, dtype=np.float64).copy()


def _aligned_mean(vectors: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    if not len(vectors):
        return np.asarray(fallback, dtype=np.float64).copy()

    reference = _unit_vector(vectors[0], fallback)

    aligned = np.asarray(vectors, dtype=np.float64).copy()
    signs = np.where(aligned @ reference < 0.0, -1.0, 1.0)
    aligned *= signs[:, None]

    return _unit_vector(aligned.mean(axis=0), reference)


def _display_poses(poses_c2w: np.ndarray) -> np.ndarray:
    poses = np.asarray(poses_c2w, dtype=np.float64)

    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError("display camera poses must have shape [N,4,4]")

    if not np.isfinite(poses).all():
        raise ValueError("display camera poses must be finite")

    return poses


def display_orientation(poses_c2w: np.ndarray) -> DisplayOrientation:
    """Derive an oblique basis from one C2W prefix without changing world data."""
    poses = _display_poses(poses_c2w)

    sample = poses[:DISPLAY_ORIENTATION_POSES]
    if len(sample):
        world_up = _aligned_mean(-sample[:, :3, 1], np.array([0.0, -1.0, 0.0]))
        camera_forward = _aligned_mean(
            sample[:, :3, 2], np.array([0.0, 0.0, 1.0])
        )
        first_camera_forward = sample[0, :3, 2]
        first_camera_right = sample[0, :3, 0]
        travel = sample[-1, :3, 3] - sample[0, :3, 3]
    else:
        world_up = np.array([0.0, -1.0, 0.0])
        camera_forward = np.array([0.0, 0.0, 1.0])
        first_camera_forward = camera_forward
        first_camera_right = np.array([1.0, 0.0, 0.0])
        travel = np.zeros(3, dtype=np.float64)

    travel -= world_up * float(travel @ world_up)
    camera_ground = camera_forward - world_up * float(camera_forward @ world_up)
    first_ground = first_camera_forward - world_up * float(
        first_camera_forward @ world_up
    )

    first_axes_ground = np.cross(world_up, first_camera_right)
    first_ground = _unit_vector(
        first_ground,
        _unit_vector(first_axes_ground, np.array([0.0, 0.0, 1.0])),
    )
    camera_ground = _unit_vector(
        camera_ground,
        first_ground,
    )

    travel_norm = float(np.linalg.norm(travel))
    if np.isfinite(travel_norm) and travel_norm > 1e-9:
        travel_forward = travel / travel_norm
        if float(travel_forward @ camera_ground) < 0.0:
            travel_forward *= -1.0
    else:
        travel_forward = first_ground

    forward = _unit_vector(
        0.78 * travel_forward - 0.62 * world_up,
        np.array([0.0, 1.0, 1.0]) / np.sqrt(2.0),
    )
    right = _unit_vector(
        np.cross(forward, world_up), np.array([1.0, 0.0, 0.0])
    )
    up = _unit_vector(np.cross(right, forward), world_up)

    return DisplayOrientation(right=right, up=up, forward=forward)


def frame_display_camera(
    bounds: SceneBounds,
    orientation: DisplayOrientation,
    *,
    aspect: float = 16.0 / 9.0,
    fov_y_degrees: float = DISPLAY_FOV_Y_DEGREES,
) -> DisplayCamera:
    """Fit an already-stable display orientation to current scene bounds."""
    if not np.isfinite(aspect) or aspect <= 0.0:
        raise ValueError("display camera aspect must be positive")

    if not np.isfinite(fov_y_degrees) or not 1.0 < fov_y_degrees < 179.0:
        raise ValueError("display camera vertical FOV must be in (1, 179)")

    right = orientation.right
    up = orientation.up
    forward = orientation.forward

    corners = bounds_corners(bounds)
    centered = corners - bounds.center

    half_width = max(0.5, float(np.max(np.abs(centered @ right))))
    half_up = max(0.5, float(np.max(np.abs(centered @ up))))

    half_height = max(half_up, half_width / aspect) * DISPLAY_MARGIN

    forward_extent = float(np.max(np.abs(centered @ forward)))
    fov_radians = np.deg2rad(fov_y_degrees)

    distance = forward_extent + half_height / np.tan(fov_radians * 0.5)
    eye = bounds.center - forward * distance

    return DisplayCamera(
        center=np.asarray(bounds.center, dtype=np.float64),
        eye=eye,
        right=right,
        up=up,
        forward=forward,
        half_height=float(half_height),
        distance=float(distance),
        fov_y_degrees=float(fov_y_degrees),
    )


def camera_frustum(pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the shared current-camera wireframe geometry."""
    local = np.array(
        [
            [0, 0, 0],
            [-0.20, -0.12, 0.35],
            [0.20, -0.12, 0.35],
            [0.20, 0.12, 0.35],
            [-0.20, 0.12, 0.35],
        ],
        dtype=np.float64,
    )

    points = local @ pose[:3, :3].T + pose[:3, 3]

    lines = np.array(
        [
            [0, 1],
            [0, 2],
            [0, 3],
            [0, 4],
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 1],
        ],
        dtype=np.int32,
    )

    return points, lines


def dashboard_text(
    delta: SceneDelta | DenseScene,
    *,
    phase: str,
    ipgo_triggered: bool,
    active_loops: int,
    frame_ordinal: int,
    frame_total: int,
    dense_progress: int | None = None,
) -> DashboardText:
    stages = {
        "initialization": "INITIALIZATION",
        "tracking": "TRACKING",
        "dense_optimization": "DENSE OPTIMIZATION",
        "complete": "COMPLETE",
    }

    try:
        stage = stages[phase]
    except KeyError as error:
        raise ValueError(f"unknown runtime phase: {phase}") from error

    if dense_progress is not None and phase in ("dense_optimization", "complete"):
        stage = f"{stage}  {dense_progress}%"

    if ipgo_triggered and phase != "complete":
        stage = f"{stage} · iPGO"

    if isinstance(delta, SceneDelta):
        anchor_count = delta.stats.unique_anchors
        point_count = delta.stats.resident_points
    else:
        anchor_count = delta.anchor_count
        point_count = delta.point_count

    if point_count >= 1_000_000:
        point_label = f"{point_count / 1_000_000:.1f}M"
    elif point_count >= 1_000:
        point_label = f"{point_count / 1_000:.1f}K"
    else:
        point_label = f"{point_count:,}"

    return DashboardText(
        status=stage,
        metrics=(
            f"FRAME {frame_ordinal:,} / {frame_total:,}  ·  "
            f"KEYFRAMES {anchor_count:,}  ·  MAP POINTS {point_label}"
        ),
        rgb_label="RGB",
        depth_label="INVERSE DEPTH",
        confidence_label="CONFIDENCE",
        loop=f"LOOP CLOSURES  /  {active_loops:,} ACTIVE",
    )
