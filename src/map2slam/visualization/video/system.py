"""Deterministic MP4 export for a recorded Map2SLAM system run."""

from __future__ import annotations

import time
import zipfile

import numpy as np
import torch


from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator
from PIL import (
    Image,
    ImageDraw,
    ImageFont,
)
from map2slam.config import VisualizationConfig
from map2slam.io.run import load_keyframes
from map2slam.io.recording.events import (
    AnchorPoseEvent,
    AnchorPoseRevisionEvent,
    DenseProgressEvent,
    FrameDiagnosticsEvent,
    FrameLinkEvent,
    FrameStartedEvent,
    PgoStateEvent,
    RuntimePhaseEvent,
)
from map2slam.visualization.video.playback import (
    load_run,
    ActiveLoopTracker,
    PlaybackTimeline,
    RecordedEventCursor,
    WallClockSchedule,
    hold_frame_count,
    publish_mp4,
    sample_wall_clock,
)
from map2slam.visualization.view import (
    ACCENT,
    BACKGROUND,
    DIM,
    LOOP_ORANGE,
    PANEL_BACKGROUND,
    DashboardLayout,
    DisplayCamera,
    DisplayCameraTracker,
    Rect,
    camera_frustum,
    confidence_image,
    dashboard_text,
    depth_image,
    image_uint8,
    scene_bounds,
    trajectory_colors,
)
from map2slam.io.recording.storage import RecordedEvent, VisualizationRecording
from map2slam.visualization.scene import (
    Bounds3D,
    DenseScene,
    GeometryAddition,
    ResidentGeometry,
    SceneDelta,
    SceneModel,
    build_dense_scene,
    TransformUpdate,
)
from map2slam.visualization.style import pillow_font
from map2slam.visualization.video.framing import fit_fixed_camera


def _camera_for_scene(
    world_bounds,
    points: np.ndarray | None,
    *,
    poses_c2w: np.ndarray | None = None,
    tracker: DisplayCameraTracker | None = None,
    aspect: float = 16.0 / 9.0,
) -> DisplayCamera:
    if points is None:
        points = np.empty((0, 3), dtype=np.float64)

    if poses_c2w is None:
        poses_c2w = np.empty((0, 4, 4), dtype=np.float64)

    bounds = scene_bounds(world_bounds, points)

    camera_tracker = tracker or DisplayCameraTracker()
    return camera_tracker.camera(bounds, poses_c2w, aspect=aspect)


def _project(
    points: np.ndarray,
    camera: DisplayCamera,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centered = np.asarray(points, dtype=np.float64) - camera.center
    aspect = width / max(1, height)

    x = centered @ camera.right
    y = centered @ camera.up
    depth = centered @ camera.forward

    px = (0.5 + x / (2.0 * camera.half_height * aspect)) * (width - 1)
    py = (0.5 - y / (2.0 * camera.half_height)) * (height - 1)
    return px, py, depth


def rasterize_points(
    points: np.ndarray | torch.Tensor,
    colors: np.ndarray | torch.Tensor,
    *,
    camera: DisplayCamera,
    width: int,
    height: int,
    device: str,
    payload_transfer: Callable[[int], None] | None = None,
) -> np.ndarray:
    """Rasterize bounded RGB points with a torch z-buffer on one explicit device."""
    result = np.full((height, width, 3), PANEL_BACKGROUND, dtype=np.uint8)
    if not len(points):
        return result

    torch_device = torch.device(device)
    if isinstance(points, torch.Tensor):
        value = points.to(device=torch_device, dtype=torch.float32)
    else:
        value = torch.tensor(points, dtype=torch.float32, device=torch_device)
        if payload_transfer is not None:
            payload_transfer(np.asarray(points).nbytes)

    center = torch.tensor(camera.center, dtype=torch.float32, device=torch_device)
    right = torch.tensor(camera.right, dtype=torch.float32, device=torch_device)
    up = torch.tensor(camera.up, dtype=torch.float32, device=torch_device)
    forward = torch.tensor(camera.forward, dtype=torch.float32, device=torch_device)

    # Projection scratch must never mutate the resident world-point cache.
    centered = value - center
    aspect = width / max(1, height)

    px = centered @ right
    px.div_(2.0 * camera.half_height * aspect)
    px.add_(0.5)
    px.mul_(width - 1)
    px.round_()
    px = px.to(torch.int64)

    py = centered @ up
    py.div_(2.0 * camera.half_height)
    py.neg_()
    py.add_(0.5)
    py.mul_(height - 1)
    py.round_()
    py = py.to(torch.int64)

    depth = centered @ forward
    valid = (px >= 0) & (px < width) & (py >= 0) & (py < height)
    if not bool(valid.any()):
        return result

    px, py, depth = px[valid], py[valid], depth[valid]

    if isinstance(colors, torch.Tensor):
        source_colors = colors.to(device=torch_device, dtype=torch.uint8)[valid]
    else:
        source_colors = torch.tensor(
            colors, dtype=torch.uint8, device=torch_device
        )[valid]
        if payload_transfer is not None:
            payload_transfer(np.asarray(colors).nbytes)

    indices = py * width + px
    z_buffer = torch.full(
        (width * height,), float("inf"), dtype=torch.float32, device=torch_device
    )
    z_buffer.scatter_reduce_(0, indices, depth, reduce="amin", include_self=True)
    nearest = depth == z_buffer[indices]

    source_indices = torch.arange(
        len(indices), dtype=torch.int64, device=torch_device
    )
    sentinel = len(indices)
    winners = torch.full(
        (width * height,), sentinel, dtype=torch.int64, device=torch_device
    )
    winners.scatter_reduce_(
        0,
        indices[nearest],
        source_indices[nearest],
        reduce="amin",
        include_self=True,
    )

    pixels = torch.nonzero(winners != sentinel, as_tuple=False).flatten()
    canvas = torch.as_tensor(result.reshape(-1, 3), device=torch_device)
    canvas[pixels] = source_colors[winners[pixels]]

    return canvas.reshape(height, width, 3).cpu().numpy()


@dataclass
class _HeadlessMapStats:
    geometry_uploads: int = 0
    transform_updates: int = 0
    transformed_points: int = 0
    map_rebuilds: int = 0
    map_cache_hits: int = 0
    payload_h2d_calls: int = 0
    payload_h2d_bytes: int = 0
    projection_points: int = 0
    transform_seconds: float = 0.0
    projection_seconds: float = 0.0


class _HeadlessMapLayer:
    """Resident current-state cache for the headless point-map layer."""

    def __init__(
        self,
        *,
        camera: DisplayCamera,
        width: int,
        height: int,
        device: str,
        capacity_points: int,
    ) -> None:
        self.camera = camera
        self.width = int(width)
        self.height = int(height)
        self.device = str(device)
        self._capacity = max(0, int(capacity_points))

        self._torch_device = torch.device(self.device)
        self._world_points = torch.empty(
            (self._capacity, 3), dtype=torch.float32, device=self._torch_device
        )
        self._colors = torch.empty(
            (self._capacity, 3), dtype=torch.uint8, device=self._torch_device
        )

        self._local_points: dict[int, torch.Tensor] = {}
        self._count = 0
        self._order: list[int] = []
        self._slices: dict[int, slice] = {}
        self._geometries: dict[int, GeometryAddition] = {}
        self._transforms: dict[int, TransformUpdate] = {}
        self._image: np.ndarray | None = None
        self._last_states: tuple[ResidentGeometry, ...] | None = None
        self.stats = _HeadlessMapStats()

    def _ensure_capacity(self, required: int) -> None:
        if required <= self._capacity:
            return

        capacity = max(required, max(1, self._capacity * 2))
        points = torch.empty(
            (capacity, 3), dtype=torch.float32, device=self._torch_device
        )
        colors = torch.empty(
            (capacity, 3), dtype=torch.uint8, device=self._torch_device
        )

        points[: self._count] = self._world_points[: self._count]
        colors[: self._count] = self._colors[: self._count]

        self._world_points = points
        self._colors = colors
        self._capacity = capacity

    def _on_device(self, value: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            source_device = value.device
            result = value.to(self._torch_device)
        else:
            source_device = torch.device("cpu")
            result = torch.tensor(value, device=self._torch_device)

        if self._torch_device.type == "cuda" and source_device.type == "cpu":
            self.stats.payload_h2d_calls += 1
            self.stats.payload_h2d_bytes += result.numel() * result.element_size()
        return result

    def _update_transforms(self, changes: list[ResidentGeometry]) -> None:
        if not changes:
            return

        started = time.perf_counter()
        matrices = np.stack([state.transform.matrix[:3] for state in changes])
        transforms = self._on_device(matrices.astype(np.float32))

        start = 0
        while start < len(changes):
            first = changes[start].geometry.anchor_id
            target = self._slices[first]
            point_count = target.stop - target.start
            stop = start + 1
            end = target.stop
            # Batch contiguous equal-size anchors (normally the configured cap).
            while stop < min(len(changes), start + 64):
                next_target = self._slices[changes[stop].geometry.anchor_id]
                if (
                    next_target.start != end
                    or next_target.stop - next_target.start != point_count
                ):
                    break
                end = next_target.stop
                stop += 1

            local = torch.stack(
                [
                    self._local_points[state.geometry.anchor_id]
                    for state in changes[start:stop]
                ]
            )
            output = self._world_points[target.start:end].view(
                stop - start, point_count, 3
            )
            matrices_batch = transforms[start:stop]
            torch.bmm(local, matrices_batch[:, :, :3].transpose(1, 2), out=output)
            output.add_(matrices_batch[:, :, 3].unsqueeze(1))
            start = stop

        self.stats.transform_updates += len(changes)
        self.stats.transformed_points += sum(
            len(state.geometry.points) for state in changes
        )
        self.stats.transform_seconds += time.perf_counter() - started

    def _sync(self, states: tuple[ResidentGeometry, ...]) -> bool:
        desired_order = [item.geometry.anchor_id for item in states]

        if desired_order[: len(self._order)] != self._order:
            raise RuntimeError("headless resident anchors disappeared or reordered")

        changes = []
        for state in states:
            anchor_id = state.geometry.anchor_id
            current_geometry = self._geometries.get(anchor_id)
            if current_geometry is None:
                start = self._count
                stop = start + len(state.geometry.points)
                self._ensure_capacity(stop)
                target = slice(start, stop)
                self._slices[anchor_id] = target
                self._order.append(anchor_id)
                self._geometries[anchor_id] = state.geometry
                self._transforms[anchor_id] = state.transform
                self._local_points[anchor_id] = self._on_device(state.geometry.points)
                self._colors[target] = self._on_device(state.geometry.colors)
                self._count = stop
                self.stats.geometry_uploads += 1
                changes.append(state)
                continue

            if current_geometry is not state.geometry:
                raise RuntimeError(
                    f"headless anchor geometry replacement attempted: {anchor_id}"
                )

            current_transform = self._transforms[anchor_id]
            if state.transform.version < current_transform.version:
                raise RuntimeError(
                    f"headless anchor transform version regressed: {anchor_id}"
                )

            if state.transform.version == current_transform.version:
                if not np.array_equal(
                    state.transform.matrix, current_transform.matrix
                ):
                    raise RuntimeError(
                        f"headless anchor transform changed without a version: {anchor_id}"
                    )
                continue

            self._transforms[anchor_id] = state.transform
            changes.append(state)

        self._update_transforms(changes)
        return bool(changes)

    def render(self, states: tuple[ResidentGeometry, ...]) -> np.ndarray:
        if states is self._last_states and self._image is not None:
            self.stats.map_cache_hits += 1
            return self._image

        changed = self._sync(states)
        self._last_states = states
        if not changed and self._image is not None:
            self.stats.map_cache_hits += 1
            return self._image

        started = time.perf_counter()
        self._image = rasterize_points(
            self._world_points[: self._count],
            self._colors[: self._count],
            camera=self.camera,
            width=self.width,
            height=self.height,
            device=self.device,
        )

        self.stats.map_rebuilds += 1
        self.stats.projection_points += self._count
        self.stats.projection_seconds += time.perf_counter() - started
        return self._image


def _paste_panel(canvas: Image.Image, value: np.ndarray | None, rect: Rect) -> None:
    panel = Image.new("RGB", (rect.width, rect.height), PANEL_BACKGROUND)
    if value is not None and value.size:
        source = Image.fromarray(image_uint8(value), mode="RGB")
        source.thumbnail((rect.width, rect.height), Image.Resampling.BILINEAR)
        offset = ((rect.width - source.width) // 2, (rect.height - source.height) // 2)
        panel.paste(source, offset)

    canvas.paste(panel, (rect.x, rect.y))


def _draw_text_clipped(
    canvas: Image.Image,
    rect: Rect,
    value: str,
    *,
    color: tuple[int, int, int],
    font: ImageFont.ImageFont,
    align: str = "left",
) -> None:
    if rect.width <= 0 or rect.height <= 0 or not value:
        return

    left, top, right, bottom = font.getbbox(value)
    text_width, text_height = right - left, bottom - top

    if text_width > rect.width:
        suffix = "…"
        while value and font.getlength(value + suffix) > rect.width:
            value = value[:-1]
        value += suffix

        left, top, right, bottom = font.getbbox(value)
        text_width = right - left
        text_height = bottom - top

    if text_height > rect.height:
        raise ValueError(
            f"font does not fit the {rect.height}px label height; "
            "increase output dimensions"
        )

    layer = Image.new("RGBA", (rect.width, rect.height), (0, 0, 0, 0))
    if align == "left":
        text_x = -left
    elif align == "right":
        text_x = rect.width - text_width - left
    else:
        raise ValueError(f"unsupported text alignment: {align}")

    ImageDraw.Draw(layer).text(
        (text_x, (rect.height - text_height) // 2 - top),
        value,
        fill=(*color, 255),
        font=font,
    )

    canvas.paste(layer, (rect.x, rect.y), layer)


def _draw_polyline(
    draw: ImageDraw.ImageDraw,
    points: np.ndarray,
    camera: DisplayCamera,
    rect: Rect,
    colors: np.ndarray,
    *,
    width: int,
) -> None:
    if len(points) < 2:
        return

    px, py, _depth = _project(points, camera, rect.width, rect.height)

    for index in range(len(points) - 1):
        color = tuple(int(round(channel * 255)) for channel in colors[index])
        draw.line(
            (
                rect.x + float(px[index]),
                rect.y + float(py[index]),
                rect.x + float(px[index + 1]),
                rect.y + float(py[index + 1]),
            ),
            fill=color,
            width=width,
        )


def _draw_camera_frustum(
    draw: ImageDraw.ImageDraw,
    pose: np.ndarray | None,
    camera: DisplayCamera,
    rect: Rect,
) -> None:
    if pose is None:
        return

    points, lines = camera_frustum(pose)

    px, py, _depth = _project(points, camera, rect.width, rect.height)

    for first, second in lines:
        draw.line(
            (
                rect.x + float(px[first]),
                rect.y + float(py[first]),
                rect.x + float(px[second]),
                rect.y + float(py[second]),
            ),
            fill=ACCENT,
            width=3,
        )


def render_dashboard_frame(
    delta: SceneDelta | DenseScene,
    *,
    phase: str,
    camera: DisplayCamera,
    width: int,
    height: int,
    device: str,
    ipgo_triggered: bool,
    active_loops: int,
    frame_ordinal: int,
    frame_total: int,
    diagnostics: FrameDiagnosticsEvent | None = None,
    map_layer: _HeadlessMapLayer | None = None,
    dense_progress: int | None = None,
) -> np.ndarray:
    """Compose one renderer-neutral dashboard frame."""
    layout = DashboardLayout.for_size(width, height)
    canvas = Image.new("RGB", (width, height), BACKGROUND)
    layer = map_layer or _HeadlessMapLayer(
        camera=camera,
        width=layout.scene.width,
        height=layout.scene.height,
        device=device,
        capacity_points=(
            delta.point_count
            if isinstance(delta, DenseScene)
            else delta.stats.resident_points
        ),
    )

    scene_image = layer.render(delta.resident_geometries)

    canvas.paste(
        Image.fromarray(scene_image, mode="RGB"),
        (layout.scene.x, layout.scene.y),
    )

    draw = ImageDraw.Draw(canvas)
    _draw_polyline(
        draw,
        delta.trajectory_points,
        camera,
        layout.scene,
        trajectory_colors(len(delta.trajectory_points)),
        width=3,
    )
    if len(delta.loop_segments):
        for segment in delta.loop_segments:
            _draw_polyline(
                draw,
                segment,
                camera,
                layout.scene,
                np.asarray(LOOP_ORANGE, dtype=np.float64)[None] / 255.0,
                width=4,
            )

    _draw_camera_frustum(draw, delta.current_pose_c2w, camera, layout.scene)

    if isinstance(delta, SceneDelta) and diagnostics is None:
        diagnostics = delta.frame_diagnostics

    _paste_panel(
        canvas,
        None if diagnostics is None else diagnostics.rgb,
        layout.rgb,
    )
    _paste_panel(
        canvas,
        None if diagnostics is None else depth_image(diagnostics.depth),
        layout.depth,
    )
    _paste_panel(
        canvas,
        None if diagnostics is None else confidence_image(diagnostics.confidence),
        layout.confidence,
    )

    labels = dashboard_text(
        delta,
        phase=phase,
        ipgo_triggered=ipgo_triggered,
        active_loops=active_loops,
        frame_ordinal=frame_ordinal,
        frame_total=frame_total,
        dense_progress=dense_progress,
    )
    small = pillow_font(max(9, round(height * 0.025)))

    status_rect = layout.status
    metrics_rect = layout.metrics
    if dense_progress is not None and phase in ("dense_optimization", "complete"):
        gutter = layout.status.x
        status_width = max(
            layout.status.width,
            int(np.ceil(small.getlength(labels.status))),
        )
        status_width = min(status_width, layout.scene.width - 3 * gutter)
        status_rect = Rect(
            layout.status.x,
            layout.status.y,
            status_width,
            layout.status.height,
        )
        metrics_x = status_rect.x + status_rect.width + gutter
        metrics_rect = Rect(
            metrics_x,
            layout.metrics.y,
            max(1, layout.scene.width - metrics_x - gutter),
            layout.metrics.height,
        )

        bar_y = status_rect.y + status_rect.height + 3
        bar_height = max(2, round(height * 0.003))
        draw.rectangle(
            (
                status_rect.x,
                bar_y,
                status_rect.x + status_rect.width - 1,
                bar_y + bar_height - 1,
            ),
            fill=PANEL_BACKGROUND,
        )
        filled_width = round(status_rect.width * dense_progress / 100)
        if filled_width:
            draw.rectangle(
                (
                    status_rect.x,
                    bar_y,
                    status_rect.x + filled_width - 1,
                    bar_y + bar_height - 1,
                ),
                fill=ACCENT,
            )

    _draw_text_clipped(
        canvas,
        status_rect,
        labels.status,
        color=ACCENT,
        font=small,
    )
    _draw_text_clipped(
        canvas,
        metrics_rect,
        labels.metrics,
        color=DIM,
        font=small,
        align="right",
    )
    for rect, text_value in (
        (layout.rgb_label, labels.rgb_label),
        (layout.depth_label, labels.depth_label),
        (layout.confidence_label, labels.confidence_label),
    ):
        _draw_text_clipped(canvas, rect, text_value, color=DIM, font=small)

    _draw_text_clipped(
        canvas,
        layout.loop,
        labels.loop,
        color=LOOP_ORANGE if active_loops else DIM,
        font=small,
    )

    return np.asarray(canvas)


@dataclass(frozen=True)
class PreparedSystemVideo:
    recording: VisualizationRecording
    timeline: PlaybackTimeline
    config: VisualizationConfig
    dense: DenseScene
    camera: DisplayCamera
    bounds: Bounds3D
    schedule: WallClockSchedule
    hold_frames: int
    online_points: int
    frame_ids: np.ndarray
    device: str = "cpu"


@dataclass(frozen=True)
class SystemDisplayState:
    scene: SceneDelta | DenseScene
    diagnostics: FrameDiagnosticsEvent | None
    phase: str
    ipgo_triggered: bool
    canonical: bool
    holding: bool
    source_time: float
    active_loops: int
    frame_ordinal: int
    frame_total: int
    dense_progress: int | None = None


def prepare_system_video(
    run: Path,
    *,
    fps: int = 30,
    speed: float = 0.0,
    hold_seconds: float = 2.0,
    width: int = 1920,
    height: int = 1080,
    points_per_anchor: int = 12_000,
    min_confidence: float = 2.0,
    device: str = "cpu",
) -> PreparedSystemVideo:
    """Audit the complete run and frame every online revision plus final geometry."""
    if width < 640 or height < 360 or width % 2 or height % 2:
        raise ValueError("Video dimensions must be even and at least 640x360")

    if fps < 1:
        raise ValueError("--fps must be positive")

    if not np.isfinite(hold_seconds) or hold_seconds < 0:
        raise ValueError("--hold-seconds must be finite and nonnegative")

    if points_per_anchor < 1:
        raise ValueError("--points-per-anchor must be positive")

    if not np.isfinite(min_confidence) or min_confidence < 1:
        raise ValueError("--min-confidence must be finite and at least 1")

    config = VisualizationConfig(
        points_per_anchor=points_per_anchor,
        raw_conf_threshold=min_confidence,
    )

    device = _validate_device(device)

    root = Path(run).expanduser().resolve()

    lower = np.full(3, np.inf)
    upper = np.full(3, -np.inf)
    pose_lower = np.full(3, np.inf)
    pose_upper = np.full(3, -np.inf)

    def include_scene(value: SceneDelta | DenseScene) -> None:
        nonlocal lower, upper, pose_lower, pose_upper
        if value.world_bounds is not None:
            lower = np.minimum(lower, value.world_bounds.minimum)
            upper = np.maximum(upper, value.world_bounds.maximum)

        if len(value.trajectory_points):
            lower = np.minimum(lower, value.trajectory_points.min(axis=0))
            upper = np.maximum(upper, value.trajectory_points.max(axis=0))
            pose_lower = np.minimum(pose_lower, value.trajectory_points.min(axis=0))
            pose_upper = np.maximum(pose_upper, value.trajectory_points.max(axis=0))

        if value.current_pose_c2w is not None:
            frustum, _lines = camera_frustum(value.current_pose_c2w)
            lower = np.minimum(lower, frustum.min(axis=0))
            upper = np.maximum(upper, frustum.max(axis=0))
            pose_lower = np.minimum(pose_lower, frustum.min(axis=0))
            pose_upper = np.maximum(pose_upper, frustum.max(axis=0))

    scan = SceneModel(config, device=device, materialize_resident_geometries=False)
    tracker = DisplayCameraTracker()
    latest = None

    def observe(recorded: RecordedEvent) -> None:
        nonlocal latest
        _sequence, _occurred_at, event = recorded
        if isinstance(
            event,
            (FrameStartedEvent, RuntimePhaseEvent, DenseProgressEvent),
        ):
            return

        latest = scan.apply(event)
        if latest is not None:
            include_scene(latest)

            if isinstance(
                event,
                (
                    AnchorPoseEvent,
                    FrameLinkEvent,
                    AnchorPoseRevisionEvent,
                    PgoStateEvent,
                ),
            ):
                tracker.observe(latest.trajectory_poses_c2w)

    history = load_run(root, "Ours", observer=observe)
    # Only metadata from the online scan is needed once the viewport is fixed.
    del scan

    try:
        keyframes = load_keyframes(root)
    except (EOFError, OSError, ValueError, zipfile.BadZipFile) as error:
        raise ValueError(f"{root}: invalid final keyframe geometry: {error}") from error

    dense = build_dense_scene(keyframes, history.final, config, device=device)
    del keyframes
    include_scene(dense)

    schedule = sample_wall_clock(history.timeline, fps, speed)

    if latest is None or latest.frame_diagnostics is None:
        raise ValueError("Recording contains no usable RGB/depth/confidence diagnostics")

    bounds = Bounds3D(lower, upper)
    layout = DashboardLayout.for_size(width, height)
    camera = _camera_for_scene(
        bounds,
        None,
        poses_c2w=latest.trajectory_poses_c2w,
        tracker=tracker,
        aspect=layout.scene.width / layout.scene.height,
    )
    camera = fit_fixed_camera(
        dense,
        camera,
        Bounds3D(pose_lower, pose_upper),
        aspect=layout.scene.width / layout.scene.height,
    )

    return PreparedSystemVideo(
        history.recording,
        history.timeline,
        config,
        dense,
        camera,
        bounds,
        schedule,
        hold_frame_count(hold_seconds, fps),
        latest.stats.resident_points,
        history.frame_ids,
        device,
    )


def system_playback_states(video: PreparedSystemVideo) -> Iterator[SystemDisplayState]:
    """Replay online events and atomically switch at recorded completion."""
    scene = SceneModel(video.config, device=video.device)
    scheduler = RecordedEventCursor(video.recording, video.timeline)
    latest = scene.snapshot()
    diagnostics = latest.frame_diagnostics
    active_loop_updates = ActiveLoopTracker()
    active_loops = 0
    frame_ordinal = 0
    frame_total = len(video.frame_ids)
    dense_progress = None

    for elapsed, fence in zip(
        video.schedule.source_times,
        video.schedule.read_fences,
        strict=True,
    ):
        source_time = float(elapsed)
        phase = video.timeline.phase_at(source_time)
        ipgo_triggered = False
        for _sequence, _occurred_at, event in scheduler.advance(source_time, fence):
            if isinstance(event, DenseProgressEvent):
                dense_progress = event.percent
                continue

            if isinstance(event, (FrameStartedEvent, RuntimePhaseEvent)):
                continue

            latest = scene.apply(event)
            diagnostics = latest.frame_diagnostics
            if diagnostics is not None:
                frame_index = int(
                    np.searchsorted(video.frame_ids, diagnostics.frame_id)
                )
                if (
                    frame_index >= frame_total
                    or video.frame_ids[frame_index] != diagnostics.frame_id
                ):
                    raise ValueError("diagnostics reference an unknown physical frame")

                frame_ordinal = frame_index + 1

            if isinstance(event, PgoStateEvent) and not latest.ignored_revision:
                owners = tuple(
                    owner for owner, _first, _second in event.active_loop_edges
                )
                ipgo_triggered = (
                    active_loop_updates.observe(owners) or ipgo_triggered
                )
                active_loops = latest.stats.active_loops

        canonical = phase == "complete"
        if canonical:
            # Completion is the audited last event; release online local geometry.
            scene = None
            latest = None

        shown = video.dense if canonical else latest
        yield SystemDisplayState(
            shown,
            diagnostics,
            phase,
            ipgo_triggered,
            canonical,
            False,
            source_time,
            active_loops,
            frame_ordinal,
            frame_total,
            dense_progress,
        )

    scheduler.require_complete()

    for _index in range(video.hold_frames):
        yield SystemDisplayState(
            video.dense,
            diagnostics,
            "complete",
            False,
            True,
            True,
            video.timeline.completed_at,
            active_loops,
            frame_ordinal,
            frame_total,
            dense_progress,
        )


def _render_system_video(
    video: PreparedSystemVideo,
    output: Path,
    *,
    device: str,
    width: int,
    height: int,
    fps: int,
    bitrate: int,
) -> None:
    import av

    layout = DashboardLayout.for_size(width, height)
    online_layer = _HeadlessMapLayer(
        camera=video.camera,
        width=layout.scene.width,
        height=layout.scene.height,
        device=device,
        capacity_points=video.online_points,
    )
    dense_layer = None

    with av.open(str(output), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.bit_rate = bitrate

        for state in system_playback_states(video):
            if state.canonical and dense_layer is None:
                online_layer = None
                dense_layer = _HeadlessMapLayer(
                    camera=video.camera,
                    width=layout.scene.width,
                    height=layout.scene.height,
                    device=device,
                    capacity_points=video.dense.point_count,
                )

            pixels = render_dashboard_frame(
                state.scene,
                phase=state.phase,
                camera=video.camera,
                width=width,
                height=height,
                device=device,
                ipgo_triggered=state.ipgo_triggered,
                active_loops=state.active_loops,
                frame_ordinal=state.frame_ordinal,
                frame_total=state.frame_total,
                diagnostics=state.diagnostics,
                map_layer=dense_layer if state.canonical else online_layer,
                dense_progress=state.dense_progress,
            )

            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)


def _validate_device(device: str) -> str:
    try:
        selected = torch.device(device)
    except (ValueError, RuntimeError) as error:
        raise ValueError(f"Invalid --device {device!r}; use cpu or cuda:N") from error

    if selected.type == "cpu" and selected.index is None:
        return "cpu"

    if selected.type != "cuda":
        raise ValueError("--device must be cpu or cuda:N")

    if not torch.cuda.is_available():
        raise ValueError(f"Requested {device}, but CUDA is unavailable")

    index = selected.index if selected.index is not None else torch.cuda.current_device()
    if index >= torch.cuda.device_count():
        raise ValueError(f"Requested CUDA device {index} does not exist")
    return f"cuda:{index}"


def render_system(
    run: Path,
    output: Path,
    *,
    device: str = "cuda:0",
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    speed: float = 0.0,
    hold_seconds: float = 2.0,
    bitrate: int = 8_000_000,
    points_per_anchor: int = 12_000,
    min_confidence: float = 2.0,
) -> None:
    """Render only an audited self-contained record run to one exact new MP4."""
    output = Path(output).expanduser()

    if output.suffix != ".mp4":
        raise ValueError("--output must have the exact .mp4 extension")

    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")

    if bitrate < 1:
        raise ValueError("--bitrate must be positive")

    device = _validate_device(device)
    video = prepare_system_video(
        run,
        fps=fps,
        speed=speed,
        hold_seconds=hold_seconds,
        width=width,
        height=height,
        points_per_anchor=points_per_anchor,
        min_confidence=min_confidence,
        device=device,
    )

    def encode(staged: Path) -> None:
        _render_system_video(
            video,
            staged,
            device=device,
            width=width,
            height=height,
            fps=fps,
            bitrate=bitrate,
        )

    publish_mp4(output, encode)
