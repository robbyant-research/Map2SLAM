"""Render online trajectory progress and canonical completion to MP4."""

from __future__ import annotations

import math

import numpy as np


from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
from map2slam.evaluation.trajectory import align_points
from map2slam.visualization.view import (
    apply_transform,
    canonical_display_transform,
    choose_top_axes,
    trajectory_bounds,
)
from map2slam.visualization.video.playback import (
    Cursor,
    History,
    load_run,
    publish_mp4,
)


@dataclass(frozen=True)
class ProgressSchedule:
    """Fixed-length samples of physical input progress."""

    ordinals: np.ndarray
    duration: float
    fps: int

    def __post_init__(self) -> None:
        ordinals = np.array(self.ordinals, dtype=np.int64, copy=True)

        if ordinals.ndim != 1 or not len(ordinals):
            raise ValueError("trajectory progress schedule requires output frames")

        if np.any(ordinals < 0) or np.any(np.diff(ordinals) < 0):
            raise ValueError("trajectory progress schedule must be monotone")

        if self.fps < 1 or not np.isfinite(self.duration) or self.duration <= 0.0:
            raise ValueError("trajectory progress schedule metadata is invalid")

        ordinals.setflags(write=False)
        object.__setattr__(self, "ordinals", ordinals)

    @property
    def frame_count(self) -> int:
        return len(self.ordinals)


@dataclass(frozen=True)
class PreparedVideo:
    histories: tuple[History, ...]
    alignments: tuple[tuple[float, np.ndarray, np.ndarray], ...]
    display: np.ndarray
    reference: np.ndarray | None
    axes: tuple[int, int]
    bounds: tuple[tuple[float, float], tuple[float, float]]
    schedule: ProgressSchedule

    def transform(self, run_index: int, xyz: np.ndarray) -> np.ndarray:
        scale, rotation, translation = self.alignments[run_index]
        aligned = scale * (xyz @ rotation.T) + translation

        return apply_transform(aligned, self.display)


@dataclass(frozen=True)
class DisplayState:
    xyz: np.ndarray
    ordinal: int
    status: str
    phase: str
    ipgo_triggered: bool
    canonical: bool
    holding: bool
    progress: float


def _progress_schedule(
    histories: tuple[History, ...],
    *,
    duration: float,
    fps: int,
) -> ProgressSchedule:
    """Map equal output intervals to equal physical-frame progress."""
    if fps < 1:
        raise ValueError("--fps must be positive")

    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError("--duration must be finite and positive")

    frame_ids = histories[0].frame_ids
    timestamps = histories[0].timestamps
    for history in histories[1:]:
        if not np.array_equal(history.frame_ids, frame_ids) or not np.array_equal(
            history.timestamps,
            timestamps,
        ):
            raise ValueError(
                "Compared runs must have identical physical frame populations"
            )

    first_visible = max(
        int(np.searchsorted(frame_ids, history.updates[0].frame_id))
        for history in histories
    )
    frame_count = max(1, int(round(duration * fps)))
    if frame_count == 1:
        ordinals = np.asarray([len(frame_ids) - 1], dtype=np.int64)
    else:
        online = np.rint(
            np.linspace(first_visible, len(frame_ids) - 1, frame_count - 1)
        ).astype(np.int64)
        ordinals = np.concatenate((online, [len(frame_ids) - 1]))

    return ProgressSchedule(ordinals, float(duration), int(fps))


def prepare_video(
    runs: list[Path],
    labels: list[str] | None = None,
    *,
    fps: int = 30,
    duration: float = 10.0,
    axes: str = "auto",
) -> PreparedVideo:
    """Fit once per run and scan every online state for a shared fixed viewport."""
    if not runs:
        raise ValueError("At least one --run is required")

    if axes not in ("auto", "xy", "xz", "yz"):
        raise ValueError("--axes must be auto, xy, xz or yz")

    if labels is None:
        labels = ["Ours"] if len(runs) == 1 else [Path(run).name for run in runs]

    if len(labels) != len(runs) or any(not label.strip() for label in labels):
        raise ValueError("Supply exactly one nonempty --label per --run")

    histories = tuple(
        load_run(run, label) for run, label in zip(runs, labels, strict=True)
    )

    reference = histories[0].reference
    for history in histories[1:]:
        other = history.reference
        if (reference is None) != (other is None):
            raise ValueError("Compared runs must have compatible reference presence")

        if reference is not None and (
            not np.array_equal(reference.frame_ids, other.frame_ids)
            or not np.array_equal(reference.timestamps, other.timestamps)
            or not np.array_equal(reference.poses_c2w, other.poses_c2w, equal_nan=True)
        ):
            raise ValueError(
                "Compared runs must have identical reference populations and values"
            )

    alignments = []
    finals = []
    for history in histories:
        final_xyz = history.final.poses_c2w[:, :3, 3]
        alignment = (1.0, np.eye(3), np.zeros(3))

        if reference is not None:
            finite = np.isfinite(history.reference.poses_c2w).all(axis=(1, 2))
            alignment = align_points(
                final_xyz[finite],
                history.reference.poses_c2w[finite, :3, 3],
            )

        scale, rotation, translation = alignment
        alignments.append(alignment)
        finals.append(scale * (final_xyz @ rotation.T) + translation)

    orientation_source = (
        reference.poses_c2w[:, :3, 3]
        if reference is not None
        else np.concatenate(finals, axis=0)
    )
    selected = (
        choose_top_axes(orientation_source)
        if axes == "auto"
        else tuple("xyz".index(letter) for letter in axes)
    )

    try:
        display = canonical_display_transform(orientation_source, selected)
    except ValueError:
        finite_source = orientation_source[np.isfinite(orientation_source).all(axis=1)]

        if not len(finite_source):
            raise ValueError("No finite reference positions for display orientation")

        display = np.eye(4)
        display[:3, 3] = -np.median(finite_source, axis=0)

    displayed_reference = (
        apply_transform(orientation_source, display)
        if reference is not None
        else None
    )

    lower = np.full(3, np.inf)
    upper = np.full(3, -np.inf)
    for history, alignment, final_xyz in zip(histories, alignments, finals, strict=True):
        scale, rotation, translation = alignment
        cursor = Cursor(history)
        while cursor.index < len(history.updates):
            cursor.apply_next()
            aligned = scale * (cursor.xyz @ rotation.T) + translation
            shown = apply_transform(aligned, display)
            lower = np.minimum(lower, shown.min(axis=0))
            upper = np.maximum(upper, shown.max(axis=0))

        shown_final = apply_transform(final_xyz, display)
        lower = np.minimum(lower, shown_final.min(axis=0))
        upper = np.maximum(upper, shown_final.max(axis=0))

    if displayed_reference is not None:
        finite_reference = displayed_reference[
            np.isfinite(displayed_reference).all(axis=1)
        ]
        lower = np.minimum(lower, finite_reference.min(axis=0))
        upper = np.maximum(upper, finite_reference.max(axis=0))

    bounds = trajectory_bounds(np.stack((lower, upper)), selected)

    schedule = _progress_schedule(histories, duration=duration, fps=fps)

    return PreparedVideo(
        histories,
        tuple(alignments),
        display,
        displayed_reference,
        selected,
        bounds,
        schedule,
    )


def playback_states(video: PreparedVideo) -> Iterator[tuple[DisplayState, ...]]:
    """Replay each run over one shared fixed-length physical progress axis."""
    cursors = [Cursor(history) for history in video.histories]
    last_index = video.schedule.frame_count - 1
    last_ordinal = len(video.histories[0].frame_ids) - 1

    for frame_index, ordinal in enumerate(video.schedule.ordinals):
        canonical = frame_index == last_index
        states = []
        for index, (history, cursor) in enumerate(
            zip(video.histories, cursors, strict=True)
        ):
            ipgo_triggered = False
            while cursor.index < len(history.updates):
                update = history.updates[cursor.index]
                update_ordinal = int(
                    np.searchsorted(history.frame_ids, update.frame_id)
                )
                if not canonical and update_ordinal > ordinal:
                    break

                ipgo_triggered = cursor.apply_next() or ipgo_triggered

            xyz = history.final.poses_c2w[:, :3, 3] if canonical else cursor.xyz
            status = (
                "Complete"
                if canonical
                else "Tracking · iPGO" if ipgo_triggered else "Tracking"
            )
            states.append(
                DisplayState(
                    video.transform(index, xyz),
                    last_ordinal if canonical else int(ordinal),
                    status,
                    "complete" if canonical else "tracking",
                    ipgo_triggered,
                    canonical,
                    False,
                    frame_index / max(1, last_index),
                )
            )

        yield tuple(states)


def _distance_fractions(xyz: np.ndarray) -> np.ndarray:
    if not len(xyz):
        return np.empty(0, dtype=np.float64)

    distance = np.concatenate(
        (np.zeros(1), np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1)))
    )
    if distance[-1] <= np.finfo(float).eps:
        return np.linspace(0.0, 1.0, len(xyz))
    return distance / distance[-1]


def _render_video(
    video: PreparedVideo,
    output: Path,
    fps: int,
    width: int,
    height: int,
) -> None:
    try:
        import matplotlib
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.collections import LineCollection
        from matplotlib.figure import Figure
        from matplotlib.font_manager import FontProperties
        from matplotlib.transforms import ScaledTranslation
    except ImportError as error:
        raise ImportError(
            "Trajectory video requires Matplotlib; install map2slam[viz]"
        ) from error

    import av

    from map2slam.visualization.style import configure_matplotlib, font_path

    configure_matplotlib()
    font = FontProperties(fname=str(font_path()))
    figure = Figure(figsize=(width / 100, height / 100), dpi=100, facecolor="white")
    canvas = FigureCanvasAgg(figure)

    columns = min(len(video.histories), 3)
    rows = int(math.ceil(len(video.histories) / columns))
    units = "m" if video.reference is not None else "estimate units"
    artists = []
    colormap = matplotlib.colormaps["turbo"]
    canvas_scale = min(width / 1920, height / 1080)
    visual_scale = min(width / columns / 640, height / rows / 540)
    comparison = len(video.histories) > 1
    font_scale = (
        min(canvas_scale, width / columns / 960, height / rows / 540)
        if comparison
        else canvas_scale
    )

    title_font_size = max(10 if comparison else 14, 42 * font_scale)
    status_font_size = max(7 if comparison else 9, 24 * font_scale)
    progress_font_size = max(7 if comparison else 8, 22 * font_scale)
    axis_font_size = max(8, 18 * canvas_scale)
    tick_font_size = max(7, 14 * canvas_scale)
    title_y = 1 if comparison else 1.12
    status_y = 1 if comparison else 1.035
    progress_x = 0 if comparison else 1
    progress_y = 1 if comparison else 1.035
    progress_alignment = "left" if comparison else "right"

    for index, history in enumerate(video.histories):
        axis = figure.add_subplot(rows, columns, index + 1)
        axis.set_xlim(*video.bounds[0])
        axis.set_ylim(*video.bounds[1])
        axis.set_aspect("equal", adjustable="box")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.grid(True, color="#D0D0D0", linewidth=0.55, zorder=0)
        axis.set_xlabel(
            f"{'XYZ'[video.axes[0]]} ({units})",
            fontproperties=font,
            fontsize=axis_font_size,
        )
        axis.set_ylabel(
            f"{'XYZ'[video.axes[1]]} ({units})",
            fontproperties=font,
            fontsize=axis_font_size,
        )
        for tick in axis.get_xticklabels() + axis.get_yticklabels():
            tick.set_fontproperties(font)
            tick.set_fontsize(tick_font_size)

        linewidth = max(0.8, 1.7 * visual_scale)
        if video.reference is not None:
            axis.plot(
                video.reference[:, video.axes[0]],
                video.reference[:, video.axes[1]],
                color="#C8C8C8",
                linewidth=linewidth,
                zorder=1,
            )

        line = LineCollection([], linewidths=linewidth, zorder=2)
        axis.add_collection(line)
        endpoint = axis.scatter(
            [],
            [],
            s=max(12, 42 * visual_scale**2),
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
        )

        text_options = {
            "fontproperties": font,
            "clip_on": False,
        }
        if comparison:
            progress_offset = 2.0
            status_offset = progress_offset + 1.5 * progress_font_size
            title_offset = status_offset + 1.5 * status_font_size
            title_transform = axis.transAxes + ScaledTranslation(
                0,
                title_offset / 72,
                figure.dpi_scale_trans,
            )
            status_transform = axis.transAxes + ScaledTranslation(
                0,
                status_offset / 72,
                figure.dpi_scale_trans,
            )
            progress_transform = axis.transAxes + ScaledTranslation(
                0,
                progress_offset / 72,
                figure.dpi_scale_trans,
            )
            header_alignment = "bottom"
        else:
            title_transform = axis.transAxes
            status_transform = axis.transAxes
            progress_transform = axis.transAxes
            header_alignment = "baseline"

        axis.text(
            0.5,
            title_y,
            history.name,
            ha="center",
            va=header_alignment,
            fontsize=title_font_size,
            transform=title_transform,
            **text_options,
        )
        status = axis.text(
            0,
            status_y,
            "",
            color="#555555",
            va=header_alignment,
            fontsize=status_font_size,
            transform=status_transform,
            **text_options,
        )
        progress = axis.text(
            progress_x,
            progress_y,
            "",
            ha=progress_alignment,
            color="#555555",
            va=header_alignment,
            fontsize=progress_font_size,
            transform=progress_transform,
            **text_options,
        )
        artists.append((line, endpoint, status, progress))

    layout_rect = (0, 0, 1, 0.97) if comparison else None
    figure.tight_layout(
        pad=0.8,
        h_pad=3.2,
        w_pad=1.4,
        rect=layout_rect,
    )

    try:
        with av.open(str(output), mode="w") as container:
            stream = container.add_stream("libx264", rate=fps)
            stream.width = width
            stream.height = height
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "18", "preset": "medium"}

            for states in playback_states(video):
                for history, state, artist in zip(
                    video.histories, states, artists, strict=True
                ):
                    line, endpoint, status, progress = artist
                    coordinates = state.xyz[:, video.axes]
                    fractions = _distance_fractions(state.xyz)
                    segments = np.stack((coordinates[:-1], coordinates[1:]), axis=1)
                    line.set_segments(segments)
                    line.set_color(colormap(fractions[1:]))

                    endpoint_positions = (
                        coordinates[-1:]
                        if len(coordinates)
                        else np.empty((0, 2))
                    )
                    endpoint.set_offsets(endpoint_positions)
                    if len(coordinates):
                        endpoint.set_facecolors(colormap(fractions[-1:]))

                    status.set_text(state.status)
                    progress.set_text(
                        f"Frame {state.ordinal + 1:,} / {len(history.frame_ids):,}"
                    )

                canvas.draw()
                pixels = np.asarray(canvas.buffer_rgba())[:, :, :3].copy()

                frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                for packet in stream.encode(frame):
                    container.mux(packet)

            for packet in stream.encode():
                container.mux(packet)
    finally:
        figure.clear()


def render_trajectory(
    runs: list[Path],
    output: Path,
    *,
    labels: list[str] | None = None,
    fps: int = 30,
    duration: float = 10.0,
    width: int = 1920,
    height: int = 1080,
    axes: str = "auto",
) -> None:
    """Stage encoding beside the destination and publish exactly one new MP4."""
    output = Path(output).expanduser()

    if output.suffix != ".mp4":
        raise ValueError("--output must have the exact .mp4 extension")

    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")

    if width < 640 or height < 360 or width % 2 or height % 2:
        raise ValueError("Video dimensions must be even and at least 640x360")

    video = prepare_video(
        runs,
        labels,
        fps=fps,
        duration=duration,
        axes=axes,
    )

    publish_mp4(
        output,
        lambda staged: _render_video(video, staged, fps, width, height),
    )
