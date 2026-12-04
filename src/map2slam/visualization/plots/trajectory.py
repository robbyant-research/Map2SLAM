"""Prepare and render final trajectories with one global Sim(3) fit."""

from __future__ import annotations


import numpy as np


from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from map2slam.evaluation.trajectory import align_points
from map2slam.io.run import read_trajectory_csv
from map2slam.visualization.view import (
    apply_transform,
    canonical_display_transform,
    choose_top_axes,
    trajectory_bounds,
)


AXIS_NAMES = ("X", "Y", "Z")


@dataclass(frozen=True)
class DisplayTrajectory:
    """Shared display coordinates and viewport for static and video consumers."""

    reference: np.ndarray | None
    estimate: np.ndarray
    axes: tuple[int, int]
    bounds: tuple[tuple[float, float], tuple[float, float]]
    units: str


def prepare_trajectory(run: Path) -> DisplayTrajectory:
    """Read only final CSVs; retain every estimate and match finite reference IDs."""
    root = Path(run)

    result = read_trajectory_csv(root / "trajectory.csv")
    estimate = result.poses_c2w[:, :3, 3]

    if len(estimate) < 2:
        raise ValueError("A trajectory figure requires at least two estimated poses")

    reference = None
    units = "estimate units"
    reference_path = root / "reference.csv"
    if reference_path.exists():
        ground_truth = read_trajectory_csv(reference_path, allow_missing=True)

        finite = np.isfinite(ground_truth.poses_c2w).all(axis=(1, 2))
        records = dict(
            zip(
                ground_truth.frame_ids[finite],
                ground_truth.poses_c2w[finite, :3, 3],
                strict=True,
            )
        )

        matched = [
            index
            for index, frame_id in enumerate(result.frame_ids)
            if frame_id in records
        ]

        if len(matched) < 3:
            raise ValueError(
                "Reference cannot define global Sim(3) alignment: "
                "at least three finite matching reference poses are required"
            )

        reference = np.stack([records[result.frame_ids[index]] for index in matched])

        try:
            scale, rotation, translation = align_points(estimate[matched], reference)

            if scale <= np.finfo(float).eps:
                raise ValueError("Reference does not define a positive Sim(3) scale")
        except ValueError as error:
            raise ValueError(f"Reference global Sim(3) alignment failed: {error}") from error

        estimate = scale * (estimate @ rotation.T) + translation
        matched_ids = result.frame_ids[matched]
        reference_gaps = np.flatnonzero(np.diff(matched_ids) != 1) + 1
        reference = np.insert(reference, reference_gaps, np.nan, axis=0)
        units = "m"

    estimate_gaps = np.flatnonzero(np.diff(result.frame_ids) != 1) + 1
    estimate = np.insert(estimate, estimate_gaps, np.nan, axis=0)
    orientation_source = reference if reference is not None else estimate

    axes = choose_top_axes(orientation_source)
    try:
        transform = canonical_display_transform(orientation_source, axes)
    except ValueError:
        # Stationary and non-Manhattan paths use a centered native orientation.
        transform = np.eye(4)
        transform[:3, 3] = -np.nanmedian(orientation_source, axis=0)

    displayed_estimate = apply_transform(estimate, transform)
    displayed_reference = (
        apply_transform(reference, transform) if reference is not None else None
    )

    bounds_source = displayed_estimate
    if displayed_reference is not None:
        bounds_source = np.concatenate((displayed_reference, displayed_estimate), axis=0)

    bounds = trajectory_bounds(bounds_source, axes)

    return DisplayTrajectory(
        displayed_reference,
        displayed_estimate,
        axes,
        bounds,
        units,
    )


def render_figure(
    path: Path,
    gt: np.ndarray | None,
    estimate: np.ndarray,
    axes: tuple[int, int],
    bounds: tuple[tuple[float, float], tuple[float, float]],
    units: str = "m",
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.font_manager import FontProperties
    except ImportError as exc:
        raise ImportError('Install visualization dependencies: pip install -e ".[viz]"') from exc

    from map2slam.visualization.style import configure_matplotlib, font_path

    configure_matplotlib()
    font = FontProperties(fname=str(font_path()))

    figure = plt.figure(figsize=(6.4, 4.8), dpi=220, facecolor="white")

    axis = figure.add_subplot(111)
    axis.set_xlim(*bounds[0])
    axis.set_ylim(*bounds[1])
    axis.set_aspect("equal", adjustable="box")
    axis.set_facecolor("white")
    axis.grid(
        True,
        color="#9E9E9E",
        linewidth=0.65,
        linestyle="--",
        alpha=0.75,
        zorder=0,
    )
    axis.set_xlabel(
        f"{AXIS_NAMES[axes[0]]} ({units})",
        fontproperties=font,
        fontsize=11,
    )
    axis.set_ylabel(
        f"{AXIS_NAMES[axes[1]]} ({units})",
        fontproperties=font,
        fontsize=11,
    )

    for tick in axis.get_xticklabels() + axis.get_yticklabels():
        tick.set_fontproperties(font)
        tick.set_fontsize(9)

    axis.tick_params(width=0.8)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)

    if gt is not None:
        axis.plot(
            gt[:, axes[0]],
            gt[:, axes[1]],
            color="#1f77b4",
            linewidth=1.7,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=1,
        )

    axis.plot(
        estimate[:, axes[0]],
        estimate[:, axes[1]],
        color="#ff7f0e",
        linewidth=1.7,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=2,
    )

    for points, color, layer in ((gt, "#1f77b4", 3), (estimate, "#ff7f0e", 4)):
        if points is not None:
            axis.scatter(
                points[0, axes[0]],
                points[0, axes[1]],
                s=22,
                color=color,
                marker="o",
                edgecolors="none",
                zorder=layer,
            )

            axis.scatter(
                points[-1, axes[0]],
                points[-1, axes[1]],
                s=34,
                color=color,
                marker="x",
                linewidths=1.6,
                zorder=layer,
            )

    figure.tight_layout(pad=0.35)

    try:
        output_format = path.suffix.lower()[1:]
        metadata = {
            "Title": "Trajectory vs Ground Truth" if gt is not None else "Trajectory (unaligned)",
        }
        if output_format == "pdf":
            metadata.update(Subject="Trajectory visualization", Creator="Matplotlib PDF backend")

        with BytesIO() as buffer:
            figure.savefig(
                buffer,
                format=output_format,
                dpi=300,
                bbox_inches="tight",
                pad_inches=0.03,
                facecolor="white",
                metadata=metadata,
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(buffer.getbuffer())
    finally:
        plt.close(figure)


def plot_trajectory(run: Path, output: Path) -> None:
    """Write exactly the requested PNG/PDF, refusing to replace existing files."""
    output = Path(output).expanduser()

    if output.suffix.lower() not in (".png", ".pdf"):
        raise ValueError("--output must have a .png or .pdf extension")

    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")

    prepared = prepare_trajectory(run)

    render_figure(
        output,
        prepared.reference,
        prepared.estimate,
        prepared.axes,
        prepared.bounds,
        prepared.units,
    )
