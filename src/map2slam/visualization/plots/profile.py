"""Render completed profile evidence on its shared invocation wall clock."""

from __future__ import annotations


from io import BytesIO
from pathlib import Path
from map2slam.io.profile import ProfileEvidence, load_profile


COMPONENTS = (
    ("Tracking", ("tracking_frontend_wall",), 2, 0.0),
    (
        "Loop Retrieval",
        ("loop_retrieval_descriptor_wall", "loop_retrieval_search_wall"),
        1,
        0.225,
    ),
    ("Pairwise Geometry", ("pairwise_geometry_wall",), 1, 0.075),
    ("Segment Geometry", ("prefix_query_total",), 1, -0.075),
    (
        "Dense Optimization",
        ("dense_prepare_wall", "dense_anchor_solve_wall"),
        1,
        -0.225,
    ),
    (
        "Incremental Pose Graph Optimization",
        ("async_pgo_batch",),
        0,
        0.0,
    ),
)

COLORS = {
    "Tracking": "#0072B2",
    "Loop Retrieval": "#E69F00",
    "Pairwise Geometry": "#D55E00",
    "Segment Geometry": "#7B3294",
    "Dense Optimization": "#009E73",
    "Incremental Pose Graph Optimization": "#555555",
}


def _first_input_time(evidence: ProfileEvidence) -> float:
    """Use the online input loop, rather than process setup, as time zero."""
    for stage in ("tracking_loop_wall", "tracking_frontend_wall"):
        starts = [
            row["start_s"]
            for row in evidence.timings
            if row["clock"] == "wall" and row["stage"] == stage
        ]

        if starts:
            return min(starts)

    raise ValueError("Profile requires tracking wall spans")


def _component_spans(evidence: ProfileEvidence, origin: float):
    """Select the six public system components used in the paper profile."""
    stages = {
        stage: component
        for component, component_stages, _lane, _offset in COMPONENTS
        for stage in component_stages
    }
    spans = {component: [] for component, *_rest in COMPONENTS}

    for row in evidence.timings:
        component = stages.get(row["stage"])

        if row["clock"] != "wall" or component is None:
            continue

        start = max(0.0, row["start_s"] - origin)
        end = row["end_s"] - origin

        if end > start:
            spans[component].append((start, end))

    return spans


def render_profile(evidence: ProfileEvidence):
    """Render the paper-facing two-panel component and memory profile."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        from matplotlib.lines import Line2D
    except ImportError as exc:
        raise ImportError('Install visualization dependencies: pip install -e ".[viz]"') from exc

    import numpy as np

    from map2slam.visualization.style import configure_matplotlib

    configure_matplotlib()
    matplotlib.rcParams.update(
        {
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    origin = _first_input_time(evidence)
    spans = _component_spans(evidence, origin)
    activity_end = max(end for rows in spans.values() for _start, end in rows)

    sample_end = max((row["time_s"] - origin for row in evidence.gpu), default=0.0)
    duration = max(activity_end, sample_end)
    xmax = max(5.0, float(np.ceil(duration / 5.0) * 5.0))

    figure = plt.figure(figsize=(8.4, 4.15), facecolor="white")
    grid = figure.add_gridspec(2, 1, height_ratios=(1.0, 1.0))
    activity = figure.add_subplot(grid[0])
    memory = figure.add_subplot(grid[1], sharex=activity)

    for lane in (2, 1, 0):
        activity.hlines(
            lane,
            0,
            xmax,
            color="#eeeeee",
            linewidth=0.7,
            zorder=0,
        )

    for component, _stages, lane, offset in COMPONENTS:
        if not spans[component]:
            continue

        segments = [
            [(start, lane + offset), (end, lane + offset)]
            for start, end in spans[component]
        ]
        activity.add_collection(
            LineCollection(
                segments,
                colors=COLORS[component],
                linewidths=5.0 if lane != 1 else 3.5,
                capstyle="butt",
                zorder=3,
            )
        )

    activity.set_ylim(-0.45, 2.45)
    activity.set_yticks(
        [2, 1, 0],
        ["GPU 0 activities", "GPU 1 activities", "CPU activities"],
    )
    activity.tick_params(axis="x", bottom=False, labelbottom=False)
    activity.tick_params(axis="y", length=0, pad=5)
    for spine in activity.spines.values():
        spine.set_visible(False)

    handles = [
        Line2D([0], [0], color=COLORS[component], linewidth=5.0)
        for component, *_rest in COMPONENTS
        if spans[component]
    ]
    labels = [
        component
        for component, *_rest in COMPONENTS
        if spans[component]
    ]
    activity.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.08),
        frameon=False,
        ncol=3,
        columnspacing=1.6,
        handlelength=2.8,
    )

    physical = sorted({row["physical_index"] for row in evidence.gpu})
    for index, device in enumerate(physical):
        rows = [row for row in evidence.gpu if row["physical_index"] == device]
        sample_times = np.asarray([row["time_s"] - origin for row in rows])
        sample_values = np.asarray([row["memory_mib"] / 1024.0 for row in rows])
        visible = (sample_times >= 0.0) & (sample_times <= xmax)

        if np.any(sample_times < 0.0):
            previous = np.flatnonzero(sample_times < 0.0)[-1]
            times = np.concatenate(([0.0], sample_times[visible]))
            values = np.concatenate(([sample_values[previous]], sample_values[visible]))
        elif np.any(visible):
            times = sample_times[visible]
            values = sample_values[visible]
        else:
            nearest = int(np.argmin(np.abs(sample_times)))
            times = np.asarray([0.0])
            values = np.asarray([sample_values[nearest]])

        memory.plot(
            times,
            values,
            color=plt.get_cmap("tab10")(index % 10),
            linewidth=1.05,
            label=f"GPU {device} VRAM",
        )

    if physical:
        memory.legend(
            frameon=False,
            loc="upper right",
            ncol=min(3, len(physical)),
        )
    memory.set_ylabel("VRAM (GiB)")

    peak = max((row["memory_mib"] / 1024.0 for row in evidence.gpu), default=0.0)
    memory.set_ylim(0, max(1.0, float(np.ceil(peak * 1.1 / 2.0) * 2.0)))

    memory.set_xlabel("Elapsed time since first input (s)")
    memory.grid(axis="y", color="#d8d8d8", linewidth=0.45)
    memory.spines["top"].set_visible(False)
    memory.spines["right"].set_visible(False)

    activity.set_xlim(0, xmax)
    figure.tight_layout(pad=0.35, h_pad=0.25)

    return figure


def plot_profile(run: Path, output: Path) -> None:
    """Write exactly one new PNG or PDF without derived evidence or sidecars."""
    output = Path(output).expanduser()

    if output.suffix.lower() not in {".png", ".pdf"}:
        raise ValueError("--output must have a .png or .pdf extension")

    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")

    evidence = load_profile(run)

    figure = render_profile(evidence)
    import matplotlib.pyplot as plt

    try:
        buffer = BytesIO()
        metadata = {"Creator": "Map2SLAM"}
        if output.suffix.lower() == ".pdf":
            metadata.update({"CreationDate": None, "ModDate": None})

        figure.savefig(
            buffer,
            format=output.suffix.lower()[1:],
            dpi=220,
            bbox_inches="tight",
            pad_inches=0.03,
            facecolor="white",
            metadata=metadata,
        )

        output.parent.mkdir(parents=True, exist_ok=True)

        with output.open("xb") as stream:
            stream.write(buffer.getvalue())
    finally:
        plt.close(figure)
