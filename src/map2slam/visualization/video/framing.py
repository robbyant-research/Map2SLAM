"""Fixed overview framing that is insensitive to sparse depth extremes."""

from dataclasses import replace

import numpy as np
import torch

from map2slam.visualization.scene import Bounds3D, DenseScene
from map2slam.visualization.view import DisplayCamera


_FRAME_OCCUPANCY = 0.7


def fit_fixed_camera(
    scene: DenseScene,
    reference: DisplayCamera,
    required_bounds: Bounds3D,
    *,
    aspect: float,
) -> DisplayCamera:
    """Fit central 99.8% projected cloud ranges and every required pose extent.

    Sampling only bounds preparation limits its CPU memory. Rendering retains
    every original point. The same fixed rule applies to every recorded run.
    """
    if not np.isfinite(aspect) or aspect <= 0:
        raise ValueError("display camera aspect must be positive")

    basis = np.stack((reference.right, reference.up, reference.forward), axis=1)
    stride = max(1, int(np.ceil(scene.point_count / 1_000_000)))
    projected = []

    for resident in scene.resident_geometries:
        points = resident.geometry.points[::stride]
        if isinstance(points, torch.Tensor):
            points = points.detach().cpu().numpy()

        matrix = resident.transform.matrix
        world = points @ matrix[:3, :3].T + matrix[:3, 3]
        projected.append(world @ basis)

    required = required_bounds.corners @ basis
    minimum = required.min(axis=0)
    maximum = required.max(axis=0)

    if projected:
        points = np.concatenate(projected)
        lower, upper = np.quantile(points, (0.001, 0.999), axis=0)
        minimum = np.minimum(minimum, lower)
        maximum = np.maximum(maximum, upper)

    center = basis @ ((minimum + maximum) * 0.5)
    half_extent = (maximum - minimum) * 0.5
    half_height = max(0.5, half_extent[1], half_extent[0] / aspect) / _FRAME_OCCUPANCY
    distance = half_extent[2] + half_height / np.tan(
        np.deg2rad(reference.fov_y_degrees * 0.5)
    )

    return replace(
        reference,
        center=center,
        eye=center - reference.forward * distance,
        half_height=float(half_height),
        distance=float(distance),
    )
