"""Point-cloud evaluation for canonical Map2SLAM runs."""

from .alignment import (
    AlignmentMoments,
    align_camera_centers,
    transform_points,
    unproject_depth,
    validate_sim3,
)
from .evaluator import evaluate_pointcloud, rigid_icp
from .metrics import (
    DEFAULT_THRESHOLDS_M,
    distance_statistics,
    format_threshold_key,
    summarize_metrics,
    threshold_scores,
    validate_thresholds,
)
from .storage import (
    ExactNearestIndex,
    VoxelFusion,
    discard_pages,
    iter_chunks,
    iter_point_blocks,
    nearest_neighbors,
)


__all__ = [
    "AlignmentMoments",
    "DEFAULT_THRESHOLDS_M",
    "ExactNearestIndex",
    "VoxelFusion",
    "align_camera_centers",
    "discard_pages",
    "distance_statistics",
    "evaluate_pointcloud",
    "format_threshold_key",
    "iter_chunks",
    "iter_point_blocks",
    "nearest_neighbors",
    "rigid_icp",
    "summarize_metrics",
    "threshold_scores",
    "transform_points",
    "unproject_depth",
    "validate_sim3",
    "validate_thresholds",
]
