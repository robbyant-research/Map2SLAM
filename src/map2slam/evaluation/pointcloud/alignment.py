"""Camera geometry and least-squares alignment of paired 3D points."""

import numpy as np

from map2slam.scene.trajectory import TrajectoryResult


def _points(values):
    points = np.asarray(values, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite points with shape (N, 3)")
    return points


def transform_points(points, matrix):
    """Apply an affine matrix to row-wise XYZ coordinates."""
    points = _points(points)
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite 4x4 transform")
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-9, rtol=0):
        raise ValueError("Expected an affine homogeneous row")

    return points @ matrix[:3, :3].T + matrix[:3, 3]


def validate_sim3(matrix):
    """Return a finite homogeneous Sim(3) with a proper rotation."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite 4x4 Sim(3)")
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-9, rtol=0):
        raise ValueError("Invalid Sim(3) homogeneous row")

    linear = matrix[:3, :3]
    scale = np.linalg.norm(linear[:, 0])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Sim(3) scale must be finite and positive")
    rotation = linear / scale
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0):
        raise ValueError("Sim(3) requires isotropic scale and orthogonal axes")
    if not np.isclose(np.linalg.det(rotation), 1, atol=1e-5, rtol=0):
        raise ValueError("Sim(3) requires a proper rotation")

    return matrix


def load_valid_mask(path, depth_shape):
    """Read a binary PNG and sample it at the depth raster's resolution."""
    from PIL import Image

    with Image.open(path) as image:
        mask = np.asarray(image)
    if mask.ndim != 2 or mask.dtype != np.uint8 or np.any((mask != 0) & (mask != 255)):
        raise ValueError(f"Expected a single-channel uint8 mask with values 0 or 255: {path}")

    if mask.shape != depth_shape:
        height, width = depth_shape
        rows = np.arange(height) * mask.shape[0] // height
        cols = np.arange(width) * mask.shape[1] // width
        mask = mask[rows[:, None], cols]
    return mask > 0


def unproject_depth(
    depth,
    intrinsics,
    pose,
    *,
    min_depth=1e-4,
    max_depth=None,
    confidence=None,
    min_confidence=None,
    valid_mask=None,
):
    """Unproject integer pixels with min_depth < Z <= max_depth into world XYZ.

    When supplied, the confidence threshold is a strict lower bound.
    """
    depth = np.asarray(depth)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    pose = validate_sim3(pose)
    if depth.ndim != 2:
        raise ValueError("Expected a 2D depth raster")
    if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all():
        raise ValueError("Expected a finite 3x3 intrinsics matrix")
    if not np.isfinite(min_depth) or min_depth < 0:
        raise ValueError("min_depth must be finite and nonnegative")
    if max_depth is not None and (not np.isfinite(max_depth) or max_depth <= min_depth):
        raise ValueError("max_depth must be finite and greater than min_depth")
    if min_confidence is not None and (confidence is None or not np.isfinite(min_confidence)):
        raise ValueError("A confidence cutoff requires a confidence raster and a finite threshold")

    keep = np.isfinite(depth) & (depth > min_depth)
    if max_depth is not None:
        keep &= depth <= max_depth
    if confidence is not None:
        confidence = np.asarray(confidence)
        if confidence.shape != depth.shape:
            raise ValueError("Confidence and depth must have the same shape")
        if min_confidence is not None:
            keep &= np.isfinite(confidence) & (confidence > min_confidence)
    if valid_mask is not None:
        valid_mask = np.asarray(valid_mask)
        if valid_mask.shape != depth.shape or valid_mask.dtype != np.bool_:
            raise ValueError("Expected a boolean mask with the depth raster shape")
        keep &= valid_mask

    try:
        inverse_intrinsics = np.linalg.inv(intrinsics)
    except np.linalg.LinAlgError as error:
        raise ValueError("Intrinsics must be invertible") from error
    rows, columns = np.nonzero(keep)
    pixels = np.column_stack((columns, rows, np.ones(len(rows))))
    rays = pixels @ inverse_intrinsics.T
    camera = rays * depth[keep, None]

    return transform_points(camera, pose)


class AlignmentMoments:
    """Merge centered block moments for streaming Umeyama and Kabsch fits."""

    def __init__(self):
        self.count = 0
        self._source_mean = np.zeros(3)
        self._target_mean = np.zeros(3)
        self._cross = np.zeros((3, 3))
        self._source_scatter = 0.0

    def add(self, source, target):
        source = _points(source)
        target = _points(target)
        if source.shape != target.shape:
            raise ValueError("Correspondence populations differ")
        if len(source) == 0:
            return

        source_mean = source.mean(axis=0)
        target_mean = target.mean(axis=0)
        source_centered = source - source_mean
        target_centered = target - target_mean
        source_delta = source_mean - self._source_mean
        target_delta = target_mean - self._target_mean

        combined = self.count + len(source)
        fraction = len(source) / combined
        weight = self.count * fraction
        self._cross += target_centered.T @ source_centered
        self._cross += weight * np.outer(target_delta, source_delta)
        self._source_scatter += np.einsum("ij,ij->", source_centered, source_centered)
        self._source_scatter += weight * np.dot(source_delta, source_delta)
        self._source_mean += fraction * source_delta
        self._target_mean += fraction * target_delta
        self.count = combined

    def matrix(
        self, *, similarity=True, minimum_correspondences=None, allow_degenerate_rigid=False
    ):
        minimum = 3 if minimum_correspondences is None else max(3, minimum_correspondences)
        relaxed = not similarity and allow_degenerate_rigid
        if relaxed and self.count < 3:
            return np.eye(4)
        if self.count < minimum:
            raise ValueError(f"Alignment needs at least {minimum} correspondences")

        left, singular, right_t = np.linalg.svd(self._cross)
        rank_tolerance = 3 * np.finfo(np.float64).eps * singular[0]
        if not relaxed and singular[1] <= rank_tolerance:
            raise ValueError("Alignment needs non-collinear correspondences")
        signs = np.ones(3)
        if np.linalg.det(left @ right_t) < 0:
            signs[-1] = -1
        rotation = (left * signs) @ right_t
        scale = 1.0
        if similarity:
            scale = np.dot(singular, signs) / self._source_scatter

        matrix = np.eye(4)
        matrix[:3, :3] = scale * rotation
        matrix[:3, 3] = self._target_mean - matrix[:3, :3] @ self._source_mean
        return matrix


def align_camera_centers(keyframe_ids, keyframe_sim3, reference_trajectory: TrajectoryResult):
    """Fit one native-to-reference Sim(3) using paired physical frame IDs."""
    ids = np.asarray(keyframe_ids)
    poses = np.asarray(keyframe_sim3)
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("Expected a vector of integer keyframe IDs")
    if len(np.unique(ids)) != len(ids) or poses.shape != (len(ids), 4, 4):
        raise ValueError("Expected one pose per distinct keyframe ID")
    reference_trajectory.validate()

    ref_ids = np.asarray(reference_trajectory.frame_ids)
    slots = np.searchsorted(ref_ids, ids)
    if np.any(slots == len(ref_ids)) or not np.array_equal(ref_ids[slots], ids):
        raise ValueError("A keyframe ID is absent from the reference trajectory")
    for pose in poses:
        validate_sim3(pose)
    reference = np.asarray(reference_trajectory.poses_c2w)[slots]
    paired = ~np.isnan(reference).all(axis=(1, 2))
    source = poses[paired, :3, 3]
    target = reference[paired, :3, 3]

    moments = AlignmentMoments()
    moments.add(source, target)
    matrix = moments.matrix(minimum_correspondences=3)
    residuals = np.linalg.norm(transform_points(source, matrix) - target, axis=1)

    summary = {
        "global_sim3": matrix.tolist(),
        "scale": float(np.linalg.norm(matrix[:3, 0])),
        "keyframe_count": len(ids),
        "paired_keyframes": len(source),
        "missing_gt_keyframes": len(ids) - len(source),
        "residual_m": {
            "rmse": float(np.sqrt(np.mean(residuals ** 2))),
            "median": float(np.median(residuals)),
            "p95": float(np.percentile(residuals, 95)),
            "max": float(residuals.max()),
        },
    }
    return matrix, summary
