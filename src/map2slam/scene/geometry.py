"""Camera-to-world pose conventions and canonical Sim(3) values."""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass


def _proper_rotation(value: np.ndarray) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)

    left, _singular, right = np.linalg.svd(matrix)
    result = left @ right

    if np.linalg.det(result) < 0.0:
        left[:, -1] *= -1.0
        result = left @ right

    return result


@dataclass(frozen=True)
class CanonicalSimilarity3:
    """Dehomogenized similarity ``p_out = scale * R * p_in + t``."""

    scale: float
    rotation: np.ndarray
    translation: np.ndarray

    def __post_init__(self) -> None:
        scale = float(self.scale)
        rotation = np.asarray(self.rotation, dtype=np.float64)
        translation = np.asarray(self.translation, dtype=np.float64)

        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("Similarity3 scale must be finite and positive")

        if rotation.shape != (3, 3) or translation.shape != (3,):
            raise ValueError("Similarity3 rotation/translation shape differs")

        if not np.isfinite(rotation).all() or not np.isfinite(translation).all():
            raise ValueError("Similarity3 geometry must be finite")

        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-7) or not (
            np.isclose(np.linalg.det(rotation), 1.0, atol=2e-7)
        ):
            raise ValueError("Similarity3 rotation must be proper orthogonal")

        rotation = rotation.copy()
        translation = translation.copy()
        rotation.setflags(write=False)
        translation.setflags(write=False)

        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "translation", translation)

    @staticmethod
    def identity() -> "CanonicalSimilarity3":
        return CanonicalSimilarity3(1.0, np.eye(3), np.zeros(3))

    @staticmethod
    def from_matrix(value: np.ndarray) -> "CanonicalSimilarity3":
        matrix = np.asarray(value, dtype=np.float64)

        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError("Similarity3 matrix must be finite [4,4]")

        if abs(float(matrix[3, 3])) < 1e-12:
            raise ValueError("Similarity3 matrix cannot be dehomogenized")

        matrix = matrix / matrix[3, 3]
        if not np.allclose(matrix[3], (0.0, 0.0, 0.0, 1.0), atol=1e-9):
            raise ValueError("Similarity3 bottom row differs")

        determinant = float(np.linalg.det(matrix[:3, :3]))
        if not np.isfinite(determinant) or determinant <= 0.0:
            raise ValueError("Similarity3 linear determinant must be positive")

        scale = float(np.cbrt(determinant))

        return CanonicalSimilarity3(
            scale,
            _proper_rotation(matrix[:3, :3] / scale),
            matrix[:3, 3],
        )

    def matrix(self) -> np.ndarray:
        result = np.eye(4, dtype=np.float64)
        result[:3, :3] = self.scale * self.rotation
        result[:3, 3] = self.translation

        return result

    def inverse(self) -> "CanonicalSimilarity3":
        inverse_scale = 1.0 / self.scale
        rotation = self.rotation.T

        return CanonicalSimilarity3(
            inverse_scale,
            rotation,
            -inverse_scale * (rotation @ self.translation),
        )

    def compose(self, other: "CanonicalSimilarity3") -> "CanonicalSimilarity3":
        return CanonicalSimilarity3(
            self.scale * other.scale,
            self.rotation @ other.rotation,
            self.scale * (self.rotation @ other.translation) + self.translation,
        )

    def between(self, other: "CanonicalSimilarity3") -> "CanonicalSimilarity3":
        return self.inverse().compose(other)

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        value = np.asarray(points, dtype=np.float64)

        return self.scale * np.einsum("ij,...j->...i", self.rotation, value) + (
            self.translation
        )

    def transform_pose(self, pose_c2w: np.ndarray) -> np.ndarray:
        pose = np.asarray(pose_c2w, dtype=np.float64)

        if pose.shape != (4, 4):
            raise ValueError("Similarity3 pose input must be [4,4]")

        result = np.eye(4, dtype=np.float64)
        result[:3, :3] = self.rotation @ pose[:3, :3]
        result[:3, 3] = self.transform_points(pose[:3, 3])

        return result


def absolute_owner_similarity(
    pose_c2w: np.ndarray,
    scale: float,
) -> CanonicalSimilarity3:
    pose = np.asarray(pose_c2w, dtype=np.float64)

    if pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(
        pose[3], (0.0, 0.0, 0.0, 1.0), atol=1e-9
    ):
        raise ValueError("absolute owner pose must be finite C2W [4,4]")

    return CanonicalSimilarity3(scale, pose[:3, :3], pose[:3, 3])


def unit_relative_similarity(
    first_pose_c2w: np.ndarray,
    second_pose_c2w: np.ndarray,
) -> CanonicalSimilarity3:
    first = np.asarray(first_pose_c2w, dtype=np.float64)
    second = np.asarray(second_pose_c2w, dtype=np.float64)

    return CanonicalSimilarity3(
        1.0,
        first[:3, :3].T @ second[:3, :3],
        first[:3, :3].T @ (second[:3, 3] - first[:3, 3]),
    )


@dataclass(frozen=True)
class SimilarityGraphEdge:
    first_frame_id: int
    second_frame_id: int
    measurement: CanonicalSimilarity3
    sigmas_gtsam_order: np.ndarray
    edge_class: str
    owner: str
    source_identity: str = "unspecified"
    covariance_gtsam_order: np.ndarray | None = None

    def __post_init__(self) -> None:
        first = int(self.first_frame_id)
        second = int(self.second_frame_id)
        if first >= second:
            raise ValueError("Similarity graph edge must use canonical min-to-max order")

        sigmas = np.asarray(self.sigmas_gtsam_order, dtype=np.float64)

        if sigmas.shape != (7,) or not np.isfinite(sigmas).all() or np.any(
            sigmas <= 0.0
        ):
            raise ValueError("Similarity PGO edge sigmas must be positive [7]")

        edge_class = str(self.edge_class)
        owner = str(self.owner)
        source_identity = str(self.source_identity)
        if not edge_class or not owner or not source_identity:
            raise ValueError("Similarity graph edge identity is incomplete")

        object.__setattr__(self, "first_frame_id", first)
        object.__setattr__(self, "second_frame_id", second)

        sigmas = sigmas.copy()
        sigmas.setflags(write=False)
        object.__setattr__(self, "sigmas_gtsam_order", sigmas)
        object.__setattr__(self, "edge_class", edge_class)
        object.__setattr__(self, "owner", owner)
        object.__setattr__(self, "source_identity", source_identity)

        if self.covariance_gtsam_order is not None:
            covariance = np.asarray(self.covariance_gtsam_order, dtype=np.float64)

            if covariance.shape != (7, 7) or not np.isfinite(covariance).all():
                raise ValueError("Similarity PGO covariance must be finite [7,7]")

            if not np.allclose(covariance, covariance.T, atol=1e-10, rtol=0.0):
                raise ValueError("Similarity PGO covariance must be symmetric")

            try:
                np.linalg.cholesky(covariance)
            except np.linalg.LinAlgError as exc:
                raise ValueError(
                    "Similarity PGO covariance must be positive definite"
                ) from exc

            covariance = covariance.copy()
            covariance.setflags(write=False)
            object.__setattr__(self, "covariance_gtsam_order", covariance)

    @property
    def identity(self) -> tuple[str, int, int]:
        return (self.edge_class, self.first_frame_id, self.second_frame_id)

    @property
    def endpoint_identity(self) -> tuple[int, int]:
        return (self.first_frame_id, self.second_frame_id)
