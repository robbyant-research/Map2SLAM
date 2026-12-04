from __future__ import annotations

import numpy as np
from map2slam.scene.geometry import CanonicalSimilarity3
from map2slam.scene.geometry import absolute_owner_similarity
from dataclasses import asdict, dataclass
from typing import Mapping
from map2slam.scene.frame import Frame
from map2slam.scene.geometry import SimilarityGraphEdge


@dataclass(frozen=True)
class LoopConstraint:
    """One accepted LC edge with native query/match cameras in ``mini_out``."""

    constraint_id: str
    query_accepted_ordinal: int
    match_accepted_ordinal: int
    query_frame_id: int
    match_frame_id: int
    query_raw_frame_idx: int
    match_raw_frame_idx: int
    query_timestamp: float
    match_timestamp: float
    retrieval_rank: int
    retrieval_score: float
    f_ab: float
    f_ba: float
    f_min: float
    f_max: float
    verification_stat: str
    verification_score: float
    verification_threshold: float
    mini_out: dict[str, object]


@dataclass(frozen=True)
class LoopMiniWindowMeasurement:
    """Ordered query/match geometry used for endpoint unit registration."""

    constraint_id: str
    query_frame_id: int
    match_frame_id: int
    pose_enc: np.ndarray
    depth: np.ndarray
    depth_conf: np.ndarray


@dataclass(frozen=True)
class DirectLoopScale:
    scale: float
    support: int
    confidence_threshold_canonical: float
    confidence_threshold_mini: float


@dataclass(frozen=True)
class DirectLoopMeasurement:
    first_frame_id: int
    second_frame_id: int
    measurement: CanonicalSimilarity3
    first_scale: DirectLoopScale
    second_scale: DirectLoopScale
    constraint_id: str


def _same_frame_depth_ratio(
    *,
    canonical_depth: np.ndarray,
    canonical_confidence: np.ndarray,
    canonical_valid: np.ndarray,
    mini_depth: np.ndarray,
    mini_confidence: np.ndarray,
    confidence_percentile: float,
    minimum_support: int,
) -> DirectLoopScale:
    canonical = np.asarray(canonical_depth, dtype=np.float64)
    mini = np.asarray(mini_depth, dtype=np.float64)
    canonical_conf = np.asarray(canonical_confidence, dtype=np.float64)
    mini_conf = np.asarray(mini_confidence, dtype=np.float64)
    proposal_valid = np.asarray(canonical_valid, dtype=np.bool_)
    if not (
        canonical.shape
        == mini.shape
        == canonical_conf.shape
        == mini_conf.shape
        == proposal_valid.shape
    ):
        raise ValueError("direct-loop same-frame depth populations differ")

    finite_canonical_conf = canonical_conf[np.isfinite(canonical_conf)]
    finite_mini_conf = mini_conf[np.isfinite(mini_conf)]
    if not len(finite_canonical_conf) or not len(finite_mini_conf):
        raise ValueError("direct-loop confidence population is empty")

    canonical_threshold = float(
        np.percentile(finite_canonical_conf, confidence_percentile)
    )
    mini_threshold = float(np.percentile(finite_mini_conf, confidence_percentile))

    valid = (
        proposal_valid
        & np.isfinite(canonical)
        & np.isfinite(mini)
        & np.isfinite(canonical_conf)
        & np.isfinite(mini_conf)
        & (canonical > 0.0)
        & (mini > 0.0)
        & (canonical_conf >= canonical_threshold)
        & (mini_conf >= mini_threshold)
    )

    ratios = canonical[valid] / mini[valid]
    ratios = ratios[np.isfinite(ratios) & (ratios > 0.0)]
    if len(ratios) < minimum_support:
        raise ValueError("direct-loop endpoint has insufficient depth-ratio support")

    scale = float(np.median(ratios))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("direct-loop endpoint scale is invalid")

    return DirectLoopScale(
        scale=scale,
        support=int(len(ratios)),
        confidence_threshold_canonical=canonical_threshold,
        confidence_threshold_mini=mini_threshold,
    )


def _direct_loop_similarity(
    *,
    first_mini: CanonicalSimilarity3,
    second_mini: CanonicalSimilarity3,
    first_depth_scale: float,
    second_depth_scale: float,
) -> CanonicalSimilarity3:
    """Compose one directed, depth-unit-registered mini-window measurement."""
    first_units = CanonicalSimilarity3(
        float(first_depth_scale), np.eye(3), np.zeros(3)
    )
    second_units = CanonicalSimilarity3(
        float(second_depth_scale), np.eye(3), np.zeros(3)
    )

    return (
        first_units.compose(first_mini.inverse())
        .compose(second_mini)
        .compose(second_units.inverse())
    )


def direct_loop_measurement(
    *,
    first_frame_id: int,
    second_frame_id: int,
    first_canonical_depth: np.ndarray,
    first_canonical_confidence: np.ndarray,
    first_canonical_valid: np.ndarray,
    second_canonical_depth: np.ndarray,
    second_canonical_confidence: np.ndarray,
    second_canonical_valid: np.ndarray,
    mini: LoopMiniWindowMeasurement,
    confidence_percentile: float = 25.0,
    minimum_support: int = 100,
) -> DirectLoopMeasurement:
    from map2slam.inference.lingbot import pose_enc_to_se3

    first = int(first_frame_id)
    second = int(second_frame_id)
    if first >= second:
        raise ValueError("direct-loop endpoints must use increasing frame IDs")

    mini_index = {
        int(mini.query_frame_id): 0,
        int(mini.match_frame_id): 1,
    }
    if set(mini_index) != {first, second}:
        raise ValueError("direct-loop mini endpoints differ")

    first_index = mini_index[first]
    second_index = mini_index[second]

    first_scale = _same_frame_depth_ratio(
        canonical_depth=first_canonical_depth,
        canonical_confidence=first_canonical_confidence,
        canonical_valid=first_canonical_valid,
        mini_depth=mini.depth[first_index],
        mini_confidence=mini.depth_conf[first_index],
        confidence_percentile=confidence_percentile,
        minimum_support=minimum_support,
    )
    second_scale = _same_frame_depth_ratio(
        canonical_depth=second_canonical_depth,
        canonical_confidence=second_canonical_confidence,
        canonical_valid=second_canonical_valid,
        mini_depth=mini.depth[second_index],
        mini_confidence=mini.depth_conf[second_index],
        confidence_percentile=confidence_percentile,
        minimum_support=minimum_support,
    )

    first_mini = absolute_owner_similarity(
        pose_enc_to_se3(mini.pose_enc[first_index]), 1.0
    )
    second_mini = absolute_owner_similarity(
        pose_enc_to_se3(mini.pose_enc[second_index]), 1.0
    )

    measurement = _direct_loop_similarity(
        first_mini=first_mini,
        second_mini=second_mini,
        first_depth_scale=first_scale.scale,
        second_depth_scale=second_scale.scale,
    )

    return DirectLoopMeasurement(
        first_frame_id=first,
        second_frame_id=second,
        measurement=measurement,
        first_scale=first_scale,
        second_scale=second_scale,
        constraint_id=mini.constraint_id,
    )


S07N_HUBER_DELTA = 1.5


def _mini_measurement(
    constraint: LoopConstraint, *, require_finite_dense: bool = True
) -> LoopMiniWindowMeasurement:
    mini = constraint.mini_out

    arrays = {}
    for name, shape in (
        ("pose_enc", (2, 9)),
        ("depth", None),
        ("depth_conf", None),
    ):
        value = np.ascontiguousarray(mini[name], dtype=np.float32)

        if shape is not None and value.shape != shape:
            raise ValueError(f"accepted loop {name} shape differs")
        if name != "pose_enc" and (value.ndim != 3 or value.shape[0] != 2):
            raise ValueError(f"accepted loop {name} must have shape [2,H,W]")

        finite = bool(np.isfinite(value).all())
        if not finite and (name == "pose_enc" or require_finite_dense):
            raise ValueError(f"accepted loop {name} must be finite")

        arrays[name] = value

    if arrays["depth"].shape != arrays["depth_conf"].shape:
        raise ValueError("accepted loop depth and confidence shapes differ")

    return LoopMiniWindowMeasurement(
        constraint_id=str(constraint.constraint_id),
        query_frame_id=int(constraint.query_frame_id),
        match_frame_id=int(constraint.match_frame_id),
        pose_enc=arrays["pose_enc"],
        depth=arrays["depth"],
        depth_conf=arrays["depth_conf"],
    )


@dataclass(frozen=True)
class DirectPgoLoop:
    """Accepted LC identity and fixed Sim3 observation; no flow or BA payload."""

    constraint_id: str
    direct: DirectLoopMeasurement
    mini_nonfinite_values: int = 0
    factor_sigma: float = 1e-3
    huber_delta: float = 1.5

    @property
    def transaction_id(self) -> str:
        return f"loop:{self.direct.first_frame_id}:{self.direct.second_frame_id}"

    @property
    def edge(self) -> SimilarityGraphEdge:
        return SimilarityGraphEdge(
            first_frame_id=self.direct.first_frame_id,
            second_frame_id=self.direct.second_frame_id,
            measurement=self.direct.measurement,
            sigmas_gtsam_order=np.full(7, self.factor_sigma),
            edge_class="loop",
            owner=self.transaction_id,
            source_identity=f"lc-mini:{self.constraint_id}",
        )

    def to_json_dict(self) -> dict[str, object]:
        return {
            "constraint_id": self.constraint_id,
            "transaction_id": self.transaction_id,
            "direct_scale": self.direct.measurement.scale,
            "direct_first_scale": asdict(self.direct.first_scale),
            "direct_second_scale": asdict(self.direct.second_scale),
            "sigmas_gtsam_order": [self.factor_sigma] * 7,
            "huber_delta": self.huber_delta,
            "observation_source": "immutable_lmap",
            "mini_nonfinite_values": self.mini_nonfinite_values,
            "low_depth_support_warning": min(
                self.direct.first_scale.support, self.direct.second_scale.support
            ) < 100,
        }


def build_direct_pgo_loop(
    *,
    constraint: LoopConstraint,
    observations: Mapping[int, Frame],
    factor_sigma: float = 1e-3,
    huber_delta: float = 1.5,
) -> DirectPgoLoop:
    """Register accepted mini units using frozen LMap endpoint observations."""
    lower, upper = sorted(
        (int(constraint.query_frame_id), int(constraint.match_frame_id))
    )
    first, second = observations[lower], observations[upper]
    if (
        (first.frame_id, second.frame_id) != (lower, upper)
        or not first.is_anchor
        or not second.is_anchor
    ):
        raise ValueError("direct loop endpoints differ from immutable LMap anchors")

    direct = direct_loop_measurement(
        first_frame_id=lower,
        second_frame_id=upper,
        first_canonical_depth=first.depth,
        first_canonical_confidence=first.confidence,
        first_canonical_valid=np.isfinite(first.depth) & (first.depth > 0),
        second_canonical_depth=second.depth,
        second_canonical_confidence=second.confidence,
        second_canonical_valid=np.isfinite(second.depth) & (second.depth > 0),
        mini=_mini_measurement(constraint, require_finite_dense=False),
        # One valid depth ratio can define the accepted endpoint's unit scale.
        # Zero valid ratios cannot define a median and remain a mathematical error.
        minimum_support=1,
    )

    nonfinite = sum(
        int(np.count_nonzero(~np.isfinite(constraint.mini_out[name])))
        for name in ("depth", "depth_conf")
    )

    return DirectPgoLoop(
        str(constraint.constraint_id),
        direct,
        nonfinite,
        factor_sigma=float(factor_sigma),
        huber_delta=float(huber_delta),
    )
