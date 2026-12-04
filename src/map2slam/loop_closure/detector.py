"""Keyframe loop decisions, suppression and immutable observation history."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from typing import Iterable
import threading
import numpy as np
from map2slam.scene.frame import LCFrameObservation, LCFrameStore
from contextlib import nullcontext
from typing import Any, Callable, Optional
from map2slam.loop_closure.geometry import LoopConstraint
from map2slam.loop_closure.verification import TwoFrameMiniWindowEstimator, validate_directional_score
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from map2slam.loop_closure.retrieval import MatureSaladCandidate, MatureSaladRetrieval


Interval = tuple[int, int]


@dataclass(frozen=True, order=True)
class ConfirmedLCEdge:
    """One verified LC edge, oriented from current query to history match."""

    query_accepted_ordinal: int
    match_accepted_ordinal: int


class ConfirmedLCPool:
    """Suppress repeated LC edges in a two-dimensional ordinal neighborhood.

    A confirmed edge ``(i', j')`` blocks history around ``j'`` only while a
    later query ``i`` remains close to ``i'``. The state is independent of PGO
    attachment: verification success is sufficient to confirm an edge.
    """

    def __init__(self, radius: int = 5) -> None:
        self.radius = int(radius)
        if self.radius < 0:
            raise ValueError(f"radius must be non-negative, got {self.radius}")

        self._edges: set[ConfirmedLCEdge] = set()
        self._lock = Lock()

    def confirm(
        self,
        query_accepted_ordinal: int,
        match_accepted_ordinal: int,
    ) -> bool:
        """Record a verified edge and return whether it was newly inserted."""
        edge = self._validate_edge(
            query_accepted_ordinal,
            match_accepted_ordinal,
        )

        with self._lock:
            before = len(self._edges)
            self._edges.add(edge)
            return len(self._edges) != before

    def blocked_intervals(
        self,
        query_accepted_ordinal: int,
    ) -> tuple[Interval, ...]:
        """Return the union of history intervals blocked for this query."""
        query = int(query_accepted_ordinal)
        if query < 0:
            raise ValueError(
                "query_accepted_ordinal must be non-negative, "
                f"got {query}"
            )

        with self._lock:
            intervals = [
                (
                    max(0, edge.match_accepted_ordinal - self.radius),
                    edge.match_accepted_ordinal + self.radius,
                )
                for edge in self._edges
                if abs(query - edge.query_accepted_ordinal) <= self.radius
            ]

        return merge_intervals(intervals)

    def is_blocked(
        self,
        query_accepted_ordinal: int,
        match_accepted_ordinal: int,
    ) -> bool:
        """Return whether the pair falls inside the confirmed 2-D pool."""
        match = int(match_accepted_ordinal)
        return any(
            lower <= match <= upper
            for lower, upper in self.blocked_intervals(
                query_accepted_ordinal
            )
        )

    def snapshot(self) -> tuple[ConfirmedLCEdge, ...]:
        """Return a deterministic immutable edge snapshot."""
        with self._lock:
            return tuple(sorted(self._edges))

    @staticmethod
    def _validate_edge(
        query_accepted_ordinal: int,
        match_accepted_ordinal: int,
    ) -> ConfirmedLCEdge:
        query = int(query_accepted_ordinal)
        match = int(match_accepted_ordinal)
        if query < 0 or match < 0:
            raise ValueError(
                "LC ordinals must be non-negative, "
                f"got query={query}, match={match}"
            )

        if match >= query:
            raise ValueError(
                "confirmed LC must point from current query to earlier history, "
                f"got query={query}, match={match}"
            )

        return ConfirmedLCEdge(query, match)


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Merge overlapping or adjacent inclusive integer intervals."""
    ordered = sorted((int(lower), int(upper)) for lower, upper in intervals)

    for lower, upper in ordered:
        if lower < 0 or upper < lower:
            raise ValueError(f"invalid inclusive interval [{lower}, {upper}]")

    if not ordered:
        return ()

    merged: list[Interval] = [ordered[0]]
    for lower, upper in ordered[1:]:
        prev_lower, prev_upper = merged[-1]
        if lower <= prev_upper + 1:
            merged[-1] = (prev_lower, max(prev_upper, upper))
        else:
            merged.append((lower, upper))

    return tuple(merged)


Stage3Verify = Callable[
    [LCFrameObservation, LCFrameObservation],
    dict[str, object],
]


@dataclass(frozen=True)
class PerKfLoopConfig:
    """Frozen accepted-keyframe LC funnel parameters."""

    query_interval_slam_kf: int = 5
    salad_score_threshold: float = 0.40
    verification_threshold: float = 0.40
    pool_enabled: bool = True
    verification_enabled: bool = True

    def __post_init__(self) -> None:
        if self.query_interval_slam_kf < 1:
            raise ValueError("query_interval_slam_kf must be positive")

        if not -1.0 <= self.salad_score_threshold <= 1.0:
            raise ValueError("salad_score_threshold must be in [-1, 1]")

        if not 0.0 <= self.verification_threshold <= 1.0:
            raise ValueError("verification_threshold must be in [0, 1]")


class EstimatorStage3Runner:
    """Run fresh two-frame verification on cached block-23 DINO features."""

    def __init__(
        self,
        estimator: TwoFrameMiniWindowEstimator,
        *,
        device: str,
        model_lock: Optional[threading.Lock] = None,
        feature_store: object,
        verification_threshold: float = 0.40,
        verification_enabled: bool = True,
    ) -> None:
        self.estimator = estimator
        self.device = str(device)
        self.model_lock = model_lock or threading.Lock()
        self.feature_store = feature_store
        self.verification_threshold = float(verification_threshold)
        self.verification_enabled = bool(verification_enabled)
        if not 0.0 <= self.verification_threshold <= 1.0:
            raise ValueError('verification_threshold must be in [0, 1]')

        self._staged_query_frame_id: int | None = None
        self._staged_query_feature: object | None = None

    def __call__(
        self,
        query: LCFrameObservation,
        match: LCFrameObservation,
    ) -> dict[str, object]:
        query_frame_id = int(query.frame_id)
        if self._staged_query_frame_id != query_frame_id:
            self._staged_query_feature = self.feature_store.get_tokens(
                query_frame_id,
                device=self.device,
            )
            self._staged_query_frame_id = query_frame_id

        feature_query = self._staged_query_feature
        assert feature_query is not None

        feature_match = self.feature_store.get_tokens(
            int(match.frame_id),
            device=self.device,
        )

        with self.model_lock:
            return self.estimator.estimate_fmin_cascade_features(
                feature_query,
                feature_match,
                tuple(int(value) for value in query.preprocessed_image.shape[-2:]),
                verification_threshold=self.verification_threshold,
                verification_enabled=self.verification_enabled,
            )


class PerKfLoopPipeline:
    """Causal SALAD→pool→f_min LC state machine.

    Every accepted observation is staged immediately. The mature index owns
    the recent-history exclusion, so no window-gap or post-search temporal
    filter exists here. Query cadence advances on every scheduled query,
    including zero-candidate and all-rejected outcomes.
    """

    def __init__(
        self,
        *,
        retrieval: MatureSaladRetrieval,
        frame_store: LCFrameStore,
        confirmed_pool: ConfirmedLCPool,
        stage3_verify: Stage3Verify,
        config: Optional[PerKfLoopConfig] = None,
        timing_ledger: Any | None = None,
    ) -> None:
        self.retrieval = retrieval
        self.frame_store = frame_store
        self.confirmed_pool = confirmed_pool
        self.stage3_verify = stage3_verify
        self.config = config or PerKfLoopConfig()
        self.timing_ledger = timing_ledger

        self.last_query_ordinal: int | None = None
        self._last_observation_ordinal: int | None = None

    def process(
        self,
        observation: LCFrameObservation,
    ) -> tuple[LoopConstraint, ...]:
        """Consume one accepted keyframe and return newly confirmed edges."""
        ordinal = int(observation.accepted_ordinal)
        if (
            self._last_observation_ordinal is not None
            and ordinal != self._last_observation_ordinal + 1
        ):
            raise ValueError(
                "per-kf LC observations must be contiguous, "
                f"got {ordinal} after {self._last_observation_ordinal}"
            )

        self.frame_store.put(observation)
        self._last_observation_ordinal = ordinal

        descriptor = self.retrieval.add_pending(
            frame_id=observation.frame_id,
            accepted_ordinal=ordinal,
            salad_descriptor=observation.salad_descriptor,
        )

        self.retrieval.promote_mature(ordinal)
        if self.retrieval.ntotal == 0 or not self._query_due(ordinal):
            return ()

        self.last_query_ordinal = ordinal

        intervals = (
            self.confirmed_pool.blocked_intervals(ordinal)
            if self.config.pool_enabled
            else ()
        )

        timing_span = (
            nullcontext()
            if self.timing_ledger is None
            else self.timing_ledger.cpu_span(
                "loop_retrieval_search_wall",
                component="loop_retrieval",
                query_frame_id=int(observation.frame_id),
                query_accepted_ordinal=ordinal,
            )
        )

        with timing_span:
            retrieval_result = self.retrieval.query_masked_prepared(
                descriptor,
                query_frame_id=observation.frame_id,
                query_accepted_ordinal=ordinal,
                blocked_intervals=intervals,
            )

        confirmed: list[LoopConstraint] = []
        for candidate in retrieval_result.candidates:
            if candidate.score < self.config.salad_score_threshold:
                continue

            if (
                self.config.pool_enabled
                and self.confirmed_pool.is_blocked(
                    ordinal,
                    candidate.accepted_ordinal,
                )
            ):
                continue

            constraint = self._verify_candidate(observation, candidate)
            if constraint is None:
                continue

            self.confirmed_pool.confirm(
                ordinal,
                candidate.accepted_ordinal,
            )
            confirmed.append(constraint)

        return tuple(confirmed)

    def _query_due(self, current_ordinal: int) -> bool:
        return (
            self.last_query_ordinal is None
            or current_ordinal - self.last_query_ordinal
            >= self.config.query_interval_slam_kf
        )

    def _verify_candidate(
        self,
        query: LCFrameObservation,
        candidate: MatureSaladCandidate,
    ) -> LoopConstraint | None:
        match = self.frame_store.get(candidate.frame_id)

        timing_span = (
            nullcontext()
            if self.timing_ledger is None
            else self.timing_ledger.cpu_span(
                "pairwise_geometry_wall",
                component="pairwise_geometry",
                query_frame_id=int(query.frame_id),
                match_frame_id=int(candidate.frame_id),
                query_accepted_ordinal=int(query.accepted_ordinal),
                match_accepted_ordinal=int(candidate.accepted_ordinal),
            )
        )

        with timing_span:
            raw_mini_out = self.stage3_verify(
                query,
                match,
            )

        raw_f_ab = raw_mini_out.get("f_ab")
        f_ab = None if raw_f_ab is None else float(raw_f_ab)
        f_ba = float(raw_mini_out["f_ba"])

        validate_directional_score(f_ba)
        if f_ab is not None:
            validate_directional_score(f_ab)

        if (
            self.config.verification_enabled
            and f_ba < self.config.verification_threshold
        ):
            passed = False
            f_min = None
            f_max = None
            decision_stage = str(
                raw_mini_out.get(
                    "decision_stage",
                    "f_ba_short_circuit",
                )
            )
        else:
            if f_ab is None:
                raise ValueError(
                    "verification requires both finite directional scores after the first stage"
                )

            f_min = float(min(f_ab, f_ba))
            f_max = float(max(f_ab, f_ba))
            passed = (
                not self.config.verification_enabled
                or f_ab >= self.config.verification_threshold
            )

            if self.config.verification_enabled:
                decision_stage = str(
                    raw_mini_out.get(
                        "decision_stage",
                        "passed" if passed else "f_ab_rejected",
                    )
                )
            else:
                decision_stage = "geometry_gate_disabled"

        mini_out = dict(raw_mini_out)
        mini_out.update(
            {
                "f_ab": f_ab,
                "f_ba": f_ba,
                "f_min": f_min,
                "f_max": f_max,
                "verification_stat": "f_min",
                "verification_score": f_min,
                "verification_threshold": self.config.verification_threshold,
                "verification_enabled": self.config.verification_enabled,
                "verification_passed": passed,
                "decision_stage": decision_stage,
            }
        )

        if not passed:
            return None

        assert f_ab is not None and f_min is not None and f_max is not None

        if (
            mini_out.get("pose_enc") is None
            or mini_out.get("depth") is None
            or mini_out.get("depth_conf") is None
        ):
            raise ValueError("passing Stage-3 result lacks measurement arrays")

        cameras = np.asarray(mini_out.get("intrinsics"), dtype=np.float64)
        if (
            cameras.shape != (2, 3, 3)
            or not np.isfinite(cameras).all()
            or np.any(cameras[:, (0, 1), (0, 1)] <= 0)
            or mini_out.get("camera_mode") != "mini_per_endpoint_lmap_fov"
        ):
            raise ValueError("passing Stage-3 result lacks native query/match cameras")

        return LoopConstraint(
            constraint_id=(
                f"lc-{int(query.frame_id):08d}-{int(candidate.frame_id):08d}"
            ),
            query_accepted_ordinal=int(query.accepted_ordinal),
            match_accepted_ordinal=int(candidate.accepted_ordinal),
            query_frame_id=int(query.frame_id),
            match_frame_id=int(candidate.frame_id),
            query_raw_frame_idx=int(query.raw_frame_idx),
            match_raw_frame_idx=int(match.raw_frame_idx),
            query_timestamp=float(query.timestamp),
            match_timestamp=float(match.timestamp),
            retrieval_rank=int(candidate.rank),
            retrieval_score=float(candidate.score),
            f_ab=f_ab,
            f_ba=f_ba,
            f_min=f_min,
            f_max=f_max,
            verification_stat="f_min",
            verification_score=f_min,
            verification_threshold=self.config.verification_threshold,
            mini_out=mini_out,
        )
