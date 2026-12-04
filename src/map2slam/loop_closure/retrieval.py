"""Production per-kf L17 SALAD loop-closure retrieval.

``WindowProducer`` captures normalized CLS/patch tokens from frozen
lingbot-map ViT-L block 17 during the normal producer forward and hands them
off as immutable CPU arrays. The LC worker owns the SALAD head and aggregates
those tokens into an 8448-d descriptor on its GPU. This module promotes the
completed descriptors into one exact FAISS inner-product index only after
the configured accepted-keyframe maturity lag.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import time
from typing import Iterable

import numpy as np

from map2slam.loop_closure.detector import Interval
from map2slam.loop_closure.detector import merge_intervals


@dataclass(frozen=True)
class PreparedRetrievalDescriptor:
    """One validated L17 SALAD descriptor cached per keyframe."""

    salad: np.ndarray


@dataclass(frozen=True)
class MatureSaladCandidate:
    """One candidate ranked within the pool-allowed searchable population."""

    frame_id: int
    accepted_ordinal: int
    rank: int
    score: float


@dataclass(frozen=True)
class MaskedSaladQuery:
    """Auditable output of one single-call pool-aware exact search."""

    query_frame_id: int
    query_accepted_ordinal: int
    candidates: tuple[MatureSaladCandidate, ...]
    blocked_intervals: tuple[Interval, ...]
    blocked_searchable_frame_ids: tuple[int, ...]
    blocked_count: int
    search_k: int
    search_calls: int
    ntotal: int


@dataclass(frozen=True)
class _PendingSaladDescriptor:
    frame_id: int
    accepted_ordinal: int
    descriptor: PreparedRetrievalDescriptor


class MatureSaladRetrieval:
    """Causal exact SALAD index with delayed recent-keyframe promotion.

    Descriptors enter a pending FIFO immediately, but become searchable only
    once they are at least ``maturity_lag`` accepted SLAM keyframes behind the
    current observation. Pool masking is implemented with one FAISS call:
    search for ``top_k + B``, where ``B`` is the number of searchable IDs
    covered by the union of blocked history intervals, then remove those IDs.
    """

    def __init__(
        self,
        *,
        top_k: int = 5,
        maturity_lag: int = 64,
        salad_descriptor_dim: int = 8448,
    ) -> None:
        import faiss  # heavyweight; defer

        self.top_k = int(top_k)
        self.maturity_lag = int(maturity_lag)
        self.salad_descriptor_dim = int(salad_descriptor_dim)
        if self.top_k <= 0:
            raise ValueError(f"top_k must be positive, got {self.top_k}")

        if self.maturity_lag < 0:
            raise ValueError(
                "maturity_lag must be non-negative, "
                f"got {self.maturity_lag}"
            )

        if self.salad_descriptor_dim <= 0:
            raise ValueError(
                "salad_descriptor_dim must be positive, "
                f"got {self.salad_descriptor_dim}"
            )

        self.salad_index = faiss.IndexFlatIP(self.salad_descriptor_dim)
        self.frame_ids: list[int] = []
        self.accepted_ordinals: list[int] = []
        self._pending: deque[_PendingSaladDescriptor] = deque()
        self._known_frame_ids: set[int] = set()
        self._last_added_ordinal: int | None = None
        self._last_promotion_frontier: int | None = None
        self.last_query: MaskedSaladQuery | None = None

    @property
    def backend_name(self) -> str:
        return "salad_only_mature"

    @property
    def ntotal(self) -> int:
        return int(self.salad_index.ntotal)

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def prepare(
        self,
        salad_descriptor: np.ndarray,
    ) -> tuple[PreparedRetrievalDescriptor, dict[str, float]]:
        """Validate and L2-normalize one completed SALAD descriptor."""
        t0 = time.perf_counter()
        descriptor = np.asarray(
            salad_descriptor,
            dtype=np.float32,
        ).reshape(-1)
        if descriptor.shape != (self.salad_descriptor_dim,):
            raise ValueError(
                f"salad_descriptor must be [{self.salad_descriptor_dim}], "
                f"got {descriptor.shape}"
            )

        norm = float(np.linalg.norm(descriptor))
        if norm <= 1e-8:
            raise ValueError("SALAD descriptor has zero norm")

        prepared = PreparedRetrievalDescriptor(
            salad=(descriptor / norm).astype(np.float32, copy=False)
        )

        return prepared, {"salad_prepare": time.perf_counter() - t0}

    def add_pending(
        self,
        *,
        frame_id: int,
        accepted_ordinal: int,
        salad_descriptor: np.ndarray,
    ) -> PreparedRetrievalDescriptor:
        """Append one descriptor to the causal pending FIFO."""
        descriptor, _ = self.prepare(salad_descriptor)

        self.add_pending_prepared(
            frame_id=frame_id,
            accepted_ordinal=accepted_ordinal,
            descriptor=descriptor,
        )

        return descriptor

    def add_pending_prepared(
        self,
        *,
        frame_id: int,
        accepted_ordinal: int,
        descriptor: PreparedRetrievalDescriptor,
    ) -> None:
        """Append an already-normalized descriptor to the pending FIFO."""
        canonical_id = int(frame_id)
        ordinal = int(accepted_ordinal)
        salad = self._prepared_array(descriptor)
        if canonical_id < 0 or ordinal < 0:
            raise ValueError(
                "keyframe ID and accepted ordinal must be non-negative, "
                f"got frame_id={canonical_id}, ordinal={ordinal}"
            )

        if canonical_id in self._known_frame_ids:
            raise ValueError(f"duplicate LC frame ID {canonical_id}")

        if (
            self._last_added_ordinal is not None
            and ordinal <= self._last_added_ordinal
        ):
            raise ValueError(
                "accepted ordinals must be strictly increasing, "
                f"got {ordinal} after {self._last_added_ordinal}"
            )

        self._pending.append(
            _PendingSaladDescriptor(
                frame_id=canonical_id,
                accepted_ordinal=ordinal,
                descriptor=PreparedRetrievalDescriptor(
                    salad=salad.copy(),
                ),
            )
        )
        self._known_frame_ids.add(canonical_id)
        self._last_added_ordinal = ordinal

    def promote_mature(self, current_accepted_ordinal: int) -> tuple[int, ...]:
        """Promote descriptors at least ``maturity_lag`` accepted keyframes old."""
        current = int(current_accepted_ordinal)
        if current < 0:
            raise ValueError(
                "current_accepted_ordinal must be non-negative, "
                f"got {current}"
            )

        if (
            self._last_promotion_frontier is not None
            and current < self._last_promotion_frontier
        ):
            raise ValueError(
                "promotion frontier cannot move backwards, "
                f"got {current} after {self._last_promotion_frontier}"
            )

        self._last_promotion_frontier = current

        promoted: list[_PendingSaladDescriptor] = []
        while (
            self._pending
            and current - self._pending[0].accepted_ordinal
            >= self.maturity_lag
        ):
            promoted.append(self._pending.popleft())

        if not promoted:
            return ()

        matrix = np.stack(
            [item.descriptor.salad for item in promoted],
            axis=0,
        ).astype(np.float32, copy=False)
        self.salad_index.add(matrix)
        self.frame_ids.extend(item.frame_id for item in promoted)
        self.accepted_ordinals.extend(
            item.accepted_ordinal for item in promoted
        )

        return tuple(item.frame_id for item in promoted)

    def query_masked(
        self,
        salad_descriptor: np.ndarray,
        *,
        query_frame_id: int,
        query_accepted_ordinal: int,
        blocked_intervals: Iterable[Interval] = (),
    ) -> MaskedSaladQuery:
        """Prepare and execute one pool-aware exact query."""
        descriptor, _ = self.prepare(salad_descriptor)

        return self.query_masked_prepared(
            descriptor,
            query_frame_id=query_frame_id,
            query_accepted_ordinal=query_accepted_ordinal,
            blocked_intervals=blocked_intervals,
        )

    def query_masked_prepared(
        self,
        descriptor: PreparedRetrievalDescriptor,
        *,
        query_frame_id: int,
        query_accepted_ordinal: int,
        blocked_intervals: Iterable[Interval] = (),
    ) -> MaskedSaladQuery:
        """Search once when the mature index is nonempty, excluding blocked IDs."""
        query_ordinal = int(query_accepted_ordinal)
        canonical_query_id = int(query_frame_id)
        if canonical_query_id < 0:
            raise ValueError(
                f"query_frame_id must be non-negative, got {canonical_query_id}"
            )

        if query_ordinal < 0:
            raise ValueError(
                "query_accepted_ordinal must be non-negative, "
                f"got {query_ordinal}"
            )

        self.promote_mature(query_ordinal)

        salad = self._prepared_array(descriptor).reshape(1, -1)

        intervals = merge_intervals(blocked_intervals)
        blocked_internal = tuple(
            index
            for index, ordinal in enumerate(self.accepted_ordinals)
            if _in_intervals(ordinal, intervals)
        )
        blocked_set = set(blocked_internal)
        blocked_ids = tuple(
            self.frame_ids[index] for index in blocked_internal
        )
        ntotal = self.ntotal

        if ntotal == 0:
            result = MaskedSaladQuery(
                query_frame_id=canonical_query_id,
                query_accepted_ordinal=query_ordinal,
                candidates=(),
                blocked_intervals=intervals,
                blocked_searchable_frame_ids=(),
                blocked_count=0,
                search_k=0,
                search_calls=0,
                ntotal=0,
            )
            self.last_query = result
            return result

        search_k = min(ntotal, self.top_k + len(blocked_internal))
        scores, indices = self.salad_index.search(salad, search_k)

        ranked = sorted(
            (
                (int(index), float(score))
                for index, score in zip(indices[0], scores[0])
                if int(index) >= 0 and int(index) not in blocked_set
            ),
            key=lambda item: (-item[1], item[0]),
        )[: self.top_k]

        candidates = tuple(
            MatureSaladCandidate(
                frame_id=self.frame_ids[index],
                accepted_ordinal=self.accepted_ordinals[index],
                rank=rank,
                score=score,
            )
            for rank, (index, score) in enumerate(ranked, start=1)
        )

        result = MaskedSaladQuery(
            query_frame_id=canonical_query_id,
            query_accepted_ordinal=query_ordinal,
            candidates=candidates,
            blocked_intervals=intervals,
            blocked_searchable_frame_ids=blocked_ids,
            blocked_count=len(blocked_internal),
            search_k=search_k,
            search_calls=1,
            ntotal=ntotal,
        )

        self.last_query = result
        return result

    def _prepared_array(
        self,
        descriptor: PreparedRetrievalDescriptor,
    ) -> np.ndarray:
        salad = np.asarray(descriptor.salad, dtype=np.float32).reshape(-1)
        if salad.shape != (self.salad_descriptor_dim,):
            raise ValueError(
                f"salad_descriptor must be [{self.salad_descriptor_dim}], "
                f"got {salad.shape}"
            )

        norm = float(np.linalg.norm(salad))
        if not np.isfinite(norm) or abs(norm - 1.0) > 1e-4:
            raise ValueError(
                "prepared SALAD descriptor must be finite and L2-normalized"
            )

        return salad


def _in_intervals(value: int, intervals: tuple[Interval, ...]) -> bool:
    return any(lower <= value <= upper for lower, upper in intervals)
