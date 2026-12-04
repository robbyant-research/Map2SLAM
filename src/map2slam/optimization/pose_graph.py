"""Frozen GTSAM iSAM2 contract for incremental canonical Sim(3) PGO."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import time
from types import MappingProxyType
from typing import Literal, Mapping, Sequence

import numpy as np

from map2slam.optimization.bindings import require_gtsam_bindings
from map2slam.scene.geometry import CanonicalSimilarity3
from map2slam.scene.geometry import SimilarityGraphEdge
from map2slam.optimization.bindings import _canonical_similarity
from map2slam.optimization.bindings import _gtsam_similarity


FactorClass = Literal["gauge", "sequential", "loop"]


@dataclass(frozen=True)
class FrozenISAM2Contract:
    """Estimator-defining iSAM2 parameters exposed by the installed binding."""

    optimizer: str = "ISAM2GaussNewtonParams"
    wildfire_threshold: float = 0.001
    relinearize_threshold: float = 0.1
    relinearize_skip: int = 1
    factorization: str = "CHOLESKY"
    enable_relinearization: bool = True
    evaluate_nonlinear_error: bool = False
    cache_linearized_factors: bool = True
    enable_detailed_results: bool = True
    enable_partial_relinearization_check: bool = False
    find_unused_factor_slots: bool = False
    enable_adaptive_reorder: bool = False
    updates_per_mutation: int = 1
    empty_followup_updates: int = 0

    @property
    def python_distribution(self) -> str:
        return "gtsam"

    @property
    def python_distribution_version(self) -> str:
        _gtsam, _native, identity = require_gtsam_bindings()
        return identity["python_distribution_version"]

    def manifest(self) -> Mapping[str, object]:
        gtsam, _native, identity = require_gtsam_bindings()

        payload = asdict(self)
        payload["python_distribution"] = self.python_distribution
        payload["python_distribution_version"] = identity["python_distribution_version"]
        payload["gtsam_build"] = identity
        payload["python_binding"] = {
            "factor_removal": "ISAM2.update(graph, values, removeFactorIndices)",
            "new_factor_indices": "ISAM2Result.getNewFactorsIndices()",
            "per_update_params_exported": hasattr(gtsam, "ISAM2UpdateParams"),
        }

        return MappingProxyType(payload)

    def to_json(self) -> str:
        return json.dumps(
            dict(self.manifest()), sort_keys=True, separators=(",", ":")
        )

    def make_params(self):
        gtsam, _native, _identity = require_gtsam_bindings()

        params = gtsam.ISAM2Params()
        params.setOptimizationParams(
            gtsam.ISAM2GaussNewtonParams(self.wildfire_threshold)
        )
        params.setRelinearizeThreshold(self.relinearize_threshold)
        params.relinearizeSkip = self.relinearize_skip
        params.setFactorization(self.factorization)
        params.enableRelinearization = self.enable_relinearization
        params.evaluateNonlinearError = self.evaluate_nonlinear_error
        params.cacheLinearizedFactors = self.cache_linearized_factors
        params.enableDetailedResults = self.enable_detailed_results
        params.enablePartialRelinearizationCheck = (
            self.enable_partial_relinearization_check
        )
        params.findUnusedFactorSlots = self.find_unused_factor_slots

        return params


ASYNC_ISAM2_CONTRACT = FrozenISAM2Contract()


@dataclass(frozen=True)
class IncrementalFactorBinding:
    owner: str
    factor_index: int
    factor_class: FactorClass

    def __post_init__(self) -> None:
        if not self.owner:
            raise ValueError("incremental factor owner must be non-empty")
        if int(self.factor_index) != self.factor_index or self.factor_index < 0:
            raise ValueError("incremental factor index must be non-negative")
        if self.factor_class not in {"gauge", "sequential", "loop"}:
            raise ValueError("incremental factor class is invalid")


class IncrementalFactorLedger:
    """Commit factor-slot ownership only after one iSAM2 update succeeds."""

    def __init__(self) -> None:
        self._bindings: dict[str, IncrementalFactorBinding] = {}

    @property
    def bindings(self) -> Mapping[str, IncrementalFactorBinding]:
        return MappingProxyType(dict(self._bindings))

    def factor_index(self, owner: str) -> int:
        try:
            return self._bindings[owner].factor_index
        except KeyError as exc:
            raise KeyError(f"unknown incremental factor owner {owner!r}") from exc

    def validate_delta(
        self,
        additions: Sequence[tuple[str, FactorClass]],
        removals: Sequence[str],
    ) -> None:
        addition_owners = tuple(owner for owner, _factor_class in additions)
        removal_owners = tuple(removals)

        if len(addition_owners) != len(set(addition_owners)):
            raise ValueError("incremental factor additions repeat an owner")
        if len(removal_owners) != len(set(removal_owners)):
            raise ValueError("incremental factor removals repeat an owner")

        missing = tuple(owner for owner in removal_owners if owner not in self._bindings)
        if missing:
            raise ValueError(f"incremental factor removals are unknown: {missing}")

        replacing = set(removal_owners)
        conflicts = tuple(
            owner
            for owner in addition_owners
            if owner in self._bindings and owner not in replacing
        )
        if conflicts:
            raise ValueError(f"incremental factor additions already exist: {conflicts}")

        for owner, factor_class in additions:
            IncrementalFactorBinding(owner, 0, factor_class)

    def removal_indices(self, removals: Sequence[str]) -> tuple[int, ...]:
        self.validate_delta((), removals)

        return tuple(self._bindings[owner].factor_index for owner in removals)

    def commit_delta(
        self,
        additions: Sequence[tuple[str, FactorClass]],
        new_factor_indices: Sequence[int],
        removals: Sequence[str] = (),
    ) -> tuple[IncrementalFactorBinding, ...]:
        self.validate_delta(additions, removals)

        indices = tuple(int(index) for index in new_factor_indices)

        if len(indices) != len(additions):
            raise ValueError("returned factor-index count differs from additions")
        if len(indices) != len(set(indices)) or any(index < 0 for index in indices):
            raise ValueError("returned factor indices must be unique and non-negative")

        retained_indices = {
            binding.factor_index
            for owner, binding in self._bindings.items()
            if owner not in removals
        }
        reused = tuple(index for index in indices if index in retained_indices)
        if reused:
            raise ValueError(f"returned factor indices alias retained factors: {reused}")

        for owner in removals:
            del self._bindings[owner]

        committed = []
        for (owner, factor_class), index in zip(
            additions, indices, strict=True
        ):
            binding = IncrementalFactorBinding(
                owner,
                index,
                factor_class,
            )
            self._bindings[owner] = binding
            committed.append(binding)

        return tuple(committed)


def same_edge_measurement(
    first: SimilarityGraphEdge,
    second: SimilarityGraphEdge,
) -> bool:
    """Compare the small frozen Sim3 factor when an owner revision is reused."""
    return (
        first.owner == second.owner
        and first.edge_class == second.edge_class
        and first.endpoint_identity == second.endpoint_identity
        and np.array_equal(first.measurement.matrix(), second.measurement.matrix())
        and np.array_equal(first.sigmas_gtsam_order, second.sigmas_gtsam_order)
        and (
            (
                first.covariance_gtsam_order is None
                and second.covariance_gtsam_order is None
            )
            or (
                first.covariance_gtsam_order is not None
                and second.covariance_gtsam_order is not None
                and np.array_equal(
                    first.covariance_gtsam_order,
                    second.covariance_gtsam_order,
                )
            )
        )
    )


def _edge_factor(
    edge: SimilarityGraphEdge,
    keys: Mapping[int, int],
    gtsam,
    huber_delta=None,
):
    if edge.covariance_gtsam_order is None:
        noise = gtsam.noiseModel.Diagonal.Sigmas(edge.sigmas_gtsam_order)
    else:
        noise = gtsam.noiseModel.Gaussian.Covariance(
            edge.covariance_gtsam_order
        )

    if huber_delta is not None:
        noise = gtsam.noiseModel.Robust.Create(
            gtsam.noiseModel.mEstimator.Huber.Create(huber_delta), noise
        )

    return gtsam.BetweenFactorSimilarity3(
        keys[edge.first_frame_id],
        keys[edge.second_frame_id],
        _gtsam_similarity(edge.measurement, gtsam),
        noise,
    )


@dataclass(frozen=True)
class IncrementalPgoUpdate:
    kind: Literal["initialize", "sequential", "loop_delta", "batch"]
    update_index: int
    new_anchor_id: int | None
    added_factor_owners: tuple[str, ...]
    removed_factor_owners: tuple[str, ...]
    new_factor_indices: tuple[int, ...]
    variables_relinearized: int
    variables_reeliminated: int
    requires_global_publication: bool
    estimates: Mapping[int, CanonicalSimilarity3]
    update_seconds: float
    estimate_seconds: float

    def __post_init__(self) -> None:
        if self.update_index < 1:
            raise ValueError("incremental PGO update index must be positive")
        if self.variables_relinearized < 0 or self.variables_reeliminated < 0:
            raise ValueError("incremental PGO update counters must be non-negative")
        if not math.isfinite(self.update_seconds) or self.update_seconds < 0.0:
            raise ValueError("incremental PGO update time must be finite")
        if not math.isfinite(self.estimate_seconds) or self.estimate_seconds < 0.0:
            raise ValueError("incremental PGO estimate time must be finite")

        object.__setattr__(self, "estimates", MappingProxyType(dict(self.estimates)))


class IncrementalSim3Pgo:
    """Single-owner stateful iSAM2 service for an append-only anchor graph."""

    def __init__(
        self,
        contract: FrozenISAM2Contract = ASYNC_ISAM2_CONTRACT,
        *,
        huber_delta: float | None = None,
    ) -> None:
        gtsam, _native, _identity = require_gtsam_bindings()

        self.contract = contract
        if huber_delta is not None and (
            not math.isfinite(huber_delta) or huber_delta <= 0
        ):
            raise ValueError("Huber delta must be positive finite")

        self.huber_delta = huber_delta
        self._gtsam = gtsam
        self._isam = gtsam.ISAM2(contract.make_params())
        self._ledger = IncrementalFactorLedger()
        self._anchor_ids: list[int] = []
        self._keys: dict[int, int] = {}
        self._node_initializers: dict[int, CanonicalSimilarity3] = {}
        self._edges: dict[str, SimilarityGraphEdge] = {}
        self._factor_history: dict[str, dict[str, SimilarityGraphEdge]] = {}
        self._gauge_value: CanonicalSimilarity3 | None = None
        self._update_count = 0
        self._failed = False

    @property
    def anchor_ids(self) -> tuple[int, ...]:
        return tuple(self._anchor_ids)

    @property
    def factor_bindings(self) -> Mapping[str, IncrementalFactorBinding]:
        return self._ledger.bindings

    @property
    def active_edges(self) -> tuple[SimilarityGraphEdge, ...]:
        return tuple(self._edges.values())

    @property
    def failed(self) -> bool:
        return self._failed

    def _require_live(self) -> None:
        if self._failed:
            raise RuntimeError("incremental PGO service failed and cannot continue")

    def _key(self, frame_id: int) -> int:
        try:
            return self._keys[int(frame_id)]
        except KeyError as exc:
            raise ValueError(f"incremental PGO anchor {frame_id} is absent") from exc

    def _estimate_one(self, frame_id: int) -> CanonicalSimilarity3:
        return _canonical_similarity(
            self._isam.calculateEstimateSimilarity3(self._key(frame_id))
        )

    def estimates(self) -> Mapping[int, CanonicalSimilarity3]:
        self._require_live()

        return MappingProxyType(
            {frame_id: self._estimate_one(frame_id) for frame_id in self._anchor_ids}
        )

    def _run_update(
        self,
        *,
        kind: Literal["initialize", "sequential", "loop_delta", "batch"],
        graph,
        values,
        additions: Sequence[tuple[str, FactorClass]],
        removals: Sequence[str] = (),
        new_anchor_id: int | None = None,
        always_global: bool = False,
    ) -> IncrementalPgoUpdate:
        self._require_live()
        self._ledger.validate_delta(additions, removals)
        remove_indices = self._ledger.removal_indices(removals)

        started = time.perf_counter()
        try:
            result = self._isam.update(graph, values, remove_indices)
        except Exception:
            self._failed = True
            raise

        update_seconds = time.perf_counter() - started
        new_indices = tuple(int(value) for value in result.getNewFactorsIndices())
        try:
            self._ledger.commit_delta(additions, new_indices, removals)
        except Exception:
            self._failed = True
            raise

        self._update_count += 1
        relinearized = int(result.getVariablesRelinearized())
        reeliminated = int(result.getVariablesReeliminated())
        global_publication = bool(always_global or relinearized > 0)

        estimate_started = time.perf_counter()
        if global_publication:
            estimates = dict(self.estimates())
        elif new_anchor_id is None:
            estimates = {}
        else:
            estimates = {new_anchor_id: self._estimate_one(new_anchor_id)}
        estimate_seconds = time.perf_counter() - estimate_started

        return IncrementalPgoUpdate(
            kind=kind,
            update_index=self._update_count,
            new_anchor_id=new_anchor_id,
            added_factor_owners=tuple(owner for owner, _class in additions),
            removed_factor_owners=tuple(removals),
            new_factor_indices=new_indices,
            variables_relinearized=relinearized,
            variables_reeliminated=reeliminated,
            requires_global_publication=global_publication,
            estimates=estimates,
            update_seconds=update_seconds,
            estimate_seconds=estimate_seconds,
        )

    def initialize(
        self,
        frame_id: int,
        value: CanonicalSimilarity3,
    ) -> IncrementalPgoUpdate:
        self._require_live()
        frame_id = int(frame_id)
        if self._anchor_ids:
            raise ValueError("incremental PGO gauge is already initialized")

        key = int(self._gtsam.symbol("x", 0))
        graph = self._gtsam.NonlinearFactorGraph()
        values = self._gtsam.Values()
        values.insert(key, _gtsam_similarity(value, self._gtsam))

        tight = self._gtsam.noiseModel.Diagonal.Sigmas(np.full(7, 1e-6))
        graph.add(
            self._gtsam.PriorFactorSimilarity3(
                key,
                _gtsam_similarity(value, self._gtsam),
                tight,
            )
        )

        owner = f"gauge:{frame_id}"
        self._anchor_ids.append(frame_id)
        self._keys[frame_id] = key
        self._node_initializers[frame_id] = value
        self._gauge_value = value

        try:
            return self._run_update(
                kind="initialize",
                graph=graph,
                values=values,
                additions=((owner, "gauge"),),
                new_anchor_id=frame_id,
            )
        except Exception:
            self._failed = True
            raise

    def append_batch(
        self,
        sequential_edges: Sequence[SimilarityGraphEdge] = (),
        loop_edges: Sequence[SimilarityGraphEdge] = (),
    ) -> IncrementalPgoUpdate:
        """Add the ready chain and loops in one update, retaining every factor."""
        self._require_live()
        if not self._anchor_ids or not (sequential_edges or loop_edges):
            raise ValueError("batch requires an initialized graph and new factors")

        keys = dict(self._keys)
        anchor_ids = list(self._anchor_ids)
        initializers = {}
        previous_id = anchor_ids[-1]
        previous = self._estimate_one(previous_id)
        edges = tuple(sequential_edges) + tuple(loop_edges)
        additions = tuple(
            (edge.owner, edge.edge_class) for edge in edges
        )

        self._ledger.validate_delta(additions, ())

        for edge in sequential_edges:
            frame_id = edge.second_frame_id
            if (
                edge.edge_class != "sequential"
                or edge.first_frame_id != previous_id
                or frame_id in keys
                or frame_id <= previous_id
            ):
                raise ValueError("batch sequential edges must be a new causal chain")

            previous = previous.compose(edge.measurement)
            keys[frame_id] = int(self._gtsam.symbol("x", len(anchor_ids)))
            anchor_ids.append(frame_id)
            initializers[frame_id] = previous
            previous_id = frame_id

        for edge in loop_edges:
            if (
                edge.edge_class != "loop"
                or edge.first_frame_id not in keys
                or edge.second_frame_id not in keys
            ):
                raise ValueError("batch loop endpoints must exist in the resulting graph")

        graph = self._gtsam.NonlinearFactorGraph()
        for edge in edges:
            graph.add(_edge_factor(edge, keys, self._gtsam, self.huber_delta))

        values = self._gtsam.Values()
        for frame_id, value in initializers.items():
            values.insert(keys[frame_id], _gtsam_similarity(value, self._gtsam))

        self._keys = keys
        self._anchor_ids = anchor_ids
        self._node_initializers.update(initializers)
        self._edges.update((edge.owner, edge) for edge in edges)

        try:
            update = self._run_update(
                kind="batch",
                graph=graph,
                values=values,
                additions=additions,
                always_global=True,
            )
            for edge in loop_edges:
                self._factor_history.setdefault(edge.owner, {})[edge.source_identity] = edge

            return update
        except Exception:
            self._failed = True
            raise

    def apply_loop_delta(
        self,
        additions: Sequence[SimilarityGraphEdge] = (),
        removals: Sequence[str] = (),
    ) -> IncrementalPgoUpdate:
        self._require_live()
        additions = tuple(additions)
        removals = tuple(str(owner) for owner in removals)
        if not additions and not removals:
            raise ValueError("incremental loop delta cannot be empty")

        specs = []
        for edge in additions:
            if edge.edge_class != "loop":
                raise ValueError("loop delta additions must be loop factors")
            if (
                edge.first_frame_id not in self._keys
                or edge.second_frame_id not in self._keys
            ):
                raise ValueError("loop factor references an absent anchor")

            prior = self._factor_history.get(edge.owner, {}).get(edge.source_identity)
            if prior is not None and not same_edge_measurement(prior, edge):
                raise ValueError("loop measurement changed without a new factor revision")

            specs.append((edge.owner, "loop"))

        for owner in removals:
            binding = self._ledger.bindings.get(owner)
            if binding is None:
                raise ValueError(f"incremental factor removals are unknown: {(owner,)}")
            if binding.factor_class != "loop":
                raise ValueError("only loop factors may be removed")

        self._ledger.validate_delta(specs, removals)

        graph = self._gtsam.NonlinearFactorGraph()
        for edge in additions:
            graph.add(_edge_factor(edge, self._keys, self._gtsam, self.huber_delta))

        update = self._run_update(
            kind="loop_delta",
            graph=graph,
            values=self._gtsam.Values(),
            additions=specs,
            removals=removals,
            always_global=True,
        )

        for owner in removals:
            del self._edges[owner]

        for edge in additions:
            self._edges[edge.owner] = edge
            self._factor_history.setdefault(edge.owner, {})[edge.source_identity] = edge

        return update

    def objective(self) -> float:
        self._require_live()
        value = float(self._isam.getFactorsUnsafe().error(self._isam.calculateEstimate()))
        if not math.isfinite(value):
            raise RuntimeError("incremental PGO objective is not finite")
        return value


__all__ = [
    "ASYNC_ISAM2_CONTRACT",
    "FrozenISAM2Contract",
    "IncrementalFactorBinding",
    "IncrementalFactorLedger",
    "IncrementalPgoUpdate",
    "IncrementalSim3Pgo",
]
