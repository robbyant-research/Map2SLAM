"""Causal loop selection and the unified RiSAM adapter."""

from dataclasses import dataclass
import time
import numpy as np
from map2slam.scene.geometry import SimilarityGraphEdge
from map2slam.optimization.bindings import require_gtsam_bindings
from map2slam.optimization.pose_graph import same_edge_measurement
from map2slam.scene.geometry import CanonicalSimilarity3


def build_gnc_config(pgo_config):
    """Convert the configured raw norm to the native TLS cost cutoff."""
    tau = float(pgo_config.tls_residual_norm_threshold)
    sigma = float(pgo_config.factor_sigma)

    if not np.isfinite(tau) or tau <= 0:
        raise ValueError('TLS residual norm threshold must be finite and positive')
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('Raw TLS norm conversion requires a positive finite factor sigma')

    cutoff = .5 * (tau / sigma)**2
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError('TLS cost cutoff must be finite and positive')

    return dict(
        cutoff=cutoff,
        residual_norm_threshold=tau,
        uniform_sigma=sigma,
        schedule_policy='event-only',
        minimum_interval=0.0,
        sequential_interval=None,
    )


@dataclass(frozen=True)
class SelectionRequest:
    request_id: int
    anchor_ids: tuple[int, ...]
    initial_poses: np.ndarray
    sequential: tuple[SimilarityGraphEdge, ...]
    candidates: tuple[SimilarityGraphEdge, ...]
    is_final: bool = False
    detection_revision: int = 0

    def __post_init__(self):
        ids = tuple(map(int, self.anchor_ids))
        poses = np.array(self.initial_poses, dtype=np.float64, copy=True)
        detection_revision = int(self.detection_revision)

        if (
            self.request_id < 1
            or detection_revision < 0
            or not ids
            or tuple(sorted(set(ids))) != ids
            or poses.shape != (len(ids), 4, 4)
            or not np.isfinite(poses).all()
        ):
            raise ValueError('Invalid causal anchor snapshot')

        seq, loops = tuple(self.sequential), tuple(self.candidates)
        if (
            len(seq) != len(ids)-1
            or any(
                e.edge_class != 'sequential'
                or (e.first_frame_id, e.second_frame_id) != (a, b)
                for e, a, b in zip(seq, ids, ids[1:])
            )
        ):
            raise ValueError('Snapshot requires the complete sequential prefix')

        id_set = set(ids)
        if any(
            e.edge_class != 'loop'
            or e.first_frame_id not in id_set
            or e.second_frame_id not in id_set
            for e in loops
        ):
            raise ValueError('Candidate references an unavailable anchor')

        owners = [e.owner for e in seq + loops]
        if len(set(owners)) != len(owners):
            raise ValueError('Duplicate factor identity in snapshot')

        poses.setflags(write=False)
        object.__setattr__(self, 'anchor_ids', ids)
        object.__setattr__(self, 'initial_poses', poses)
        object.__setattr__(self, 'sequential', seq)
        object.__setattr__(self, 'candidates', loops)
        object.__setattr__(self, 'detection_revision', detection_revision)


def keep_all_selector(request, config):
    """Keep every measured candidate without evaluating a residual objective.

    This module-level callable can run in the existing spawned selector child.
    Decisions retain the same request identity and membership contract as GNC.
    """
    started = time.perf_counter()
    owners = [edge.owner for edge in request.candidates]

    return {
        "request_id": request.request_id,
        "anchor_ids": list(request.anchor_ids),
        "owners": owners,
        "weights": [1.0] * len(owners),
        "kept": owners.copy(),
        "costs": None,
        "seconds": time.perf_counter() - started,
        "solver": {"policy": "keep-all", "gnc_tls": False},
        "is_final": request.is_final,
    }


def selection_delta(request, result, active, last_request_id=0):
    """Only the request's candidate population can change membership."""
    owners = tuple(e.owner for e in request.candidates)
    weights = np.asarray(result['weights'], dtype=float)

    if (
        result['request_id'] != request.request_id
        or tuple(result['anchor_ids']) != request.anchor_ids
        or tuple(result['owners']) != owners
        or weights.shape != (len(owners),)
        or not np.isfinite(weights).all()
        or np.any((weights < 0) | (weights > 1))
    ):
        raise ValueError('Selection result identity/population mismatch')

    kept = {o for o, w in zip(owners, weights) if w >= .5}
    if set(result['kept']) != kept:
        raise ValueError('Selection mask differs from declared weight rule')

    if request.request_id <= last_request_id:
        return (), (), False

    active = set(active)
    additions = tuple(e for e in request.candidates if e.owner in kept-active)
    removals = tuple(o for o in owners if o in active-kept)

    return additions, removals, True


def selection_due(population, last_population, *, eos=False):
    """Run on loop-count changes, or at EOS when the population changed."""
    _anchors, loops = population
    if not loops or population == last_population:
        return False
    if eos or last_population is None:
        return True
    return loops != last_population[1]


class NativeRisam:
    """One monotone factor history owned by the Python selector process."""

    def __init__(self, cutoff):
        self.cutoff = float(cutoff)
        self.mode = "selector"

        _gtsam, native, identity = require_gtsam_bindings()
        self.native = native.Selector(self.cutoff)

        self.identity = {
            "revision": identity["source_revision"],
            "binding": native.__name__,
            "gtsam": identity,
            "mode": self.mode,
            "cutoff": self.cutoff,
            "schedule": "yang-normalized-1.4; positive common start; terminal 1 at 1-1e-6 or 100 updates",
            "increment_outlier_mu": False,
            "new_nodes": "current predecessor times frozen sequential measurement",
        }

        self.previous = None
        self.edges = {}
        self.initializers = {}
        self._closed = False
        self._failed = False

    def close(self):
        if not self._closed:
            self.native.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def update(self, request, *, reconsider_all=False):
        if self._closed or self._failed:
            raise RuntimeError("RiSAM session is closed or failed")

        started = time.perf_counter()
        previous = self.previous
        n = len(previous.anchor_ids) if previous else 0

        if previous and (
            request.request_id <= previous.request_id
            or request.anchor_ids[:n] != previous.anchor_ids
            or not np.array_equal(request.initial_poses[:n], previous.initial_poses)
        ):
            raise ValueError("RISAM requires a monotone immutable prefix")

        all_edges = request.sequential + request.candidates
        edges = {edge.owner: edge for edge in all_edges}

        if any(
            owner not in edges or not self._same_edge(previous_edge, edges[owner])
            for owner, previous_edge in self.edges.items()
        ):
            raise ValueError("RISAM candidate measurements cannot change or disappear")

        fresh = [edge for edge in all_edges if edge.owner not in self.edges]
        node_ids = np.array(request.anchor_ids[n:], dtype=np.uint64)
        node_matrices = np.array(request.initial_poses[n:], dtype=np.float64)
        owners = [edge.owner for edge in fresh]
        kinds = [edge.edge_class for edge in fresh]
        endpoints = np.array(
            [[edge.first_frame_id, edge.second_frame_id] for edge in fresh],
            dtype=np.uint64,
        ).reshape(-1, 2)
        measurements = np.array(
            [edge.measurement.matrix() for edge in fresh], dtype=np.float64
        ).reshape(-1, 4, 4)
        sigmas = np.array(
            [edge.sigmas_gtsam_order for edge in fresh], dtype=np.float64
        ).reshape(-1, 7)

        try:
            result = self.native.update(
                request.request_id,
                node_ids,
                node_matrices,
                owners,
                kinds,
                endpoints,
                measurements,
                sigmas,
                bool(reconsider_all),
            )
            if result["request_id"] != request.request_id or result["mode"] != self.mode:
                raise ValueError("RISAM result identity mismatch")

            estimates = {
                row["id"]: CanonicalSimilarity3.from_matrix(row["matrix"])
                for row in result["nodes"]
            }
            if tuple(estimates) != request.anchor_ids:
                raise ValueError("RISAM returned a different anchor population")

            loops = {row["owner"]: row for row in result["loops"]}
            candidate_owners = [edge.owner for edge in request.candidates]
            if (
                set(loops) != set(candidate_owners)
                or result["factors"] != 1 + len(all_edges)
            ):
                raise ValueError("RISAM returned a different factor population")

            weights = np.array([loops[owner]["weight"] for owner in candidate_owners])
            costs = np.array([loops[owner]["cost"] for owner in candidate_owners])

            if (
                not np.isfinite(weights).all()
                or not np.isfinite(costs).all()
                or np.any((weights < 0) | (weights > 1))
            ):
                raise ValueError("Invalid native selection output")

            convexified = result["convexified"]
            if reconsider_all and set(convexified) != set(candidate_owners):
                raise ValueError("Requested loop reconsideration was not executed")
        except BaseException:
            self._failed = True
            raise

        self.previous = request
        self.edges = edges
        for row in result["initializers"]:
            self.initializers[row["id"]] = np.array(row["matrix"], copy=True)

        info = {
            "native_seconds": result["seconds"],
            "objective": result["objective"],
            "max_mu_updates": result["max_mu_updates"],
            "mu_budget_reached": result["mu_budget_reached"],
            "start_mu": result["start_mu"],
            "affected_variables": result["affected_variables"],
            "convexified": convexified,
            "reconsider_all": bool(reconsider_all),
            "factor_costs": result["costs"],
            "convergence_claim": False,
        }

        selection = {
            "request_id": request.request_id,
            "anchor_ids": list(request.anchor_ids),
            "owners": candidate_owners,
            "weights": weights.tolist(),
            "costs": costs.tolist(),
            "kept": [
                owner
                for owner, weight in zip(candidate_owners, weights)
                if weight >= .5
            ],
            "seconds": time.perf_counter() - started,
            "solver": info,
        }

        return estimates, selection

    @staticmethod
    def _same_edge(first, second):
        return (
            first.source_identity == second.source_identity
            and same_edge_measurement(first, second)
        )


class RisamSelector:
    """Picklable factory; only the selector child creates native solver state."""

    def __init__(self):
        self.client = None

    def __call__(self, request, config):
        if self.client is None:
            self.client = NativeRisam(config["cutoff"])

        previous = self.client.previous
        sequential_only = (
            previous is not None
            and len(previous.candidates) == len(request.candidates)
        )
        _, selection = self.client.update(
            request, reconsider_all=request.is_final or sequential_only
        )

        return {
            **selection,
            "is_final": request.is_final,
            "native_identity": dict(self.client.identity),
        }

    def close(self):
        if self.client is not None:
            self.client.close()
