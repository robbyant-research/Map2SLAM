"""Independent LC and process-isolated PGO for immutable tracking observations."""

from __future__ import annotations

import multiprocessing as mp
import resource
import threading
import time
import traceback

import numpy as np


from collections import deque
from types import MappingProxyType
from typing import Callable
from map2slam.scene.frame import (
    Frame,
    AnchorLink,
    LCFrameObservation,
)
from map2slam.loop_closure.geometry import DirectPgoLoop, S07N_HUBER_DELTA
from map2slam.optimization.pose_graph import IncrementalSim3Pgo, ASYNC_ISAM2_CONTRACT
from map2slam.scene.geometry import SimilarityGraphEdge, absolute_owner_similarity
from map2slam.optimization.loop_selection import (
    SelectionRequest,
    selection_delta,
    selection_due,
)
from map2slam.scene.trajectory import TrajectorySnapshot
from map2slam.runtime.devices import BackendGpuAdmission
from map2slam.io.recording.events import (
    VisualizationAnchorAppend,
    VisualizationFrameAppend,
    VisualizationAnchorRevision,
    VisualizationPgoState,
    VisualizationLoopDetection,
    VisualizationState,
)


_VISUALIZATION_STATE_OUTBOX_ITEMS = 64
_PGO_READY_TIMEOUT = 60.0
_CLEANUP_JOIN_TIMEOUT = 5.0


def _selector_process_main(connection, config, select):
    """Run expensive native selection outside the tracking and PGO processes."""
    try:
        connection.send({'ready': True})

        while True:
            request = connection.recv()
            if request is None:
                return

            connection.send(select(request, config))
    except BaseException:
        try:
            connection.send({'error': traceback.format_exc()})
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        try:
            close = getattr(select, 'close', None)
            if close is not None:
                close()
        finally:
            connection.close()


def _pgo_main(connection, huber_delta=S07N_HUBER_DELTA):
    """Own native GTSAM and optimized keyframe state outside tracking's GIL."""
    try:
        solver = IncrementalSim3Pgo(ASYNC_ISAM2_CONTRACT, huber_delta=huber_delta)

        frame_count = 0
        estimates = {}
        revision = 0
        selection_revision = 0
        evaluated_loop_detection_revision = 0
        evaluated_loop_owners: tuple[str, ...] = ()
        ever_active = set()

        connection.send({"ready": True})

        while True:
            message = connection.recv()
            if message["kind"] == "stop":
                edges = [
                    {
                        "first": e.first_frame_id,
                        "second": e.second_frame_id,
                        "owner": e.owner,
                        "class": e.edge_class,
                        "source_identity": e.source_identity,
                        "measurement": e.measurement.matrix().tolist(),
                        "sigmas": e.sigmas_gtsam_order.tolist(),
                    }
                    for e in solver.active_edges
                ]
                connection.send({
                    "objective": solver.objective() if solver.anchor_ids else None,
                    "edges": edges,
                    "factor_count": len(solver.factor_bindings),
                    "factor_bindings": [
                        dict(
                            owner=b.owner,
                            factor_index=b.factor_index,
                            factor_class=b.factor_class,
                        )
                        for b in solver.factor_bindings.values()
                    ],
                    "initializers": {
                        key: value.matrix()
                        for key, value in solver._node_initializers.items()
                    },
                    "contract": dict(solver.contract.manifest()),
                    "cpu_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    "selection_revision": selection_revision,
                    "evaluated_loop_detection_revision": evaluated_loop_detection_revision,
                    "evaluated_loop_owners": evaluated_loop_owners,
                })
                return

            started = time.perf_counter()
            sequential = []
            updates = []
            for frame_id, pose, edge in message["frames"]:
                if pose is not None:
                    if not solver.anchor_ids:
                        if edge is not None:
                            raise ValueError("first anchor cannot carry a sequential edge")

                        updates.append(
                            solver.initialize(
                                frame_id,
                                absolute_owner_similarity(pose, 1.0),
                            )
                        )
                    else:
                        if edge is None:
                            raise ValueError("new anchor lacks its sequential measurement")

                        sequential.append(edge)

                frame_count += 1

            if sequential:
                updates.append(solver.append_batch(sequential))

            decision_events = []
            for request, decision in message.get('decisions', ()):
                active = {e.owner for e in solver.active_edges if e.edge_class == 'loop'}
                additions, removals, accepted = selection_delta(
                    request,
                    decision,
                    active,
                    selection_revision,
                )
                if accepted:
                    if additions or removals:
                        updates.append(solver.apply_loop_delta(additions, removals))

                    selection_revision = request.request_id
                    evaluated_loop_detection_revision = request.detection_revision
                    evaluated_loop_owners = tuple(
                        edge.owner for edge in request.candidates
                    )
                    decision_events.append(
                        dict(
                            request_id=request.request_id,
                            added=[e.owner for e in additions],
                            removed=list(removals),
                            reactivated=[
                                e.owner for e in additions if e.owner in ever_active
                            ],
                            applied=time.perf_counter(),
                            active=sorted(
                                (active-set(removals)) | {e.owner for e in additions}
                            ),
                        )
                    )
                    ever_active.update(e.owner for e in additions)

            for update in updates:
                estimates.update(update.estimates)

            publication_started = time.perf_counter()
            revision += 1
            result = {
                "revision": revision,
                "frame_count": frame_count,
                "anchor_ids": solver.anchor_ids,
                "anchor_poses_c2w": np.asarray([
                    estimates[anchor].transform_pose(np.eye(4))
                    for anchor in solver.anchor_ids
                ]),
                "anchor_scales": np.asarray([
                    estimates[anchor].scale for anchor in solver.anchor_ids
                ]),
                "selection_revision": selection_revision,
                "evaluated_loop_detection_revision": evaluated_loop_detection_revision,
                "evaluated_loop_owners": evaluated_loop_owners,
                "active_loop_edges": tuple(
                    sorted(
                        (edge.owner, edge.first_frame_id, edge.second_frame_id)
                        for edge in solver.active_edges
                        if edge.edge_class == "loop"
                    )
                ),
                "record": {
                    "start": started,
                    "end": time.perf_counter(),
                    "frames_added": len(message["frames"]),
                    "anchors_added": sum(frame[1] is not None for frame in message["frames"]),
                    "frame_count": frame_count,
                    "anchor_count": len(estimates),
                    "updates": len(updates),
                    "update_seconds": sum(u.update_seconds for u in updates),
                    "estimate_seconds": sum(u.estimate_seconds for u in updates),
                    "keyframe_publication_seconds": time.perf_counter() - publication_started,
                    "variables_relinearized": sum(u.variables_relinearized for u in updates),
                    "new_factor_indices": [i for u in updates for i in u.new_factor_indices],
                    "selection_events": decision_events,
                },
            }

            connection.send(result)
    except BaseException:
        try:
            connection.send({"error": traceback.format_exc()})
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        connection.close()


class AsyncTrajectoryBackend:
    """Own the ordered LC, selector and PGO handoff for tracking observations.

    The LC thread consumes immutable accepted observations in causal order;
    queued LC work has priority over dense inference at shared GPU admission. A
    selector dispatch thread owns requests to a Python process using GNC-TLS
    or keep-all selection. It starts even without loop candidates but receives
    no empty requests.
    The PGO dispatch thread drains finite ready prefixes into a separate process
    that owns the solver; selector decisions change reversible loop membership.

    An optional visualization dispatch thread delivers incremental state events
    in publication order outside backend locks and GPU admission. State delivery
    failure makes the recording close fail. The selection consumer is part of
    dispatch and its errors remain fatal.
    """

    def __init__(
        self,
        lc_consumer: Callable | None = None,
        *,
        gpu_admission: BackendGpuAdmission | None = None,
        selection_consumer: Callable | None = None,
        visualization_state_observer: (
            Callable[[VisualizationState, float], bool | None] | None
        ) = None,
        gnc_config,
        selector_function,
        huber_delta: float = S07N_HUBER_DELTA,
    ):
        if gnc_config is None or selector_function is None:
            raise ValueError('The event-only loop selector is required')

        huber_delta = float(huber_delta)
        if not np.isfinite(huber_delta) or huber_delta <= 0:
            raise ValueError('PGO Huber delta must be positive finite')

        self._condition = threading.Condition()
        self._output_lock = threading.Lock()

        self._provisional_frames: dict[int, Frame] = {}
        self._provisional_revisions: dict[int, int] = {}
        self._frames: dict[int, Frame] = {}
        self._observations: dict[int, Frame] = {}

        self._pending_frames = deque()
        self._pending_lc = deque()
        self._pending_decisions = deque()
        self._sequential = []
        self._candidate_loops = {}
        self._loop_detection_revision = 0
        self._loop_detection_revisions: dict[str, int] = {}
        self.gnc_config = gnc_config
        self._selector_done = False
        self.selection_records = []
        self.selection_inflight = None
        self._last_lc_ordinal = -1
        self._closed = False
        self._lc_done = False
        self._fatal = None
        self._latest = None
        self._lc_consumer = lc_consumer or (lambda observation, observations: ())
        self.gpu_admission = gpu_admission
        self.selection_consumer = selection_consumer

        self.visualization_state_observer = visualization_state_observer
        self.visualization_state_observer_errors: list[str] = []
        self._visualization_state_outbox: deque[
            tuple[float, VisualizationState]
        ] = deque()
        self._visualization_state_next_ticket = 0
        self._visualization_state_enqueue_ticket = 0
        self._pose_state_dispatch_stop = False
        self._visualization_state_inflight = False
        self._visualization_state_failed = False
        self._pose_state_revision = 0

        self.batch_records = []
        self.lc_inflight = None
        self.loop_records = []
        self.lc_count = 0
        self.processed_frames = 0
        self.final_graph = None
        self.drain_seconds = None

        context = mp.get_context("spawn")
        self._connection = None
        self._selector_connection = None
        self._process = None
        self._selector_process = None
        self._lc_thread = None
        self._selector_thread = None
        self._pgo_thread = None
        self._pose_state_thread = None

        try:
            self._connection, child = context.Pipe()
            with child:
                self._process = context.Process(
                    target=_pgo_main,
                    args=(child, huber_delta),
                    name="trajectory-pgo",
                    daemon=True,
                )
                self._process.start()

            if not self._connection.poll(_PGO_READY_TIMEOUT):
                raise TimeoutError("PGO process did not signal ready")
            handshake = self._connection.recv()
            if "error" in handshake:
                raise RuntimeError(handshake["error"])
            if handshake.get("ready") is not True:
                raise RuntimeError("invalid PGO ready handshake")

            self._selector_connection, selector_child = context.Pipe()
            with selector_child:
                self._selector_process = context.Process(
                    target=_selector_process_main,
                    args=(selector_child, gnc_config, selector_function),
                    name="trajectory-selector",
                    daemon=True,
                )
                self._selector_process.start()

            self._selector_thread = threading.Thread(
                target=self._selector_main,
                name="trajectory-selection",
                daemon=True,
            )
            self._selector_thread.start()

            self._lc_thread = threading.Thread(
                target=self._lc_main,
                name="trajectory-lc",
                daemon=True,
            )
            self._pgo_thread = threading.Thread(
                target=self._pgo_main,
                name="trajectory-dispatch",
                daemon=True,
            )

            if self.visualization_state_observer is not None:
                self._pose_state_thread = threading.Thread(
                    target=self._pose_state_main,
                    name="visualization-pose-state",
                    daemon=True,
                )
                self._pose_state_thread.start()

            self._lc_thread.start()
            self._pgo_thread.start()
        except BaseException as exc:
            try:
                self._abort_workers(exc)
            finally:
                self._close_connections()
            raise

    def _abort_workers(self, error):
        self._fail(error)
        with self._condition:
            self._pose_state_dispatch_stop = True
            self._condition.notify_all()

        for process in (self._process, self._selector_process):
            if process is not None and process.is_alive():
                process.terminate()
                process.join(_CLEANUP_JOIN_TIMEOUT)
                if process.is_alive():
                    process.kill()
                    process.join(_CLEANUP_JOIN_TIMEOUT)

        for thread in (
            self._lc_thread,
            self._selector_thread,
            self._pgo_thread,
            self._pose_state_thread,
        ):
            if thread is not None and thread.is_alive():
                thread.join(_CLEANUP_JOIN_TIMEOUT)

    def _close_connections(self):
        for connection in (self._connection, self._selector_connection):
            if connection is not None:
                connection.close()

    def check_error(self):
        if self._fatal is not None:
            raise RuntimeError("asynchronous trajectory backend failed") from self._fatal

    def _fail(self, error):
        with self._condition:
            if self._fatal is None:
                self._fatal = error
            self._condition.notify_all()

        if self.gpu_admission is not None:
            self.gpu_admission.close()

    def _receive(self):
        while not self._connection.poll(0.1):
            self.check_error()
            if not self._process.is_alive():
                raise RuntimeError(f"PGO process exited with {self._process.exitcode}")

        result = self._connection.recv()
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def _pose_state_main(self) -> None:
        """Deliver incremental visualization events in their publication order."""
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._visualization_state_outbox
                    or self._pose_state_dispatch_stop
                )
                if not self._visualization_state_outbox:
                    if self._pose_state_dispatch_stop:
                        return
                    continue

                occurred_at, event = self._visualization_state_outbox.popleft()
                self._visualization_state_inflight = True
                self._condition.notify_all()

            error = None
            try:
                accepted = self.visualization_state_observer(event, occurred_at)
                if accepted is False:
                    raise RuntimeError("visualization-state observer rejected event")
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"

            with self._condition:
                self._visualization_state_inflight = False
                if error is not None:
                    self.visualization_state_observer_errors.append(error)
                    self._visualization_state_failed = True
                    self._visualization_state_outbox.clear()
                self._condition.notify_all()

    def _next_visualization_revision_locked(self) -> int:
        self._pose_state_revision += 1
        return self._pose_state_revision

    def _enqueue_visualization_state_locked(self, event: VisualizationState) -> None:
        if self._visualization_state_failed:
            return

        occurred_at = time.perf_counter()
        ticket = self._visualization_state_next_ticket
        self._visualization_state_next_ticket += 1

        self._condition.wait_for(
            lambda: self._visualization_state_failed
            or self._fatal is not None
            or self._pose_state_dispatch_stop
            or (
                ticket == self._visualization_state_enqueue_ticket
                and len(self._visualization_state_outbox)
                < _VISUALIZATION_STATE_OUTBOX_ITEMS
            )
        )

        if (
            self._visualization_state_failed
            or self._fatal is not None
            or self._pose_state_dispatch_stop
        ):
            return

        self._visualization_state_outbox.append((occurred_at, event))
        self._visualization_state_enqueue_ticket += 1
        self._condition.notify_all()

    def _wait_pose_state_delivery(self, deadline: float | None) -> bool:
        if self._pose_state_thread is None:
            return True

        with self._condition:
            while True:
                if self._visualization_state_failed:
                    return False
                if (
                    not self._visualization_state_outbox
                    and not self._visualization_state_inflight
                ):
                    return True
                if self._fatal is not None:
                    return False

                remaining = (
                    None
                    if deadline is None
                    else max(0.0, deadline - time.perf_counter())
                )
                if remaining == 0.0:
                    return False

                self._condition.wait(remaining)

    def _publish_frame_state_locked(
        self,
        frame: Frame,
        link: AnchorLink | None,
    ) -> None:
        if self.visualization_state_observer is None:
            return

        revision = self._next_visualization_revision_locked()
        if frame.is_anchor:
            if link is not None:
                raise ValueError("provisional anchor cannot carry an owner link")

            event: VisualizationState = VisualizationAnchorAppend(
                revision,
                frame.frame_id,
                frame.timestamp,
                frame.pose_c2w,
            )
        else:
            if link is None:
                raise ValueError("provisional non-anchor lacks an owner link")

            event = VisualizationFrameAppend(
                revision,
                frame.frame_id,
                frame.timestamp,
                link.anchor_id,
                link.pose_c2a,
            )

        self._enqueue_visualization_state_locked(event)

    def _publish_anchor_revision_locked(
        self,
        updates: dict[int, Frame],
    ) -> None:
        if self.visualization_state_observer is None:
            return

        anchors = tuple(
            frame_id
            for frame_id, frame in updates.items()
            if frame.is_anchor
        )
        if not anchors:
            return

        event = VisualizationAnchorRevision(
            self._next_visualization_revision_locked(),
            anchors,
            np.stack([updates[anchor_id].pose_c2w for anchor_id in anchors]),
        )

        self._enqueue_visualization_state_locked(event)

    def _publish_pgo_state_locked(self, snapshot: TrajectorySnapshot) -> None:
        if self.visualization_state_observer is None:
            return

        matrices = snapshot.anchor_poses_c2w.copy()
        matrices[:, :3, :3] *= snapshot.anchor_scales[:, None, None]
        event = VisualizationPgoState(
            state_revision=self._next_visualization_revision_locked(),
            pgo_revision=snapshot.revision,
            frame_count=snapshot.frame_count,
            anchor_ids=snapshot.anchor_ids,
            anchor_matrices=matrices,
            selection_revision=snapshot.selection_revision,
            evaluated_loop_detection_revision=(
                snapshot.evaluated_loop_detection_revision
            ),
            evaluated_loop_owners=snapshot.evaluated_loop_owners,
            active_loop_edges=snapshot.active_loop_edges,
        )

        self._enqueue_visualization_state_locked(event)

    def append_frame(
        self,
        frame: Frame,
        *,
        sequential_edge: SimilarityGraphEdge | None = None,
        link: AnchorLink | None = None,
    ):
        self.check_error()

        # No dense arrays cross IPC and no solver work is under this lock.
        with self._condition:
            if self._closed:
                raise RuntimeError("tracking input is closed")
            if frame.frame_id not in self._provisional_frames:
                raise ValueError("finalized frame has no causal provisional publication")
            if self._provisional_frames[frame.frame_id] is not frame:
                raise ValueError("finalized frame is not the latest provisional revision")
            if frame.frame_id in self._frames or (
                self._frames and frame.frame_id <= next(reversed(self._frames))
            ):
                raise ValueError("physical frames must be unique and causal")

            if frame.is_anchor:
                previous = next(reversed(self._observations), None)
                if link is not None or (previous is None) != (sequential_edge is None):
                    raise ValueError("anchor event must contain its matching sequential edge")
                if sequential_edge is not None and (
                    sequential_edge.first_frame_id != previous
                    or sequential_edge.second_frame_id != frame.frame_id
                ):
                    raise ValueError("sequential endpoints differ from tracking anchors")

                self._observations[frame.frame_id] = frame
                if sequential_edge is not None:
                    self._sequential.append(sequential_edge)
            elif (
                sequential_edge is not None
                or link is None
                or link.frame_id != frame.frame_id
                or link.anchor_id not in self._observations
            ):
                raise ValueError("non-anchor must link to a committed tracking anchor")

            self._frames[frame.frame_id] = frame
            self._pending_frames.append(
                (frame.frame_id, frame.pose_c2w if frame.is_anchor else None, sequential_edge)
            )
            self._condition.notify_all()

    def publish_provisional_frame(
        self,
        frame: Frame,
        *,
        link: AnchorLink | None = None,
    ) -> None:
        """Publish one causal tracking record before its PGO finalization."""
        self.check_error()

        with self._condition:
            if self._closed:
                raise RuntimeError("tracking input is closed")

            frame_id = int(frame.frame_id)
            if frame_id in self._provisional_frames or (
                self._provisional_frames
                and frame_id <= next(reversed(self._provisional_frames))
            ):
                raise ValueError("provisional physical frames must be unique and causal")

            if frame.is_anchor:
                if link is not None:
                    raise ValueError("provisional anchor cannot carry an owner link")
            elif (
                link is None
                or int(link.frame_id) != frame_id
                or int(link.anchor_id) not in self._provisional_frames
                or not self._provisional_frames[int(link.anchor_id)].is_anchor
            ):
                raise ValueError("provisional non-anchor must link to a causal anchor")

            self._provisional_frames[frame_id] = frame
            self._provisional_revisions[frame_id] = 0
            self._publish_frame_state_locked(frame, link)

    def revise_provisional_frames(self, updates: dict[int, Frame]) -> None:
        """Atomically replace still-provisional tracking records in place."""
        self.check_error()

        with self._condition:
            if self._closed:
                raise RuntimeError("tracking input is closed")

            normalized = {int(frame_id): frame for frame_id, frame in updates.items()}
            for frame_id, frame in normalized.items():
                if frame_id not in self._provisional_frames:
                    raise ValueError("provisional revision references an absent frame")
                if frame_id in self._frames:
                    raise ValueError("finalized tracking frame cannot be revised")
                if int(frame.frame_id) != frame_id:
                    raise ValueError("provisional revision frame identity differs")

            self._provisional_frames.update(normalized)
            for frame_id in normalized:
                revision = self._provisional_revisions[frame_id] + 1
                self._provisional_revisions[frame_id] = revision
            if normalized:
                self._publish_anchor_revision_locked(normalized)

    def append_lc(self, observation: LCFrameObservation):
        self.check_error()

        if self.gpu_admission is not None:
            self.gpu_admission.reserve_lc()

        try:
            with self._condition:
                if self._closed or observation.accepted_ordinal <= self._last_lc_ordinal:
                    raise ValueError("LC input must be open and causally ordered")

                self._last_lc_ordinal = observation.accepted_ordinal
                self._pending_lc.append(observation)
                self._condition.notify_all()
        except BaseException:
            if self.gpu_admission is not None:
                self.gpu_admission.cancel_lc()
            raise

    def _lc_main(self):
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(
                        lambda: self._fatal is not None
                        or (
                            self._pending_lc
                            and self._pending_lc[0].frame_id in self._observations
                        )
                        or self._closed
                    )
                    self.check_error()
                    if not self._pending_lc:
                        if self._closed:
                            break
                        continue

                    observation = self._pending_lc.popleft()
                    if observation.frame_id not in self._observations:
                        raise RuntimeError("LC observation has no finalized LMap anchor at EOS")

                    # Immutable arrays remain shared; dictionary is a stable view for this query.
                    observations = MappingProxyType(dict(self._observations))
                    self.lc_inflight = dict(
                        frame_id=observation.frame_id,
                        ordinal=observation.accepted_ordinal,
                    )

                if self.gpu_admission is not None:
                    self.gpu_admission.begin_lc()

                try:
                    built = tuple(self._lc_consumer(observation, observations))
                    end = time.perf_counter()

                    with self._condition:
                        # Fatal shutdown seals accepted records; late GPU work is aborted.
                        self.check_error()
                        for loop in built:
                            if not isinstance(loop, DirectPgoLoop):
                                raise ValueError(
                                    "async LC must produce direct immutable PGO measurements"
                                )
                            if loop.edge.owner in self._candidate_loops:
                                raise ValueError('Duplicate immutable loop candidate')

                            self._candidate_loops[loop.edge.owner] = loop.edge
                            self._loop_detection_revision += 1
                            self._loop_detection_revisions[loop.edge.owner] = (
                                self._loop_detection_revision
                            )
                            if self.visualization_state_observer is not None:
                                self._enqueue_visualization_state_locked(
                                    VisualizationLoopDetection(
                                        self._loop_detection_revision,
                                        loop.edge.owner,
                                        loop.edge.first_frame_id,
                                        loop.edge.second_frame_id,
                                    )
                                )

                            record = {**loop.to_json_dict(), 'ready': end}
                            record['detection_revision'] = self._loop_detection_revision
                            edge = loop.edge
                            record['edge'] = dict(
                                first=edge.first_frame_id,
                                second=edge.second_frame_id,
                                owner=edge.owner,
                                **{'class': edge.edge_class},
                                measurement=edge.measurement.matrix().tolist(),
                                sigmas=edge.sigmas_gtsam_order.tolist(),
                                source_identity=edge.source_identity,
                            )
                            self.loop_records.append(record)

                        self.lc_count += 1
                        self.lc_inflight = None
                        self._condition.notify_all()
                finally:
                    if self.gpu_admission is not None:
                        self.gpu_admission.end_lc()
        except BaseException as exc:
            self._fail(exc)
        finally:
            with self._condition:
                self._lc_done = True
                self._condition.notify_all()

    def _selector_receive(self):
        while not self._selector_connection.poll(.1):
            self.check_error()
            if not self._selector_process.is_alive():
                raise RuntimeError('GNC selector process exited unexpectedly')

        result = self._selector_connection.recv()
        if 'error' in result:
            raise RuntimeError(result['error'])
        return result

    def _selector_main(self):
        last_population, request_id = None, 0
        last_final = False
        try:
            self._selector_receive()
            while True:
                with self._condition:
                    self.check_error()
                    population = (len(self._observations), len(self._candidate_loops))
                    eos = self._closed and self._lc_done
                    if eos and (
                        not population[1]
                        or (population == last_population and last_final)
                    ):
                        break

                    force_final = eos and not last_final
                    if not force_final and not selection_due(population, last_population, eos=eos):
                        self._condition.wait(.1)
                        continue

                    # Copy references only under the handoff lock; arrays/IPC stay outside.
                    observations = tuple(self._observations.values())
                    sequential = tuple(self._sequential)
                    candidates = tuple(self._candidate_loops.values())
                    captured_detection_revision = max(
                        (
                            self._loop_detection_revisions[edge.owner]
                            for edge in candidates
                        ),
                        default=0,
                    )
                    captured = time.perf_counter()
                    trigger = (
                        'final' if eos
                        else 'new_loops' if (
                            last_population is None
                            or population[1] != last_population[1]
                        )
                        else 'sequential'
                    )

                request_id += 1
                request = SelectionRequest(
                    request_id,
                    tuple(f.frame_id for f in observations),
                    np.stack([f.pose_c2w for f in observations]),
                    sequential,
                    candidates,
                    is_final=bool(eos),
                    detection_revision=captured_detection_revision,
                )

                last_started = time.perf_counter()
                with self._condition:
                    self.check_error()
                    self.selection_inflight = dict(
                        request_id=request_id,
                        started=last_started,
                        anchor_ids=list(request.anchor_ids),
                        owners=[e.owner for e in candidates],
                        is_final=request.is_final,
                    )

                self._selector_connection.send(request)
                result = self._selector_receive()
                selection_delta(request, result, ())
                if result.get('is_final') != request.is_final:
                    raise ValueError('RISAM final control identity mismatch')

                completed = time.perf_counter()
                with self._condition:
                    self.check_error()
                    self.selection_records.append({
                        **result,
                        'started': last_started,
                        'completed': completed,
                        'population': population,
                        'captured': captured,
                        'trigger': trigger,
                    })
                    self._pending_decisions.append((request, result))
                    self.selection_inflight = None
                    last_population = population
                    last_final = request.is_final
                    self._condition.notify_all()

            self._selector_connection.send(None)
        except BaseException as exc:
            self._fail(exc)
        finally:
            with self._condition:
                self._selector_done = True
                self._condition.notify_all()

    def _pgo_main(self):
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(
                        lambda: self._fatal is not None
                        or self._pending_frames
                        or self._pending_decisions
                        or (self._lc_done and self._selector_done)
                    )
                    self.check_error()
                    frames = self._pending_frames
                    self._pending_frames = deque()
                    decisions = self._pending_decisions
                    self._pending_decisions = deque()
                    finished = self._lc_done and self._selector_done and not frames and not decisions

                if finished:
                    self._connection.send({"kind": "stop"})
                    graph = self._receive()
                    with self._condition:
                        self.check_error()
                        self.final_graph = graph
                    break

                # Finite ready prefix: incoming tracking never extends this batch.
                self._connection.send({
                    "kind": "batch",
                    "frames": list(frames),
                    "decisions": list(decisions),
                })
                result = self._receive()
                record = result.pop("record")
                for name in ("anchor_poses_c2w", "anchor_scales"):
                    result[name].setflags(write=False)

                snapshot = TrajectorySnapshot(**result)

                with self._condition:
                    self.check_error()
                    with self._output_lock:
                        self._latest = snapshot
                        record['snapshot_ready_at'] = time.perf_counter()
                    self.batch_records.append(record)
                    self.processed_frames += len(frames)
                    self._publish_pgo_state_locked(snapshot)

                if self.selection_consumer is not None:
                    for applied in record.get('selection_events', ()):
                        self.selection_consumer(applied['request_id'], applied['active'])
        except BaseException as exc:
            self._fail(exc)

    @property
    def latest_output(self):
        with self._output_lock:
            return self._latest

    @property
    def frames(self):
        return MappingProxyType(self._frames)

    @property
    def provisional_frames(self):
        return MappingProxyType(self._provisional_frames)

    @property
    def provisional_revisions(self):
        return MappingProxyType(self._provisional_revisions)

    def drain(self, timeout=None):
        started = time.perf_counter()
        deadline = None if timeout is None else started + timeout

        with self._condition:
            self._closed = True
            self._condition.notify_all()

        try:
            for thread in (self._lc_thread, self._selector_thread, self._pgo_thread):
                remaining = None if deadline is None else max(0, deadline - time.perf_counter())
                thread.join(remaining)
                if thread.is_alive():
                    raise TimeoutError(f"{thread.name} did not drain")
                self.check_error()

            if self._pose_state_thread is not None:
                if not self._wait_pose_state_delivery(deadline):
                    detail = "; ".join(self.visualization_state_observer_errors)
                    raise RuntimeError(
                        "visualization-state delivery did not complete"
                        + (f": {detail}" if detail else "")
                    )

                with self._condition:
                    self._pose_state_dispatch_stop = True
                    self._condition.notify_all()

                remaining = None if deadline is None else max(0, deadline - time.perf_counter())
                self._pose_state_thread.join(remaining)
                if self._pose_state_thread.is_alive():
                    raise TimeoutError(f"{self._pose_state_thread.name} did not drain")

            self._process.join(None if deadline is None else max(0, deadline - time.perf_counter()))
            if self._process.is_alive():
                raise TimeoutError("PGO process did not stop")

            remaining = None if deadline is None else max(0, deadline-time.perf_counter())
            self._selector_process.join(remaining)
            if self._selector_process.is_alive():
                raise TimeoutError('selector process did not stop')

            self.check_error()
            return self.latest_output
        except BaseException as exc:
            self._abort_workers(exc)
            raise
        finally:
            self.drain_seconds = time.perf_counter() - started
            self._close_connections()
