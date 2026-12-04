"""Online Dense query scheduling, inference and authoritative EOS membership."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import queue
import threading
import time
import traceback

import numpy as np
import torch

from map2slam.optimization.dense.observations import CompletedDenseState
from map2slam.optimization.dense.inference import DensePredictor


def return_to_start_neighborhood(count, centers, length):
    """Play the late arrival into the early departure across the verified pair."""
    early, late = sorted(centers)
    half = length // 2

    if late - half + 1 < 0 or early + half > count:
        return None

    return tuple(range(late - half + 1, late + 1)) + tuple(range(early, early + half))


class DenseQueries:
    """Create causal query jobs and filter their final membership after EOS.

    OnlineDense separately uses applied selection revisions to prioritize
    pending jobs online. Here active() applies the final authoritative owners
    to the scheduled sequential and candidate-loop query population.
    """

    def __init__(self, length=24, stride=18):
        if not 1 <= stride < length or length % 2:
            raise ValueError('require even length and 1 <= stride < length')

        self.length = length
        self.stride = stride
        self.ids, self.poses, self.lookup = [], [], {}
        self.loops, self.resolved, self.unavailable = {}, set(), {}
        self.jobs, self.by_identity = [], {}
        self.next_start = 0
        self.closed = False

    def add_anchor(self, frame_id, pose):
        if self.closed or frame_id in self.lookup:
            raise ValueError('anchor identities must be unique and arrive before EOS')

        pose = np.array(pose, dtype=np.float64, copy=True)

        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError('invalid causal anchor pose')

        self.lookup[frame_id] = len(self.ids)
        self.ids.append(int(frame_id))
        self.poses.append(pose)

    def add_loop(self, owner, endpoints):
        endpoints = tuple(map(int, endpoints))

        if self.closed or len(endpoints) != 2 or endpoints[0] == endpoints[1]:
            raise ValueError('invalid loop endpoints/lifecycle')

        if owner in self.loops and self.loops[owner] != endpoints:
            raise ValueError('loop owner changed endpoints')

        self.loops[owner] = endpoints

    def _job(self, indices, *, sequential=False, owner=None):
        identity = tuple(self.ids[i] for i in indices)
        if identity in self.by_identity:
            job = self.by_identity[identity]
            job['sequential'] |= sequential
            if owner is not None and owner not in job['owners']:
                job['owners'].append(owner)
            return

        job = dict(
            index=len(self.jobs),
            frame_ids=list(identity),
            sequential=sequential,
            owners=[] if owner is None else [owner],
        )

        self.by_identity[identity] = job
        self.jobs.append(job)

    def ready(self, *, eos=False):
        if self.closed:
            raise ValueError('scheduler already drained')

        before = len(self.jobs)
        count = len(self.ids)

        while self.next_start + self.length <= count:
            self._job(
                range(self.next_start, self.next_start + self.length),
                sequential=True,
            )
            self.next_start += self.stride

        if eos and count:
            self._job(range(max(0, count - self.length), count), sequential=True)

        for owner, endpoints in self.loops.items():
            if owner in self.resolved:
                continue

            if not all(i in self.lookup for i in endpoints):
                if eos:
                    raise ValueError(f'loop endpoints are not anchors: {owner}')
                continue

            centers = tuple(self.lookup[i] for i in endpoints)
            early, late = sorted(centers)
            earliest = max(late + 1, early + self.length // 2)
            selected = (
                return_to_start_neighborhood(earliest, centers, self.length)
                if earliest <= count
                else None
            )

            if selected is None:
                if eos:
                    self.unavailable[owner] = (
                        'insufficient anchors for return-to-start loop clips'
                    )
                    self.resolved.add(owner)
                continue

            self._job(selected, owner=owner)
            self.resolved.add(owner)

        self.closed = eos

        return self.jobs[before:]

    def active(self, final_owners):
        if not self.closed:
            raise ValueError('final membership requires EOS')

        final_owners = set(final_owners)
        missing = final_owners - set(self.loops)
        unavailable = final_owners & set(self.unavailable)

        if missing or unavailable:
            raise ValueError(
                f'final loop observations incomplete: {sorted(missing | unavailable)}'
            )

        return [
            job
            for job in self.jobs
            if job['sequential'] or final_owners.intersection(job['owners'])
        ]


class OnlineDense:
    """Own event scheduling, model inference and resident query observations.

    Tracking submits events to the event-consumer thread; a separate inference
    thread drains ready jobs on the backend GPU, using shared admission when set.
    EOS drains inference before the authoritative final loop population selects
    active query jobs. Solver kernels are compiled on first use in the
    post-tracking solve, so their preparation cannot interrupt tracking.
    """

    def __init__(
        self,
        length=24,
        stride=18,
        *,
        device=None,
        predictor_factory=None,
        before_capture=None,
    ):
        self.scheduler = DenseQueries(length, stride)
        self.device = device
        self.predictor_factory = predictor_factory
        self.checkpoint_path = None
        self.before_capture = before_capture
        self.gpu_admission = None

        self.queue = queue.Queue()
        self._ready_condition = threading.Condition()
        self._ready_jobs = []
        self._inference_worker = None
        self._eos_seen = False
        self._abort_requested = False

        self._selection_revision = 0
        self._active_loop_owners = set()
        self.error = None
        self.accepting = True

        self.frames = []
        self._frame_ids = set()
        self.resident_inputs = {}
        self.seed_observation = None
        self.seed_done = False
        self.worker = None

        self.prepared_queries = {}

        self.predictor = None
        self.shared_model = None
        self.timing_ledger = None

        self.model_load_seconds = 0.
        self.startup_seconds = 0.

        self.completed_state = None
        self.array_storage = None

    def start(self, store, cfg, default_device):
        startup_started = time.perf_counter()
        self.store = store
        self.array_storage = getattr(store, 'array_storage', None)
        self.cfg = cfg
        self.device = torch.device(self.device or default_device)

        if self.before_capture is not None:
            self.before_capture()

        model_started = time.perf_counter()
        device_context = (
            torch.cuda.device(self.device)
            if self.device.type == 'cuda'
            else nullcontext()
        )
        with device_context, self._gpu_lease():
            self.predictor = self._model()
            if self.device.type == 'cuda' and self.gpu_admission is None:
                torch.cuda.synchronize(self.device)

        self.model_load_seconds = time.perf_counter() - model_started
        self.startup_seconds = time.perf_counter() - startup_started

        self.worker = threading.Thread(
            target=self._run,
            name='prefix-inference',
            daemon=True,
        )
        self.worker.start()

    def _submit(self, event):
        with self._ready_condition:
            if self.error is not None:
                raise RuntimeError('prefix inference failed') from self.error
            if not self.accepting:
                raise RuntimeError('prefix consumer is closed')

            self.queue.put_nowait(event)

    def frame(self, frame_id, image, *, retain=True):
        if retain and image.device.type != 'cpu':
            raise ValueError('retain the dataset CPU tensor before device transfer')

        retained = image.detach().clone() if retain else None

        self._submit(('frame', int(frame_id), retained))

    def anchor(self, frame_id, pose):
        self._submit(('anchor', int(frame_id), np.array(pose, copy=True)))

    def loop(self, owner, endpoints):
        self._submit(('loop', str(owner), tuple(endpoints)))

    def selection_applied(self, revision, active_owners):
        """Update priority only after the PGO owner applies a decision."""
        with self._ready_condition:
            if revision <= self._selection_revision:
                raise ValueError('applied selection revisions must increase')

            self._selection_revision = int(revision)
            self._active_loop_owners = set(active_owners)
            self._ready_condition.notify_all()

    def _load_frame(self, frame_id):
        item = self.resident_inputs[frame_id]

        if item['frame_id'] != frame_id:
            raise ValueError('retained input identity changed')

        if 'tokens' not in item:
            item['tokens'] = self.store.borrow_tokens(frame_id)

        if self.array_storage is not None:
            self.array_storage.prefetch(item['tokens'])
            self.array_storage.prefetch(item['image'])

        return item

    def _save_frame(self, frame_id, image):
        if frame_id in self._frame_ids:
            raise ValueError('physical input submitted twice')

        self._frame_ids.add(frame_id)
        self.frames.append(frame_id)
        if image is None:
            return

        if self.array_storage is not None:
            image = self.array_storage.copy_tensor(image)
        item = dict(frame_id=frame_id, image=image)
        self.resident_inputs[frame_id] = item

        # The first seven tokens become available with the eighth-frame seed.
        if len(self.frames) >= 8:
            self._load_frame(frame_id)

    def _model(self):
        if self.predictor_factory is not None:
            return self.predictor_factory(self._load_frame)

        model = self.shared_model
        self.shared_model = None

        if model is None:
            from map2slam.inference.lingbot import build_bidirectional_model

            model = build_bidirectional_model(
                self.cfg,
                self.device,
                view_count=self.scheduler.length,
                checkpoint_path=self.checkpoint_path,
            )

        return DensePredictor(
            model,
            self._load_frame,
            device=self.device,
            timing_ledger=self.timing_ledger,
        )

    @contextmanager
    def _gpu_lease(self):
        admission = self.gpu_admission
        if admission is not None:
            admission.begin_dense()

        try:
            yield
        finally:
            if admission is not None:
                try:
                    if self.device.type == 'cuda' and admission.gpu_stages is None:
                        torch.cuda.synchronize(self.device)
                finally:
                    admission.end_dense()

    def _infer(self, job, prediction, *, seed=False):
        from map2slam.optimization.dense.observations import immutable_query_observation

        with self._ready_condition:
            job['status'] = 'running'

        observation = immutable_query_observation(
            prediction,
            tuple(job['frame_ids']),
            freeze_prediction=not seed,
        )

        if self.array_storage is not None:
            observation = {
                key: self.array_storage.copy(value)
                if isinstance(value, np.ndarray) else value
                for key, value in observation.items()
            }

        if seed:
            self.seed_observation = observation
        else:
            self.prepared_queries[job['index']] = observation

        with self._ready_condition:
            job['status'] = 'complete'

    def _tier(self, job, seed):
        if seed:
            return 'seed'
        if job['sequential']:
            return 'sequential'
        if self._active_loop_owners.intersection(job['owners']):
            return 'active_loop'
        return 'other_loop'

    def _next_ready(self):
        tiers = ('seed', 'sequential', 'active_loop', 'other_loop')

        def rank(entry):
            job, seed = entry
            return tiers.index(self._tier(job, seed)), job.get('index', -1)

        position = min(
            range(len(self._ready_jobs)),
            key=lambda index: rank(self._ready_jobs[index]),
        )

        return self._ready_jobs.pop(position)

    def _inference_main(self):
        try:
            if self.device.type == 'cuda':
                torch.cuda.set_device(self.device)

            while True:
                with self._ready_condition:
                    self._ready_condition.wait_for(
                        lambda: self._ready_jobs or self._eos_seen or self._abort_requested
                    )
                    if self._abort_requested:
                        return
                    if not self._ready_jobs:
                        return

                # Select after admission so new LC or sequential jobs can change
                # the next query's priority while the GPU is busy.
                admission_started = time.perf_counter()
                with self._gpu_lease():
                    admission_acquired = time.perf_counter()
                    with self._ready_condition:
                        if self._abort_requested:
                            return
                        if not self._ready_jobs:
                            continue

                        job, seed = self._next_ready()

                    ledger = self.timing_ledger
                    scope = (
                        ledger.scope(
                            component='prefix',
                            prefix_kind='seed' if seed else 'query',
                            prefix_job_index=job.get('index'),
                            frame_ids=tuple(job['frame_ids']),
                        )
                        if ledger is not None
                        else nullcontext()
                    )
                    with scope:
                        if ledger is not None:
                            ledger.record_interval(
                                'prefix_gpu_admission_wait',
                                admission_started,
                                admission_acquired,
                            )

                        total = (
                            ledger.cpu_span('prefix_query_total')
                            if ledger is not None
                            else nullcontext()
                        )
                        with total:
                            prediction = self.predictor(job['frame_ids'])

                    if (
                        self.device.type == 'cuda'
                        and self.gpu_admission is not None
                        and self.gpu_admission.gpu_stages is not None
                    ):
                        torch.cuda.empty_cache()

                self._infer(job, prediction, seed=seed)

                if seed:
                    self.seed_done = True
        except BaseException as exc:
            self._fail(exc)

    def _fail(self, exc):
        with self._ready_condition:
            if self.error is None:
                self.error = exc
                self.queue.put_nowait(('abort',))
            self.accepting = False
            self._abort_requested = True
            self._ready_condition.notify_all()

        if self.gpu_admission is not None:
            self.gpu_admission.close()

    def _run(self):
        try:
            self._inference_worker = threading.Thread(
                target=self._inference_main,
                name='prefix-gpu',
                daemon=True,
            )
            self._inference_worker.start()

            while True:
                event = self.queue.get()
                with self._ready_condition:
                    if self._abort_requested:
                        break

                kind = event[0]

                if kind == 'frame':
                    _, frame_id, image = event
                    self._save_frame(frame_id, image)
                elif kind == 'anchor':
                    self.scheduler.add_anchor(event[1], event[2])
                elif kind == 'loop':
                    self.scheduler.add_loop(event[1], event[2])
                elif kind != 'eos':
                    raise ValueError(f'unknown prefix event: {kind}')

                with self._ready_condition:
                    if self._abort_requested:
                        break
                    if kind == 'frame' and len(self.frames) == 8:
                        self._ready_jobs.append((dict(frame_ids=self.frames[:8]), True))

                    # ready() can update the owners of an already queued job.
                    jobs = self.scheduler.ready(eos=kind == 'eos')
                    self._ready_jobs.extend((job, False) for job in jobs)
                    self._eos_seen = kind == 'eos'
                    self._ready_condition.notify_all()

                if kind == 'eos':
                    self._inference_worker.join()

                    if self._abort_requested:
                        return

                    for frame_id, item in self.resident_inputs.items():
                        if 'tokens' not in item:
                            self._load_frame(frame_id)

                    if not self.seed_done:
                        raise ValueError('EOS requires the eight-frame camera seed')

                    active = self.scheduler.active(event[1])

                    # Loop withdrawals are reversible. Release only after
                    # EOS freezes the final authoritative owner population.
                    self.prepared_queries = {
                        job['index']: self.prepared_queries[job['index']]
                        for job in active
                    }

                    self.completed_state = CompletedDenseState(
                        frame_ids=tuple(self.frames),
                        anchor_ids=tuple(self.scheduler.ids),
                        jobs=tuple(self.scheduler.jobs),
                        active_query_indices=tuple(job['index'] for job in active),
                        final_loop_owners=tuple(event[1]),
                        prepared_queries=self.prepared_queries,
                        seed_observation=self.seed_observation,
                    )
                    return
        except BaseException as exc:
            self._fail(exc)
        finally:
            if self._inference_worker is not None and self._inference_worker.is_alive():
                self._inference_worker.join()

    def _release_inputs(self):
        self.predictor = None
        self.resident_inputs.clear()
        self.store = None
        self.array_storage = None
        self.seed_observation = None
        self.prepared_queries = {}
        self._ready_jobs.clear()
        while True:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break

        if self.error is not None and self.error.__traceback__ is not None:
            traceback.clear_frames(self.error.__traceback__)

    def finish(self, final_owners):
        joined = False
        try:
            with self._ready_condition:
                if self.error is None:
                    self._submit(('eos', tuple(final_owners)))
                self.accepting = False

            self.worker.join()
            joined = True
            if self.error is not None:
                raise RuntimeError('prefix inference failed') from self.error
            if self.completed_state is None:
                raise RuntimeError('prefix EOS did not produce a completed state')

            return self.completed_state
        finally:
            if joined:
                self._release_inputs()
            else:
                self.abort()

    def abort(self):
        with self._ready_condition:
            self.accepting = False
            self._abort_requested = True
            self.queue.put_nowait(('abort',))
            self._ready_condition.notify_all()

        if self.gpu_admission is not None:
            self.gpu_admission.close()

        if self.worker is not None and self.worker.is_alive():
            self.worker.join()

        self._release_inputs()


def build_dense_backend(cfg, *, device) -> OnlineDense | None:
    """Build the online Dense consumer reachable from the public entry."""
    estimator = cfg.dense_refinement

    if not estimator.enabled:
        return None

    return OnlineDense(
        estimator.segments.length_keyframes,
        estimator.segments.stride_keyframes,
        device=str(device),
    )


def dense_solve_kwargs(cfg, dense_backend: OnlineDense) -> dict:
    """Translate the validated estimator identity into dense-solver wiring."""
    estimator = cfg.dense_refinement
    optimization = estimator.optimization

    return {
        "device": str(dense_backend.device),
        "iterations": optimization.lm_max_attempts,
        "batch_size": optimization.anchor_batch_size,
        "max_log_depth_step": optimization.max_log_depth_step,
        "relative_range_sigma": optimization.relative_range_sigma,
        "huber_delta": optimization.huber_delta,
        "min_confidence": optimization.min_confidence,
        "fixed_window_sim3": estimator.segments.alignment == "fixed",
    }
