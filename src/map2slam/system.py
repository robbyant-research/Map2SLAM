"""Map2SLAM component assembly and complete execution lifecycle."""

from __future__ import annotations

from contextlib import closing, nullcontext
from dataclasses import replace
import gc
from itertools import islice
from pathlib import Path
import tempfile
import time
import numpy as np
import torch

from map2slam.config import validate_default_config, validate_runtime_preflight
from map2slam.datasets.reference import build_reference_result
from map2slam.io.run import (
    RunSummary,
    publish_results,
    validate_output_directory,
    _publish_recording_stage,
    _move_canonical_results,
)
from map2slam.inference.checkpoint import resolve_checkpoint_path
from map2slam.inference.lingbot import build_tracking_model, build_bidirectional_model
from map2slam.inference.retrieval_head import RetrievalInputCapture, load_lingbot_salad_head
from map2slam.loop_closure.detector import (
    ConfirmedLCPool,
    EstimatorStage3Runner,
    PerKfLoopConfig,
    PerKfLoopPipeline,
)
from map2slam.loop_closure.geometry import build_direct_pgo_loop
from map2slam.loop_closure.retrieval import MatureSaladRetrieval
from map2slam.loop_closure.verification import TwoFrameMiniWindowEstimator
from map2slam.optimization.dense.refiner import build_dense_backend, dense_solve_kwargs
from map2slam.optimization.dense.observations import collect_anchor_depth_observations
from map2slam.optimization.dense.solver import solve_dense
from map2slam.optimization.trajectory import (
    complete_trajectory,
    _keyframe_rgb,
    _online_keyframes,
)
from map2slam.profiling.collector import RuntimeTimingLedger
from map2slam.runtime.devices import (
    BackendGpuAdmission,
    SerializedGpuStages,
    resolve_devices,
    _prepare_cuda_runtime,
)
from map2slam.runtime.dispatch import AsyncTrajectoryBackend
from map2slam.runtime.recording import VisualizationRecorder, _log_recording_telemetry
from map2slam.scene.features import FeatureStore
from map2slam.scene.array_storage import FileArrayStorage
from map2slam.scene.frame import LCFrameStore
from map2slam.scene.trajectory import KeyframeResult, OnlineTrajectoryResult
from map2slam.tracking.tracker import OnlineFrontendAdapter
from map2slam.tracking.window import TRACKING_WINDOW_LAYOUT as LAYOUT, WindowProducer


def _empty_cuda_cache(*devices):
    if torch.cuda.is_available():
        for gpu in dict.fromkeys(torch.device(device) for device in devices):
            if gpu.type == "cuda":
                with torch.cuda.device(gpu):
                    torch.cuda.empty_cache()


class System:
    """Assemble components and own run, recording, profiling and publication."""

    gpu_stages: SerializedGpuStages | None = None

    def __init__(self, cfg, dataset, output):
        self.cfg = cfg
        self.dataset = dataset
        self.output = Path(output)
        self.root = self.output

    def run(self, *, config_path, mode="run"):
        """Keep optional file backing alive through all consumers and publication."""
        self.array_storage = None
        if self.cfg.runtime.storage_mode == "memory":
            return self._run(config_path=config_path, mode=mode)

        directory = self.cfg.runtime.cache_dir or self.output.parent
        with FileArrayStorage(directory) as storage:
            self.array_storage = storage
            try:
                return self._run(config_path=config_path, mode=mode)
            finally:
                self.array_storage = None

    def _run(self, *, config_path, mode="run"):
        """Compute final results; record/profile publish only after evidence is audited."""
        cfg = self.cfg
        root = self.output

        invocation_started = time.perf_counter()
        if mode not in ("run", "record", "profile"):
            raise ValueError("Run mode must be run, record or profile")

        root = validate_output_directory(root)
        computation = {
            "config_path": config_path,
            "mode": mode,
            "invocation_started": invocation_started,
        }

        if mode == "run":
            config, trajectory, keyframes, summary, reference = self._compute(
                root,
                **computation,
            )

            publish_results(
                root,
                config,
                trajectory,
                keyframes,
                summary,
                reference=reference,
            )
            return root / "trajectory.csv"

        root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=f".{root.name}-",
            dir=root.parent,
        ) as temporary:
            # Keep the outer directory private while the publishable child uses
            # the same umask-derived permissions as an ordinary run directory.
            stage = Path(temporary) / "run"
            if mode == "record":
                from map2slam.io.recording.storage import audit_recording, read_recording

                config, trajectory, keyframes, summary, reference = self._compute(
                    stage,
                    recording_path=stage / "recording",
                    **computation,
                )

                recording = read_recording(stage / "recording", lazy=True)
                audit_recording(recording, trajectory, keyframes)
            else:
                from map2slam.io.profile import validate_profile_evidence
                from map2slam.profiling.collector import GpuMonitor

                monitor_devices = tuple(dict.fromkeys(resolve_devices(cfg)))
                monitor = GpuMonitor(
                    stage / "profile" / "gpu.jsonl",
                    monitor_devices,
                    started_s=invocation_started,
                )

                monitor.start()

                try:
                    config, trajectory, keyframes, summary, reference = self._compute(
                        stage,
                        **computation,
                    )
                finally:
                    monitor.stop()

                validate_profile_evidence(stage, monitor.physical_indices)

            canonical = stage / "canonical"

            publish_results(
                canonical,
                config,
                trajectory,
                keyframes,
                summary,
                reference=reference,
            )

            _move_canonical_results(canonical, stage)

            _publish_recording_stage(stage, root)

        return root / "trajectory.csv"

    def _compute(
        self,
        root,
        *,
        config_path,
        mode,
        invocation_started,
        recording_path=None,
        timing_ledger: RuntimeTimingLedger | None = None,
    ):
        """Use one numerical path; only profile mode owns a timing ledger."""
        cfg = self.cfg
        dataset = self.dataset
        self.root = Path(root)

        timing = None
        if mode == "profile":
            timing = (
                timing_ledger
                if timing_ledger is not None
                else RuntimeTimingLedger(started_s=invocation_started)
            )

        validate_runtime_preflight(
            config_path=config_path,
            model_weight=cfg.model.checkpoint_path,
            retrieval_weight=(
                cfg.online_correction.retrieval.checkpoint_path
                if cfg.online_correction.enabled else None
            ),
        )

        _device, loop_device = _prepare_cuda_runtime(cfg)

        dense_backend = build_dense_backend(cfg, device=loop_device)

        if timing is not None:
            timing.record_interval(
                "runtime_prepare_wall", invocation_started, time.perf_counter()
            )

        visualization = VisualizationRecorder(
            cfg.visualization,
            recording_path=recording_path,
        )

        try:
            online = self._run_online(
                dense_backend=dense_backend,
                visualization=visualization,
                input_prefetch_frames=cfg.runtime.input_prefetch_frames,
                input_workers=cfg.runtime.input_workers,
                timing_ledger=timing,
            )

            if dense_backend is not None:
                preparation_span = (
                    timing.cpu_span("dense_prepare_wall")
                    if timing is not None else nullcontext()
                )
                with preparation_span:
                    gc.collect()
                    _empty_cuda_cache(_device, loop_device)

                dense_span = (
                    timing.cpu_span("dense_anchor_solve_wall")
                    if timing is not None else nullcontext()
                )
                with dense_span:
                    dense = solve_dense(
                        online,
                        progress_callback=(
                            visualization.publish_dense_progress
                            if visualization.enabled else None
                        ),
                        **dense_solve_kwargs(cfg, dense_backend),
                    )

                if timing is not None:
                    timing.resolve_cuda(wait=True)

                if dense.anchor_ids != online.anchor_ids or not np.array_equal(
                    online.anchor_observations["anchor_ids"], dense.anchor_ids
                ):
                    raise ValueError("Final keyframes differ from the online RGB owners")

                keyframes = KeyframeResult(
                    frame_ids=np.asarray(dense.anchor_ids, dtype=np.int64),
                    sim3=dense.sim3,
                    intrinsics=dense.intrinsics,
                    rgb=_keyframe_rgb(online.anchor_observations["rgb"], dense.depth),
                    depth=dense.depth,
                    confidence=dense.confidence,
                )
            else:
                dense = None
                keyframes = _online_keyframes(online)

            trajectory = complete_trajectory(online, dense)
            trajectory.validate()
            keyframes.validate()

            if visualization.enabled:
                if dense_backend is not None:
                    visualization.publish_dense_progress(100)
                visualization.publish_phase("complete")

            reference = build_reference_result(cfg, dataset, trajectory)

            tracking_seconds = online.summary["tracking_seconds"]
            summary = RunSummary(
                raw_frames=len(trajectory.frame_ids),
                anchors=len(keyframes.frame_ids),
                tracking_seconds=tracking_seconds,
                tracking_fps=len(trajectory.frame_ids) / tracking_seconds,
                elapsed_seconds=time.perf_counter() - invocation_started,
                mode=mode,
            )

            if timing is not None:
                timing.write(root)
        except BaseException as exc:
            visualization.close(
                reason="error",
                detail=f"{type(exc).__name__}: {exc}",
            )
            raise

        visualization.close(
            reason="completed",
            detail="canonical runtime completed",
        )

        if visualization.enabled:
            visualization.require_completed()
            _log_recording_telemetry(visualization)

        return (
            cfg.model_dump(mode="json"),
            trajectory,
            keyframes,
            summary,
            reference,
        )

    def _prepare(self):
        self.root = Path(self.root)
        if self.input_prefetch_frames < 0:
            raise ValueError('input prefetch capacity must be non-negative')

        validate_default_config(self.cfg)

        self.device, self.loop_device = resolve_devices(self.cfg)
        if self.device == self.loop_device:
            self.gpu_stages = SerializedGpuStages(lambda: torch.cuda.synchronize(self.device))
        else:
            self.gpu_stages = None

        limit = self.cfg.runtime.max_frames
        if getattr(self.dataset, "frame_count_is_estimate", False):
            self.maximum_raw_frames = limit
        else:
            self.maximum_raw_frames = min(
                len(self.dataset),
                len(self.dataset) if limit is None else limit,
            )

        if (
            self.maximum_raw_frames is not None
            and self.maximum_raw_frames < LAYOUT.scale_frames
        ):
            raise ValueError(
                f"Tracking initialization requires at least {LAYOUT.scale_frames} raw input frames"
            )

        # Validate both bindings before allocating models or result files.
        from map2slam.optimization.loop_selection import RisamSelector
        from map2slam.optimization.bindings import require_gtsam_bindings
        from map2slam.optimization.loop_selection import build_gnc_config, keep_all_selector

        _gtsam, _native, binding_identity = require_gtsam_bindings()

        self.loops_enabled = self.cfg.online_correction.enabled
        selector = (
            RisamSelector()
            if self.loops_enabled and self.cfg.online_correction.ipgo.gnc_tls
            else keep_all_selector
        )

        self.ipgo = self.cfg.online_correction.ipgo
        retrieval = self.cfg.online_correction.retrieval
        geometry = self.cfg.online_correction.pairwise_geometry
        factor_sigmas = np.full(7, self.ipgo.factor_sigma)
        if self.loops_enabled and self.ipgo.gnc_tls:
            gnc_config = build_gnc_config(self.ipgo)
            gnc_config.update(
                engine='risam',
                binding='gtsam._map2slam_risam',
                native_revision=binding_identity['source_revision'],
            )
        else:
            gnc_config = {"engine": "keep-all"}

        self.timing = self.timing_ledger
        self.throughput_profiler = self.timing

        checkpoint = resolve_checkpoint_path(self.cfg.model.checkpoint_path)

        # Delayed loop closure and dense refinement retain all accepted features.
        self.feature_store = FeatureStore(
            queue_capacity=16,
            profiler=self.throughput_profiler,
            array_storage=getattr(self, "array_storage", None),
        )

        self.head = None
        self.loop_model = None
        if self.loops_enabled:
            self.head, _head_metadata = load_lingbot_salad_head(
                retrieval.checkpoint_path, device=self.loop_device
            )

        self.model = build_tracking_model(
            self.cfg,
            self.device,
            checkpoint_path=checkpoint,
            window_layout=LAYOUT,
        )

        if self.loops_enabled:
            self.loop_model = build_bidirectional_model(
                self.cfg,
                self.loop_device,
                view_count=2,
                checkpoint_path=checkpoint,
            )

        self.producer = WindowProducer(
            model=self.model,
            device=self.device,
            autocast_dtype=torch.bfloat16,
            use_cuda_graph=self.cfg.tracking.acceleration.cuda_graph,
            lingbot_salad_head=RetrievalInputCapture() if self.loops_enabled else None,
            feature_store=self.feature_store,
            owns_feature_store=False,
            throughput_profiler=self.throughput_profiler,
            scratch_rollover_layout=LAYOUT,
        )

        self.loop_pipeline = None
        if self.loops_enabled:
            loop_retrieval = MatureSaladRetrieval(
                top_k=retrieval.top_k,
                maturity_lag=retrieval.min_keyframe_gap,
            )
            loop_frame_store = LCFrameStore(
                array_storage=getattr(self, "array_storage", None),
            )
            loop_confirmed_pool = ConfirmedLCPool(
                radius=retrieval.suppression_radius_keyframes,
            )

            loop_estimator = TwoFrameMiniWindowEstimator(
                self.loop_model,
                device=str(self.loop_device),
                relative_depth_error_threshold=geometry.relative_depth_error_threshold,
            )
            loop_stage3_verify = EstimatorStage3Runner(
                loop_estimator,
                device=str(self.loop_device),
                feature_store=self.feature_store,
                verification_threshold=geometry.min_consistency_ratio,
                verification_enabled=geometry.enabled,
            )
            loop_config = PerKfLoopConfig(
                query_interval_slam_kf=retrieval.query_interval_keyframes,
                salad_score_threshold=retrieval.similarity_threshold,
                verification_threshold=geometry.min_consistency_ratio,
                verification_enabled=geometry.enabled,
                pool_enabled=True,
            )

            self.loop_pipeline = PerKfLoopPipeline(
                retrieval=loop_retrieval,
                frame_store=loop_frame_store,
                confirmed_pool=loop_confirmed_pool,
                stage3_verify=loop_stage3_verify,
                config=loop_config,
                timing_ledger=self.throughput_profiler,
            )

        shared_backend = (
            self.loops_enabled
            and self.dense_backend is not None
            and torch.device(self.dense_backend.device or self.loop_device) == self.loop_device
        )
        self.gpu_admission = None
        if self.gpu_stages is not None or shared_backend:
            self.gpu_admission = BackendGpuAdmission(gpu_stages=self.gpu_stages)

        if self.dense_backend is not None:
            self.dense_backend.gpu_admission = self.gpu_admission
            self.dense_backend.checkpoint_path = checkpoint
            self.dense_backend.timing_ledger = self.throughput_profiler
            if shared_backend and self.loop_model is not None:
                self.dense_backend.shared_model = self.loop_model

        self.backend = AsyncTrajectoryBackend(
            self._consume_lc if self.loops_enabled else None,
            gnc_config=gnc_config,
            selector_function=selector,
            huber_delta=self.ipgo.huber_delta,
            gpu_admission=self.gpu_admission,
            selection_consumer=(
                self.dense_backend.selection_applied if self.dense_backend is not None else None
            ),
            visualization_state_observer=(
                self._publish_pose_state if self.visualization.enabled else None
            ),
        )

        self.retained_anchor_images: dict[int, np.ndarray] = {}

        self.adapter = OnlineFrontendAdapter(
            producer=self.producer,
            feature_store=self.feature_store,
            window_layout=LAYOUT,
            trajectory_backend=self.backend,
            gpu_stages=self.gpu_stages,
            initial_anchor_id=0,
            sequential_sigmas_gtsam_order=factor_sigmas,
            sequential_source_identity="async-lmap-sequential",
            diagnostics_callback=(
                self._publish_diagnostics if self.visualization.enabled else None
            ),
            capture_anchor_timestamps=self.visualization.enabled,
            pose_only_nonanchors=True,
            anchor_image_sink=self._retain_anchor_image if not self.loops_enabled else None,
        )

        self.dense_anchor_cursor = 0
        self.anchor_rgb_by_frame: dict[int, np.ndarray] = {}

        self.prefetch = None

    def _cpu_span(self, stage, **metadata):
        return self.timing.cpu_span(stage) if self.timing is not None else nullcontext()

    def _cuda_span(self, stage, *, device):
        return (
            self.timing.cuda_span(stage, device=device)
            if self.timing is not None else nullcontext()
        )

    def _consume_lc(self, raw, observations):
        # LC owns the head and all inference; tracking only captures shared tokens.
        with (
            torch.cuda.device(self.loop_device),
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            if raw.salad_tokens is None:
                raise ValueError("async LC handoff lacks normalized L17 inputs")

            with self._cpu_span(
                "loop_retrieval_descriptor_wall",
                component="loop_retrieval",
                frame_id=int(raw.frame_id),
                accepted_ordinal=int(raw.accepted_ordinal),
            ):
                tokens = torch.from_numpy(
                    np.array(raw.salad_tokens, copy=True)
                ).to(self.loop_device)

                descriptor = (
                    self.head(tokens[None, 1:], tokens[None, 0])
                    .float().cpu().numpy()[0]
                )

            complete = replace(raw, salad_descriptor=descriptor, salad_tokens=None)

            confirmed = self.loop_pipeline.process(complete)

            result = []
            for constraint in confirmed:
                try:
                    result.append(
                        build_direct_pgo_loop(
                            constraint=constraint,
                            observations=observations,
                            factor_sigma=self.ipgo.factor_sigma,
                            huber_delta=self.ipgo.huber_delta,
                        )
                    )
                except ValueError as exc:
                    if str(exc) != "direct-loop endpoint has insufficient depth-ratio support":
                        raise

            torch.cuda.synchronize(self.loop_device)

            for loop in result:
                edge = loop.edge
                if self.dense_backend is not None:
                    self.dense_backend.loop(
                        edge.owner,
                        (edge.first_frame_id, edge.second_frame_id),
                    )

            return result

    def _publish_pose_state(self, state, occurred_at):
        with self._cpu_span(
            "visualization_pose_record_wall",
            component="visualization",
            state_type=type(state).__name__,
            state_revision=int(getattr(state, "state_revision", 0)),
        ):
            return self.visualization.publish_pose_state(state, occurred_at)

    def _publish_diagnostics(
        self,
        frame_id,
        timestamp,
        image,
        depth,
        confidence,
        *,
        retain_rgb=False,
    ):
        with self._cpu_span(
            "visualization_diagnostics_record_wall",
            component="visualization",
            frame_id=int(frame_id),
        ):
            return self.visualization.publish_diagnostics(
                frame_id,
                timestamp,
                image,
                depth,
                confidence,
                retain_rgb=retain_rgb,
            )

    def _retain_anchor_image(self, frame_id, image):
        if frame_id in self.retained_anchor_images:
            raise ValueError(f"duplicate anchor image {frame_id}")

        storage = getattr(self, "array_storage", None)
        owned = (
            np.array(np.asarray(image), dtype=np.float32, copy=True, order="C")
            if storage is None
            else storage.copy(np.asarray(image, dtype=np.float32))
        )
        owned.setflags(write=False)
        self.retained_anchor_images[frame_id] = owned

    def _collect_prepared_anchor_rgb(self):
        prepared = self.adapter.take_prepared_anchor_rgb()
        duplicated = set(prepared) & set(self.anchor_rgb_by_frame)
        if duplicated:
            raise RuntimeError(
                f"duplicate prepared anchor RGB for frames {sorted(duplicated)}"
            )

        self.anchor_rgb_by_frame.update(prepared)

    def _submit_dense_anchors(self):
        for frame_id in self.adapter.new_anchor_ids_since(self.dense_anchor_cursor):
            observation = self.adapter.lmap_observations[frame_id]
            rgb = self.anchor_rgb_by_frame.pop(frame_id, None)
            if rgb is not None:
                finalized_at = self.adapter.finalized_anchor_occurred_at(frame_id)
                with self._cpu_span(
                    "visualization_anchor_record_wall",
                    component="visualization",
                    frame_id=int(frame_id),
                ):
                    self.visualization.publish_anchor(
                        observation,
                        rgb,
                        finalized_at,
                    )

            if self.dense_backend is not None:
                with self._cpu_span(
                    "prefix_anchor_submit_wall",
                    component="tracking",
                    frame_id=int(frame_id),
                ):
                    self.dense_backend.anchor(frame_id, observation.pose_c2w)

            self.dense_anchor_cursor += 1

    def _start(self):
        with self._cpu_span("tracking_runtime_prepare_wall"):
            self.producer.prepare_runtime(self.dataset.preprocessed_hw)

        self.visualization.start()
        if self.visualization.enabled:
            self.visualization.require_started()

        if self.dense_backend is not None:
            self.dense_backend.start(self.feature_store, self.cfg, self.loop_device)

        start = time.perf_counter()
        if self.visualization.enabled:
            self.visualization.begin_run(start)

        if self.timing is not None:
            self.timing.record_interval("online_initialize", self.initialize_started, start)

        return start

    def _input_frames(self):
        """Read streams sequentially; parallelize only independent indexed inputs."""
        if self.input_prefetch_frames:
            from map2slam.datasets.prefetch import DatasetPrefetchIterator

            options = {
                "capacity": self.input_prefetch_frames,
                "limit": self.maximum_raw_frames,
                "profiler": self.producer._throughput_profiler,
            }
            if getattr(self.dataset, "supports_parallel_read", False):
                self.prefetch = DatasetPrefetchIterator(
                    range(len(self.dataset)),
                    load=self.dataset.__getitem__,
                    workers=self.input_workers,
                    **options,
                )
            else:
                self.prefetch = DatasetPrefetchIterator(self.dataset, **options)
            source = self.prefetch
        else:
            source = iter(self.dataset)

        try:
            yield from islice(source, self.maximum_raw_frames)
        finally:
            close = getattr(source, "close", None)
            if close is not None:
                close()

    def _track_frames(self):
        tracking_phase_started = False
        self.processed_raw_frames = 0

        with closing(self._input_frames()) as source:
            for i, (frame_id, timestamp, image) in enumerate(source):
                self.processed_raw_frames = i + 1
                begin = time.perf_counter()
                if self.visualization.enabled:
                    self.visualization.publish_frame_started(frame_id, timestamp)

                torch.cuda.set_device(self.device)
                tracking_stage = (
                    self.gpu_stages.stage() if self.gpu_stages is not None else nullcontext()
                )
                with (
                    tracking_stage,
                    self._cpu_span("tracking_frontend_wall"),
                    self._cuda_span("tracking_frontend_cuda", device=self.device),
                ):
                    accepted, _window = self.adapter.process_raw_frame(
                        image,
                        frame_id=frame_id,
                        timestamp=timestamp,
                        raw_frame_idx=i,
                        anchor_motion_threshold=self.cfg.tracking.motion_threshold,
                        flow_stride=self.cfg.tracking.motion_sample_stride_px,
                    )

                if self.dense_backend is not None:
                    with self._cpu_span("prefix_frame_submit_wall"):
                        self.dense_backend.frame(
                            frame_id,
                            image,
                            retain=accepted,
                        )

                self._collect_prepared_anchor_rgb()

                self._submit_dense_anchors()

                if (
                    self.visualization.enabled
                    and not tracking_phase_started
                    and self.producer.phase == "stream"
                ):
                    self.visualization.publish_phase("tracking")
                    tracking_phase_started = True

                if self.timing is not None:
                    self.timing.record_interval(
                        "tracking_frame_total", begin, time.perf_counter()
                    )

                if (i+1) % 100 == 0:
                    print(
                        f"tracking={i+1} anchors={self.adapter.telemetry().anchor_frames} "
                        f"LC={self.backend.lc_count} PGO_frames={self.backend.processed_frames}",
                        flush=True,
                    )

        tracking_end = time.perf_counter()
        return tracking_end

    def _finish(self, start, tracking_end):
        if self.visualization.enabled and self.dense_backend is not None:
            self.visualization.publish_phase("dense_optimization")
            self.visualization.publish_dense_progress(0)

        if self.timing is not None:
            self.timing.record_interval("tracking_loop_wall", start, tracking_end)

        final = self.adapter.drain(timeout=3600)

        self._collect_prepared_anchor_rgb()

        self._submit_dense_anchors()

        end = time.perf_counter()

        if (
            final is None
            and self.adapter.telemetry().drained_state == "initialization_incomplete"
        ):
            raise RuntimeError(
                "initialization_incomplete: input ended before eight raw frames; "
                "no initialized trajectory exists"
            )
        if final is None or final.frame_count != self.processed_raw_frames:
            raise RuntimeError("EOS does not cover the complete tracking population")
        if (
            not getattr(self.dataset, "frame_count_is_estimate", False)
            and self.processed_raw_frames != self.maximum_raw_frames
        ):
            raise RuntimeError("input ended before the declared frame count")
        if tuple(self.backend.provisional_frames) != tuple(self.backend.frames):
            raise RuntimeError("provisional/final physical-frame populations differ")
        if any(
            self.backend.provisional_frames[frame_id] is not frame
            for frame_id, frame in self.backend.frames.items()
        ):
            raise RuntimeError("PGO did not consume the latest provisional revisions")

        frame_ids = tuple(self.backend.frames)
        anchor_ids = tuple(self.adapter.lmap_observations)
        if final.anchor_ids != anchor_ids:
            raise RuntimeError("Final PGO and causal anchor populations differ")

        anchor_observations = collect_anchor_depth_observations(
            frame_ids, anchor_ids, self.backend.frames
        )

        if self.loops_enabled:
            if tuple(self.loop_pipeline.frame_store.frame_ids()) != anchor_ids:
                raise RuntimeError("Final anchor RGB population differs from tracking")

            anchor_observations["rgb"] = tuple(
                self.loop_pipeline.frame_store.get(frame_id).preprocessed_image
                for frame_id in anchor_ids
            )
        else:
            if tuple(self.retained_anchor_images) != anchor_ids:
                raise RuntimeError("Final anchor RGB population differs from tracking")

            anchor_observations["rgb"] = tuple(self.retained_anchor_images.values())

        anchor_observations["anchor_depth"] = tuple(
            self.backend.frames[frame_id].depth for frame_id in anchor_ids
        )
        anchor_observations["anchor_intrinsics"] = tuple(
            self.backend.frames[frame_id].intrinsics for frame_id in anchor_ids
        )

        graph = self.backend.final_graph
        if graph is None:
            raise RuntimeError("EOS did not produce the final PGO graph")

        final_owners = tuple(
            edge['owner'] for edge in graph['edges'] if edge['class'] == 'loop'
        )

        # Adapter drain detached the encoder hook. Dense still borrows the shared tokens.
        dino_encode_count = self.producer.encoder.dino_encode_count
        self._release_frontend_resources()
        gc.collect()
        _empty_cuda_cache(self.device, self.loop_device)

        dense_state = (
            self.dense_backend.finish(final_owners) if self.dense_backend is not None else None
        )

        self.feature_store.close()

        if self.timing is not None:
            for batch in self.backend.batch_records:
                self.timing.record_interval(
                    "async_pgo_batch",
                    batch["start"],
                    batch["end"],
                )

            for selection in self.backend.selection_records:
                self.timing.record_interval(
                    "async_pgo_selection",
                    selection["started"],
                    selection["completed"],
                )

            self.timing.resolve_cuda(wait=True)

        tracking_seconds = tracking_end - start
        tracking_fps = self.processed_raw_frames / tracking_seconds

        result = OnlineTrajectoryResult(
            frame_ids=frame_ids,
            timestamps=np.asarray([
                self.backend.frames[frame_id].timestamp for frame_id in frame_ids
            ]),
            causal_poses_c2w=np.stack([
                self.backend.frames[frame_id].pose_c2w for frame_id in frame_ids
            ]),
            anchor_ids=anchor_ids,
            anchor_poses_c2w=final.anchor_poses_c2w,
            anchor_scales=final.anchor_scales,
            final_graph=graph,
            anchor_observations=anchor_observations,
            dense=dense_state,
            summary={
                "raw_frames": self.processed_raw_frames,
                "anchors": len(anchor_ids),
                "linked_frames": len(frame_ids) - len(anchor_ids),
                "dino_encode_count": dino_encode_count,
                "tracking_seconds": tracking_seconds,
                "tracking_fps": tracking_fps,
                "elapsed_seconds": end - start,
                "eos_seconds": end - tracking_end,
                "prefix_startup_seconds": (
                    self.dense_backend.startup_seconds if self.dense_backend is not None else 0.0
                ),
                "prefix_model_load_seconds": (
                    self.dense_backend.model_load_seconds if self.dense_backend is not None else 0.0
                ),
                "loops": len(final_owners),
                "final_revision": final.revision,
                "final_frame_coverage": final.frame_count,
            },
            timing=self.timing.snapshot() if self.timing is not None else (),
        )

        print(
            f"complete: {self.root}; frames={final.frame_count} "
            f"tracking_fps={tracking_fps:.3f} "
            f"loops={len(self.backend.loop_records)} "
            f"objective={graph['objective']}",
            flush=True,
        )

        return result

    def _cleanup_failed(self):
        dense_backend = getattr(self, "dense_backend", None)
        backend = getattr(self, "backend", None)
        producer = getattr(self, "producer", None)
        store = getattr(self, "feature_store", None)

        cleanups = []
        if dense_backend is not None:
            cleanups.append(dense_backend.abort)
        if backend is not None and getattr(backend, "drain_seconds", None) is None:
            cleanups.append(lambda: backend.drain(timeout=10))
        if producer is not None:
            cleanups.append(producer.close)
        if store is not None:
            cleanups.append(store.close)

        self.backend = None
        for cleanup in cleanups:
            try:
                cleanup()
            except BaseException as error:
                print(f"runtime cleanup: {type(error).__name__}: {error}", flush=True)

    def _release_frontend_resources(self):
        self.model = None
        self.loop_model = None
        self.head = None
        self.producer = None
        self.adapter = None
        self.loop_pipeline = None
        self.retained_anchor_images = {}
        self.anchor_rgb_by_frame = {}

    def _release_online_resources(self):
        """Release the remaining online owners after constructing the EOS result."""
        self._release_frontend_resources()
        self.feature_store = None
        self.backend = None
        self.gpu_admission = None
        self.gpu_stages = None
        self.prefetch = None

    def _run_online(
        self,
        *,
        dense_backend,
        visualization,
        input_prefetch_frames=0,
        input_workers=1,
        timing_ledger=None,
    ) -> OnlineTrajectoryResult:
        self.initialize_started = time.perf_counter() if timing_ledger is not None else None
        self.dense_backend = dense_backend
        self.visualization = visualization
        self.input_prefetch_frames = input_prefetch_frames
        self.input_workers = input_workers
        self.timing_ledger = timing_ledger

        try:
            self._prepare()
            start = self._start()

            tracking_end = self._track_frames()

            result = self._finish(start, tracking_end)
        except BaseException:
            self._cleanup_failed()
            raise
        finally:
            if getattr(self, "prefetch", None) is not None:
                self.prefetch.close()

        if self.timing is not None:
            self.timing.record_interval("online_finalize", tracking_end, time.perf_counter())
            result = replace(result, timing=self.timing.snapshot())

        self._release_online_resources()

        return result
