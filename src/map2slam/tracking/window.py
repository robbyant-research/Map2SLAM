"""Window layout, inference transactions and committed-window values."""

from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass, field
import time
from typing import Any, Callable, Optional
import numpy as np
import torch
import torch.nn as nn
from map2slam.inference.encoder import FrameEncoder
from map2slam.tracking.geometry import _intrinsics_from_pose_fov
from map2slam import get_logger
from map2slam.scene.features import FeatureStore
from map2slam.scene.frame import LCFrameObservation


def _positive_integer(value: int, name: str) -> int:
    result = int(value)
    if isinstance(value, bool) or result != value or result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


@dataclass(frozen=True)
class ScratchRolloverLayout:
    """Logical window counts separated from static cache capacity."""

    committed_frames: int
    replay_overlap_frames: int
    scale_frames: int
    static_cache_capacity_frames: int

    def __post_init__(self) -> None:
        for name in (
            "committed_frames",
            "replay_overlap_frames",
            "scale_frames",
            "static_cache_capacity_frames",
        ):
            object.__setattr__(
                self,
                name,
                _positive_integer(getattr(self, name), name),
            )

        if self.scale_frames != self.replay_overlap_frames + 1:
            raise ValueError("scratch scale batch must equal overlap plus one")

        if self.committed_frames < self.scale_frames:
            raise ValueError("committed window must contain the scale batch")

        if self.static_cache_capacity_frames < self.committed_frames + 1:
            raise ValueError(
                "static cache capacity must include one full-window scratch slot"
            )


TRACKING_WINDOW_LAYOUT = ScratchRolloverLayout(
    committed_frames=127,
    replay_overlap_frames=7,
    scale_frames=8,
    static_cache_capacity_frames=128,
)


PerKfPayload = dict[str, Any]
PerKfCallback = Callable[[PerKfPayload], None]
LCFrameCallback = Callable[[LCFrameObservation], None]


logger = get_logger("producer")


@dataclass
class ProbeResult:
    """One trial-written stream frame awaiting :meth:`WindowProducer.commit_probe`
    or :meth:`WindowProducer.reject_probe`.

    The forward has already happened: the frame's K/V sit in the ring slab's
    next slot and the manager's frame pointer has advanced. ``commit_probe``
    keeps that state and runs the normal retention tail; ``reject_probe``
    rolls the pointer back so the next probe overwrites the same slot.
    Rollback safety: the slot a probe writes always holds the frame the
    sliding window was about to evict, so a rejected probe's garbage is
    outside every subsequent frame's visible set and is self-overwritten
    before any attention runs.

    ``pose_enc`` / ``depth_hw`` are convenience views for the analytic gate;
    ``out`` is the output dict consumed by retention; graph outputs are
    cloned before they leave the replay path.
    """

    pose_enc: np.ndarray  # [9] float32, window-local c2w encoding
    depth_hw: Optional[torch.Tensor]  # [H, W] on the model device
    confidence_hw: Optional[torch.Tensor]  # [H, W] on the model device
    frame_id: Optional[int]  # canonical physical identity on shared-DINO path
    phase: str  # producer phase in which the trial write was created
    frame_in_window: int  # committed count at probe time (stale-commit guard)
    out: dict = field(repr=False)
    img_cpu: torch.Tensor = field(repr=False)  # [3, H, W] fp32 raw [0, 1]
    lingbot_salad_descriptor: Optional[torch.Tensor] = field(repr=False)
    # One (holder, _frame_idx snapshot, _frame_count snapshot) triple per
    # stream-state owner. There are exactly two in the model: the
    # aggregator's StaticDenseKVCacheManager and the camera head's
    # StaticCameraKVCache. Both advance per forward and must roll back on
    # rejection to keep their frame counters aligned with committed frames.
    saved_counters: list = field(repr=False, default_factory=list)
    saved_total_frames: int = 0
    consumed: bool = False


@dataclass(frozen=True)
class ScratchDrainResult:
    """Structured end-of-stream outcome for scratch rollover."""

    state: str
    window: Optional[Window]
    diagnostic: str


class WindowProducer:
    """Execute shared DINO/LMap and own probe, commit and KV rollover state.

    Image reading and resizing belong to datasets; anchor decisions and
    backend publication belong to the runtime frontend adapter.
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device | str = "cuda",
        autocast_dtype: Optional[torch.dtype] = torch.bfloat16,
        use_cuda_graph: bool = False,
        lingbot_salad_head: Optional[nn.Module] = None,
        throughput_profiler: object | None = None,
        scratch_rollover_layout: ScratchRolloverLayout = TRACKING_WINDOW_LAYOUT,
        *,
        feature_store: FeatureStore,
        owns_feature_store: bool = True,
    ) -> None:
        self.model = model
        self.scratch_rollover_layout = scratch_rollover_layout
        self.window_size = scratch_rollover_layout.committed_frames
        self.overlap_keyframes = scratch_rollover_layout.replay_overlap_frames
        self.num_scale_frames = scratch_rollover_layout.scale_frames
        self._validate_declared_scratch_capacities()

        self.device = torch.device(device)
        self.autocast_dtype = autocast_dtype
        self.capture_preprocessed_images = True
        self.per_kf_callback: Optional[PerKfCallback] = None
        self.lc_frame_callback: Optional[LCFrameCallback] = None
        self.emit_depth_in_callback = True
        self.use_cuda_graph = bool(use_cuda_graph)
        self.shared_dino = True
        self._throughput_profiler = throughput_profiler
        if not isinstance(feature_store, FeatureStore):
            raise TypeError("WindowProducer requires a FeatureStore")

        self.owns_feature_store = owns_feature_store
        self.feature_store = feature_store
        self.feature_store.set_profiler(throughput_profiler)

        self.encoder = FrameEncoder(
            model,
            device=self.device,
            autocast_dtype=self.autocast_dtype,
            use_cuda_graph=self.use_cuda_graph,
            feature_store=self.feature_store,
            num_scale_frames=self.num_scale_frames,
            lingbot_salad_head=lingbot_salad_head,
            throughput_profiler=throughput_profiler,
        )

        self._post_dino_graph_replays = 0
        self._lmap_scale_forwards = 0
        self._lmap_stream_forwards = 0
        self._warm_graph_replays = 0
        self._sage_graph_replays = 0
        self._sage_eager_forwards = 0
        self._sage_refreshes = 0

        self.encoder.prepare_salad_head()

        # ---- CUDA-graph stream step (captured once at the first window) ----
        # The graph covers the full stream forward (aggregator + camera/depth
        # heads on the static-KV backend). Scale bursts stay eager; replay
        # outputs are static buffers that MUST be cloned before retention
        # (holding references would alias every frame of a window onto the
        # same memory).
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._graph_static_img: Optional[torch.Tensor] = None
        self._graph_static_tokens: Optional[torch.Tensor] = None
        self._graph_static_out: Optional[dict] = None
        self._graph_static_lingbot_salad: Optional[torch.Tensor] = None
        # Sage FP8 steady-state graph S. Graph W above records
        # the flash warm-up path; S records the sage patch arm and takes
        # over from the first ring-full frame. Same static input buffer,
        # shared memory pool; per-graph static outputs/descriptors.
        self._graph_s: Optional[torch.cuda.CUDAGraph] = None
        self._graph_static_out_s: Optional[dict] = None
        self._graph_static_lingbot_salad_s: Optional[torch.Tensor] = None
        self._use_sage = bool(
            getattr(getattr(model, "aggregator", None), "use_sage_attention", False)
        )
        self._slab_frames: Optional[int] = None  # set after the first burst
        if self.use_cuda_graph:
            if not getattr(model, "use_static_kv", False):
                raise ValueError(
                    "use_cuda_graph requires the static-KV backend "
                    "(use the static KV implementation)"
                )

            if self.device.type == "cuda":
                backend = torch.cuda.get_allocator_backend()
                if backend != "native":
                    raise RuntimeError(
                        f"CUDA-graph capture needs the native caching allocator "
                        f"(got {backend}). Map2SLAM sets it by "
                        f"default; other entry points must export "
                        f"PYTORCH_CUDA_ALLOC_CONF=backend:native before "
                        f"torch is imported"
                    )

        # ---- Phase state ----
        self._phase: str = "scale"  # "scale" | "stream"
        self._window_id: int = 0

        # ---- Pending scale-phase buffer ----
        self._scale_buf_images: list[torch.Tensor] = []
        self._scale_buf_kf_ids: list[int] = []
        self._scale_buf_timestamps: list[float] = []
        self._scale_buf_raw_idx: list[int] = []
        self._scale_buf_robust_motion: list[float] = []
        self._scale_buf_accepted_ordinals: list[int] = []

        # ---- Current window's accumulated outputs ----
        self._cur_pose_enc: list[torch.Tensor] = []     # each [1, n, 9]
        self._cur_depth: list[torch.Tensor] = []        # each [1, n, H, W, 1]
        self._cur_depth_conf: list[torch.Tensor] = []   # each [1, n, H, W]
        self._cur_lingbot_salad_descriptors: list[torch.Tensor] = []  # each [n, 8448]
        self._cur_preprocessed_images: list[torch.Tensor] = []   # each [n, 3, H, W]
        self._cur_kf_ids: list[int] = []
        self._cur_timestamps: list[float] = []
        self._cur_raw_idx: list[int] = []
        self._cur_robust_motion: list[float] = []
        self._cur_accepted_ordinals: list[int] = []
        self._scale_cpu_outputs: Optional[dict[str, Optional[np.ndarray]]] = None

        # ---- Rolling image tail (last overlap_keyframes feeds) ----
        # Stored on CPU; re-uploaded on demand at scale phase.
        self._tail_images: deque[torch.Tensor] = deque(maxlen=self.overlap_keyframes)
        self._tail_kf_ids: deque[int] = deque(maxlen=self.overlap_keyframes)
        self._tail_timestamps: deque[float] = deque(maxlen=self.overlap_keyframes)
        self._tail_raw_idx: deque[int] = deque(maxlen=self.overlap_keyframes)
        self._tail_robust_motion: deque[float] = deque(maxlen=self.overlap_keyframes)
        self._tail_accepted_ordinals: deque[int] = deque(
            maxlen=self.overlap_keyframes
        )

        # ---- Previous window's overlap-tail kf_ids (for overlap_kf_local_* alignment) ----
        self._prev_tail_kf_ids: Optional[list[int]] = None
        # Number of entries at the start of the next scale burst that are
        # window-local overlap occurrences rather than new physical owners.
        self._scale_replay_prefix_count: int = 0

        # Single-outstanding trial-write probe.
        self._outstanding_probe: Optional[ProbeResult] = None
        self._failed_scratch_rollover: Optional[ScratchDrainResult] = None

        self.encoder.install_hooks()

    # ------------------------------------------------------------------ #
    # Lifecycle and profiling
    # ------------------------------------------------------------------ #

    def close(self) -> None:
        """Release encoding hooks and any owned feature store. Idempotent."""
        self.encoder.close(close_feature_store=self.owns_feature_store)

    @torch.no_grad()
    def prepare_runtime(self, image_hw: tuple[int, int]) -> None:
        """Prepare fixed-shape CUDA graphs before consuming physical frames.

        Synthetic inputs allocate and warm the runtime only. They never enter
        the feature store, frame counters, callbacks or retained geometry.
        """
        if not self.use_cuda_graph or self.device.type != "cuda":
            return

        if self.encoder.encoded_frame_ids or self._scale_buf_kf_ids or self._cur_kf_ids:
            raise RuntimeError("runtime preparation must precede the first input frame")

        if self._graph is not None:
            return

        height, width = image_hw
        with torch.cuda.device(self.device):
            image = torch.zeros(
                (1, 3, height, width), dtype=torch.float32, device=self.device
            )
            scale_imgs = image.unsqueeze(1).repeat(1, self.num_scale_frames, 1, 1, 1)
            scale_tokens = None

            try:
                if self.shared_dino:
                    self.encoder._capture_encoder_graph(image)
                    self.encoder._encoder_graph.replay()
                    batch = self.encoder._encoder_static_batch
                    scale_tokens = batch.patch_tokens.detach().float().repeat(
                        self.num_scale_frames, 1, 1
                    )

                self.model.clean_kv_cache()
                if self._use_sage:
                    manager = self.model.aggregator.static_kv_manager
                    if manager is not None:
                        manager.sage_active = False

                with self._autocast():
                    if self.shared_dino:
                        self.encoder.forward_tokens(
                            scale_imgs,
                            scale_tokens,
                            num_frame_for_scale=self.num_scale_frames,
                            num_frame_per_block=self.num_scale_frames,
                        )
                    else:
                        self.model.forward(
                            scale_imgs,
                            num_frame_for_scale=self.num_scale_frames,
                            num_frame_per_block=self.num_scale_frames,
                            causal_inference=True,
                        )

                self._capture_stream_graph(scale_imgs, scale_tokens=scale_tokens)
                self._warm_stream_output_allocator()
            finally:
                self.model.clean_kv_cache()
                if self._use_sage:
                    manager = self.model.aggregator.static_kv_manager
                    if manager is not None:
                        manager.sage_active = False
                self.encoder._hook_lingbot_salad_descriptor = None

            torch.cuda.synchronize(self.device)

    def _throughput_cpu_span(self, stage: str, **metadata: Any):
        profiler = self._throughput_profiler
        if profiler is None:
            return nullcontext()
        return profiler.cpu_span(stage, **metadata)

    def _throughput_cuda_span(self, stage: str, **metadata: Any):
        profiler = self._throughput_profiler
        if profiler is None:
            return nullcontext()
        return profiler.cuda_span(stage, device=self.device, **metadata)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    @torch.no_grad()
    def feed(
        self,
        image: torch.Tensor,
        kf_id: int,
        timestamp: float = 0.0,
        raw_frame_idx: int = -1,
        robust_motion: float = 0.0,
        accepted_ordinal: Optional[int] = None,
    ) -> Optional[Window]:
        """Push one accepted keyframe into the scale buffer or stream phase.

        ``robust_motion`` is the projective-flow magnitude from the previous
        accepted anchor to this one, normalized separately by image W/H.
        """
        if self._failed_scratch_rollover is not None:
            raise RuntimeError("drain the failed scratch rollover first")

        if self._outstanding_probe is not None:
            raise RuntimeError("commit or reject the outstanding probe first")

        if (
            self.scratch_rollover_layout is not None
            and self._phase == "stream"
            and len(self._cur_kf_ids) >= self.window_size
        ):
            raise RuntimeError(
                "the committed scratch window is full; trial-write the next "
                "candidate with probe_stream_step()"
            )

        img_cpu = self._normalize_image(image)
        if self.shared_dino:
            self.encoder.encode_frame(img_cpu, int(kf_id))
            self.encoder.accept_salad(int(kf_id))

        ordinal = int(kf_id if accepted_ordinal is None else accepted_ordinal)
        robust_motion_f = float(robust_motion)

        # Always update the rolling image tail.
        self._tail_images.append(img_cpu)
        self._tail_kf_ids.append(int(kf_id))
        self._tail_timestamps.append(float(timestamp))
        self._tail_raw_idx.append(int(raw_frame_idx))
        self._tail_robust_motion.append(robust_motion_f)
        self._tail_accepted_ordinals.append(ordinal)

        if self._phase == "scale":
            self._scale_buf_images.append(img_cpu)
            self._scale_buf_kf_ids.append(int(kf_id))
            self._scale_buf_timestamps.append(float(timestamp))
            self._scale_buf_raw_idx.append(int(raw_frame_idx))
            self._scale_buf_robust_motion.append(robust_motion_f)
            self._scale_buf_accepted_ordinals.append(ordinal)

            if len(self._scale_buf_images) >= self.num_scale_frames:
                self._run_scale_phase()
            self._release_unused_retrieval_features()
            return None

        # phase == "stream"
        self._run_stream_step(
            img_cpu,
            int(kf_id),
            float(timestamp),
            int(raw_frame_idx),
            robust_motion_f,
            ordinal,
        )
        self._release_unused_retrieval_features()

        if (
            len(self._cur_kf_ids) >= self.window_size
            and self.scratch_rollover_layout is None
        ):
            win = self._build_window()
            self._roll_to_next_window()
            return win
        return None

    def flush(self) -> Optional[Window]:
        """End-of-stream: emit the current Window if scale phase has fired.

        Only call at end of stream. Mid-stream partial emission would break
        the next window's overlap identity. The assembled window contains
        the completed scale burst and any committed stream frames; it never
        includes an outstanding probe.

        Returns None if no scale phase completed, or if the current window
        was already emitted. Scratch rollover callers use
        ``drain_scratch_rollover`` for structured terminal outcomes.
        """
        if self._outstanding_probe is not None:
            raise RuntimeError(
                "cannot flush with an unresolved probe; reject or commit it first"
            )

        if not self._cur_kf_ids:
            return None

        win = self._build_window()
        self._finish_terminal_window()
        return win

    def drain_scratch_rollover(
        self,
        *,
        reject_outstanding: bool = False,
    ) -> ScratchDrainResult:
        """Report scratch rollover failure, unresolved probes, or terminal output."""
        if self.scratch_rollover_layout is None:
            raise RuntimeError("scratch drain requires a scratch rollover layout")

        if self._failed_scratch_rollover is not None:
            result = self._failed_scratch_rollover
            self._failed_scratch_rollover = None
            return result

        if self._outstanding_probe is not None:
            if not reject_outstanding:
                probe = self._outstanding_probe
                return ScratchDrainResult(
                    state="unresolved_probe",
                    window=None,
                    diagnostic=(
                        f"frame_id={probe.frame_id}, phase={probe.phase}, "
                        f"committed={probe.frame_in_window}"
                    ),
                )

            self.reject_probe(self._outstanding_probe)

        buffered_count = len(self._scale_buf_kf_ids)
        if not self._cur_kf_ids and buffered_count > 0:
            return ScratchDrainResult(
                state="initialization_incomplete",
                window=None,
                diagnostic=(
                    f"accepted={buffered_count}, required={self.num_scale_frames}; "
                    "no formal Window emitted"
                ),
            )

        if not self._cur_kf_ids:
            return ScratchDrainResult(
                state="empty",
                window=None,
                diagnostic="no undrained formal window",
            )

        frame_count = len(self._cur_kf_ids)
        win = self._build_window()
        state = "full_window" if frame_count == self.window_size else "partial_window"
        self._finish_terminal_window()

        return ScratchDrainResult(
            state=state,
            window=win,
            diagnostic=f"emitted={frame_count}",
        )

    def _finish_terminal_window(self) -> None:
        """Clear a formally emitted terminal window without creating a successor."""
        # Don't roll: there is no next window. Just clear per-window state
        # so a second drain/flush reports empty.
        self._reset_cur_collectors()

        self._scale_buf_images.clear()
        self._scale_buf_kf_ids.clear()
        self._scale_buf_timestamps.clear()
        self._scale_buf_raw_idx.clear()
        self._scale_buf_robust_motion.clear()
        self._scale_buf_accepted_ordinals.clear()
        self._prev_tail_kf_ids = None
        self._scale_replay_prefix_count = 0
        self._window_id += 1
        self._phase = "scale"

    def reset(self) -> None:
        """Clear window transaction state and the model KV cache.

        Encoder identities, feature ownership and captured graphs are retained.
        """
        if hasattr(self.model, "clean_kv_cache"):
            self.model.clean_kv_cache()

        self._phase = "scale"
        self._outstanding_probe = None
        self._failed_scratch_rollover = None
        self._window_id = 0

        self._scale_buf_images.clear()
        self._scale_buf_kf_ids.clear()
        self._scale_buf_timestamps.clear()
        self._scale_buf_raw_idx.clear()
        self._scale_buf_robust_motion.clear()
        self._scale_buf_accepted_ordinals.clear()

        self._reset_cur_collectors()

        self._tail_images.clear()
        self._tail_kf_ids.clear()
        self._tail_timestamps.clear()
        self._tail_raw_idx.clear()
        self._tail_robust_motion.clear()
        self._tail_accepted_ordinals.clear()
        self._prev_tail_kf_ids = None
        self._scale_replay_prefix_count = 0

    @property
    def n_windows_yielded(self) -> int:
        return self._window_id

    @property
    def n_kf_in_current_window(self) -> int:
        return len(self._cur_kf_ids)

    @property
    def current_window_id(self) -> int:
        """Window id currently being filled (increments on ``_roll_to_next_window``).

        The frontend uses this identity to associate observations and overlap
        revisions with their originating window.
        """
        return self._window_id

    @property
    def scale_phase_pose_enc(self) -> Optional[np.ndarray]:
        """Return the current window's scale-phase pose_enc batch or None.

        Under the current flow ``_cur_pose_enc[0]`` is always the batch
        appended by ``_run_scale_phase`` (shape ``[1, num_scale_frames, 9]``).
        Subsequent stream steps append ``[1, 1, 9]`` tensors; index 0 is
        never overwritten within a window. Returns ``None`` when no
        scale phase has fired yet (while the initial scale buffer is incomplete).

        The frontend adapter uses this batch to align the current window
        to its canonical overlap. The result is a fresh float32 NumPy copy.
        """
        if not self._cur_pose_enc:
            return None
        return self._scale_outputs_cpu()["pose_enc"].copy()

    @property
    def scale_phase_depth(self) -> Optional[np.ndarray]:
        """Return the current window's complete scale-burst depth batch."""
        if not self._cur_depth:
            return None
        return self._scale_outputs_cpu()["depth"].copy()

    @property
    def scale_phase_confidence(self) -> Optional[np.ndarray]:
        """Return the current window's complete LMap scale-burst confidence."""
        if not self._cur_depth_conf:
            return None
        return self._scale_outputs_cpu()["depth_conf"].copy()

    def _scale_outputs_cpu(self) -> dict[str, Optional[np.ndarray]]:
        """Materialize one scale batch once, retaining the original conversion order."""
        if self._scale_cpu_outputs is None:
            pose = self._cur_pose_enc[0][0]
            depth = self._cur_depth[0][0, ..., 0] if self._cur_depth else None
            confidence = self._cur_depth_conf[0][0] if self._cur_depth_conf else None

            self._scale_cpu_outputs = {
                "pose_enc": pose.detach().float().cpu().numpy().astype(np.float32),
                "depth": (
                    None
                    if depth is None
                    else depth.detach().to(torch.float16).cpu().numpy()
                ),
                "depth_conf": (
                    None
                    if confidence is None
                    else confidence.detach().to(torch.float16).cpu().numpy()
                ),
            }

        return self._scale_cpu_outputs

    # ------------------------------------------------------------------ #
    # Phase implementations
    # ------------------------------------------------------------------ #

    def _autocast(self):
        if self.autocast_dtype is None or self.device.type != "cuda":
            return nullcontext()
        return torch.amp.autocast(self.device.type, dtype=self.autocast_dtype)

    @property
    def post_dino_graph_replays(self) -> int:
        """Return completed single-frame post-DINO graph replays."""
        return self._post_dino_graph_replays

    @property
    def stream_graph_captured(self) -> bool:
        """Whether the fixed-shape post-DINO stream graph is ready."""
        return self._graph is not None

    def _normalize_image(self, image: torch.Tensor) -> torch.Tensor:
        if image.dim() != 3 or image.shape[0] != 3:
            raise ValueError(
                f"expected [3, H, W] image, got shape {tuple(image.shape)}"
            )

        # Keep on CPU in fp32; we upload to GPU at forward time. This keeps the
        # producer's resident GPU footprint bounded to KV cache + outputs.
        return image.detach().to(device="cpu", dtype=torch.float32).contiguous()

    def _run_scale_phase(self) -> None:
        """Run a bidirectional scale-phase forward on the buffered frames.

        Clears the KV cache before jointly initializing this window.
        Transitions phase from "scale" to "stream".
        """
        assert len(self._scale_buf_images) == self.num_scale_frames
        self._lmap_scale_forwards += 1

        scale_imgs = torch.stack(
            self._scale_buf_images, dim=0
        ).unsqueeze(0)  # [1, N, 3, H, W]
        scale_imgs = scale_imgs.to(self.device, non_blocking=True)

        if hasattr(self.model, "clean_kv_cache"):
            self.model.clean_kv_cache()

        # Scale bursts run the multi-frame path — the sage single-frame
        # branch must never be latched across a window rollover.
        if self._use_sage:
            mgr = self.model.aggregator.static_kv_manager
            if mgr is not None:
                mgr.sage_active = False

        with self._throughput_cuda_span(
            "lmap_scale_gpu",
            window_id=self._window_id,
            frame_count=self.num_scale_frames,
        ):
            with self._autocast():
                if self.shared_dino:
                    out = self.encoder.forward_tokens(
                        scale_imgs,
                        self.encoder.patch_tokens(self._scale_buf_kf_ids),
                        num_frame_for_scale=self.num_scale_frames,
                        num_frame_per_block=self.num_scale_frames,
                    )
                else:
                    out = self.model.forward(
                        scale_imgs,
                        num_frame_for_scale=self.num_scale_frames,
                        num_frame_per_block=self.num_scale_frames,
                        causal_inference=True,
                    )

        if self.shared_dino and self.encoder.lingbot_salad_head is not None:
            self.encoder._hook_lingbot_salad_descriptor = torch.stack(
                [
                    self.encoder._anchor_salad[int(frame_id)]
                    for frame_id in self._scale_buf_kf_ids
                ],
                dim=0,
            )

        if self._use_sage and self._slab_frames is None:
            # Ring capacity in frames; the manager exists after the burst.
            self._slab_frames = self.model.aggregator.static_kv_manager.slab_frames

        self._collect_frame_outputs(out, count=self.num_scale_frames)

        # First window only: capture the stream-step CUDA graph in a
        # throwaway continuation of this window, then restore the real
        # post-burst state (collectors above already hold this burst's
        # outputs — they are materialized tensors, unaffected).
        if self.use_cuda_graph and self._graph is None:
            with self._throughput_cpu_span(
                "stream_graph_capture_wall",
                window_id=self._window_id,
            ):
                self._capture_stream_graph(scale_imgs)

            with self._throughput_cpu_span(
                "stream_output_allocator_warmup_wall",
                window_id=self._window_id,
            ):
                self._warm_stream_output_allocator()

        # Cache the raw [0, 1] scale-buffer as-is (CPU, [N, 3, H, W]).
        # Same tensor stack we uploaded to the model, kept on CPU.
        self._cache_preprocessed(
            torch.stack(self._scale_buf_images, dim=0)
        )
        self._cur_kf_ids.extend(self._scale_buf_kf_ids)
        self._cur_timestamps.extend(self._scale_buf_timestamps)
        self._cur_raw_idx.extend(self._scale_buf_raw_idx)
        self._cur_robust_motion.extend(self._scale_buf_robust_motion)
        self._cur_accepted_ordinals.extend(self._scale_buf_accepted_ordinals)

        # Persistence submission must precede LC callbacks: a fast consumer
        # may request the just-published frame immediately and will then wait
        # on the feature store's read-after-write barrier instead of seeing a miss.
        self.encoder.release_features(
            tuple(self._cur_kf_ids[:self.num_scale_frames])
        )

        # Publish only physical owners introduced by this scale burst. Legacy
        # rollovers are all replay; scratch rollovers are overlap + one new
        # owner whose probe geometry must never escape as canonical output.
        replay_prefix = self._scale_replay_prefix_count
        publish_count = self.num_scale_frames - replay_prefix
        if self.per_kf_callback is not None and publish_count:
            self._emit_per_kf_callback(
                count=publish_count,
                batch_offset=replay_prefix,
            )

        if self.lc_frame_callback is not None and publish_count:
            self._emit_lc_frame_callback(
                count=publish_count,
                batch_offset=replay_prefix,
            )

        self._scale_buf_images.clear()
        self._scale_buf_kf_ids.clear()
        self._scale_buf_timestamps.clear()
        self._scale_buf_raw_idx.clear()
        self._scale_buf_robust_motion.clear()
        self._scale_buf_accepted_ordinals.clear()
        self._scale_replay_prefix_count = 0
        self._phase = "stream"

    def _graph_step_fwd(self) -> dict:
        """One stream forward over the static input buffer (capture callable)."""
        with self._autocast():
            if self.shared_dino:
                assert self._graph_static_tokens is not None
                return self.encoder.forward_tokens(
                    self._graph_static_img,
                    self._graph_static_tokens,
                    num_frame_for_scale=self.num_scale_frames,
                    num_frame_per_block=1,
                )

            return self.model.forward(
                self._graph_static_img,
                num_frame_for_scale=self.num_scale_frames,
                num_frame_per_block=1,
                causal_inference=True,
            )

    def _capture_stream_graph(
        self,
        scale_imgs: torch.Tensor,
        *,
        scale_tokens: Optional[torch.Tensor] = None,
    ) -> None:
        """Capture the stream step as one CUDA graph (first window only).

        Runs a throwaway continuation of the just-burst window: two warmup
        stream forwards on a side stream (they append phantom frames to the
        KV cache), then record the capture pass. The polluted cache and
        capture-time bookkeeping are then discarded and the scale
        burst re-run on the same images so the caller continues from the
        exact post-burst state.

        On the direct-model path the retrieval hook supplies a static tensor
        during capture. Hooks do not fire on replay, so the stream forward
        restores that scratch explicitly. The shared-DINO path supplies
        retrieval results from the separate frame encoder.
        """
        self._graph_static_img = scale_imgs[:, -1:].clone()  # [1,1,3,H,W]
        if self.shared_dino:
            tokens = (
                self.encoder.patch_tokens([self._scale_buf_kf_ids[-1]])
                if scale_tokens is None else scale_tokens[-1:]
            )
            self._graph_static_tokens = tokens.clone()

        def warm_and_capture(pool=None):
            with torch.cuda.device(self.device):
                side = torch.cuda.Stream(device=self.device)
                side.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(side):
                    for _ in range(2):
                        self._graph_step_fwd()

                torch.cuda.current_stream(self.device).wait_stream(side)

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    g,
                    pool=pool,
                    stream=side,
                    capture_error_mode="thread_local",
                ):
                    out = self._graph_step_fwd()

            return g, out

        self._graph, self._graph_static_out = warm_and_capture()
        self._graph_static_lingbot_salad = self.encoder._hook_lingbot_salad_descriptor

        # Sage steady-state graph S: same phantom session, manager flag
        # flipped at record time (Python runs while recording). Capture
        # fill level is irrelevant — pointers and slab content are read
        # at replay. Shared pool with W; per-graph static outputs.
        if self._use_sage:
            mgr = self.model.aggregator.static_kv_manager
            mgr.sage_active = True
            self.encoder._hook_lingbot_salad_descriptor = None
            self._graph_s, self._graph_static_out_s = warm_and_capture(
                pool=self._graph.pool(),
            )
            self._graph_static_lingbot_salad_s = self.encoder._hook_lingbot_salad_descriptor
            mgr.sage_active = False

        # Restore the real window state: drop the phantom warmup frames and
        # re-run the scale burst (outputs discarded — the collectors already
        # hold the first burst's materialized tensors).
        self.model.clean_kv_cache()
        with self._autocast():
            if self.shared_dino:
                self.encoder.forward_tokens(
                    scale_imgs,
                    (
                        self.encoder.patch_tokens(self._scale_buf_kf_ids)
                        if scale_tokens is None else scale_tokens
                    ),
                    num_frame_for_scale=self.num_scale_frames,
                    num_frame_per_block=self.num_scale_frames,
                )
            else:
                self.model.forward(
                    scale_imgs,
                    num_frame_for_scale=self.num_scale_frames,
                    num_frame_per_block=self.num_scale_frames,
                    causal_inference=True,
                )

        self.encoder._hook_lingbot_salad_descriptor = None

        logger.info(
            "stream-step CUDA graph captured (outputs: %s; retrieval SALAD: %s%s)",
            sorted(k for k, v in self._graph_static_out.items() if v is not None),
            "static" if self._graph_static_lingbot_salad is not None else "off",
            "; sage steady graph S captured" if self._graph_s is not None else "",
        )

    def _warm_stream_output_allocator(self) -> None:
        """Prepare native allocator blocks for independently owned stream outputs."""
        outputs = [
            self._graph_static_out[key]
            for key in ("pose_enc", "depth", "depth_conf")
            if self._graph_static_out.get(key) is not None
        ]

        # Accepted outputs live for one window, alongside an outstanding probe.
        # Release these temporary tensors before tracking; the native allocator
        # keeps their blocks available for the clones made after graph replay.
        with torch.cuda.device(self.device):
            reserved = [
                torch.empty_like(value)
                for _ in range(self.window_size + 1)
                for value in outputs
            ]
            torch.cuda.synchronize(self.device)

        del reserved

    def _forward_stream_frame(
        self,
        x: torch.Tensor,
        frame_in_window: int,
        *,
        frame_id: Optional[int] = None,
    ) -> dict:
        """One single-frame stream forward (graph replay or eager).

        Returns the output dict (cloned off the static buffers on the graph
        path) and leaves the SALAD-descriptor hook scratch set for the collector.
        Shared by the feed path (:meth:`_run_stream_step`) and the trial-write
        probe path (:meth:`probe_stream_step`).
        """
        # Sage dispatch: frame slab_frames - 1 fills the ring but still runs
        # flash; its epilogue refreshes the frozen quant stats over the full
        # ring (commit path), and sage computes from frame slab_frames onward
        # — only ever on stats frozen from a full ring. Tail windows shorter
        # than the slab never engage it.
        steady = (
            self._use_sage
            and self._slab_frames is not None
            and frame_in_window >= self._slab_frames
        )

        self._lmap_stream_forwards += 1
        if self._graph is not None:
            # Graph replay path: copy the frame into the static input buffer,
            # replay, then CLONE the static outputs before retention.
            # W = flash warm-up graph, S = sage steady graph (same input
            # buffer, per-graph static outputs).
            graph = self._graph_s if steady else self._graph
            static_out = (
                self._graph_static_out_s if steady else self._graph_static_out
            )
            static_lingbot_salad = (
                self._graph_static_lingbot_salad_s if steady
                else self._graph_static_lingbot_salad
            )

            self._graph_static_img.copy_(x)
            if self.shared_dino:
                if frame_id is None:
                    raise ValueError("shared-DINO stream forward requires frame_id")

                assert self._graph_static_tokens is not None
                self._graph_static_tokens.copy_(self.encoder.patch_tokens([frame_id]))

            graph.replay()
            if steady:
                self._sage_graph_replays += 1
            else:
                self._warm_graph_replays += 1
            if self.shared_dino:
                self._post_dino_graph_replays += 1

            out = {
                k: static_out[k].clone()
                for k in ("pose_enc", "depth", "depth_conf")
                if static_out.get(k) is not None
            }
            # Hooks do not fire on replay, so hand the static descriptor to
            # the collector.
            if static_lingbot_salad is not None:
                self.encoder._hook_lingbot_salad_descriptor = static_lingbot_salad
        else:
            if self._use_sage:
                self.model.aggregator.static_kv_manager.sage_active = steady
                if steady:
                    self._sage_eager_forwards += 1

            with self._autocast():
                if self.shared_dino:
                    if frame_id is None:
                        raise ValueError(
                            "shared-DINO stream forward requires frame_id"
                        )

                    out = self.encoder.forward_tokens(
                        x,
                        self.encoder.patch_tokens([frame_id]),
                        num_frame_for_scale=self.num_scale_frames,
                        num_frame_per_block=1,
                    )
                else:
                    out = self.model.forward(
                        x,
                        num_frame_for_scale=self.num_scale_frames,
                        num_frame_per_block=1,
                        causal_inference=True,
                    )

        return out

    def _retain_stream_frame(
        self,
        out: dict,
        img_cpu: torch.Tensor,
        kf_id: int,
        timestamp: float,
        raw_frame_idx: int,
        robust_motion: float,
        frame_in_window: int,
        accepted_ordinal: int,
    ) -> None:
        """Commit-side retention tail shared by feed and probe paths."""
        # W->S transition: this frame's append just filled the ring —
        # refresh the frozen quant stats on the full content (eager,
        # outside the graphs; buffers are replay-read by pointer).
        if (
            self._use_sage
            and self._slab_frames is not None
            and frame_in_window == self._slab_frames - 1
        ):
            self.model.aggregator.static_kv_manager.sage_refresh_stats()
            self._sage_refreshes += 1

        self._collect_frame_outputs(out, count=1)

        # Cache the raw [0, 1] input as-is (CPU, [1, 3, H, W]).
        self._cache_preprocessed(img_cpu.unsqueeze(0))
        self._cur_kf_ids.append(kf_id)
        self._cur_timestamps.append(timestamp)
        self._cur_raw_idx.append(raw_frame_idx)
        self._cur_robust_motion.append(robust_motion)
        self._cur_accepted_ordinals.append(int(accepted_ordinal))

        if self.per_kf_callback is not None:
            self._emit_per_kf_callback(count=1)

        if self.lc_frame_callback is not None:
            self._emit_lc_frame_callback(count=1)

    def _run_stream_step(
        self,
        img_cpu: torch.Tensor,
        kf_id: int,
        timestamp: float,
        raw_frame_idx: int,
        robust_motion: float,
        accepted_ordinal: int,
    ) -> None:
        """Run a single-frame stream-phase forward (KV cache append)."""
        x = img_cpu.unsqueeze(0).unsqueeze(0).to(
            self.device, non_blocking=True
        )  # [1,1,3,H,W]
        frame_in_window = len(self._cur_kf_ids)

        with self._throughput_cuda_span(
            "lmap_stream_gpu",
            frame_id=int(kf_id),
            window_id=self._window_id,
            frame_in_window=frame_in_window,
        ):
            out = self._forward_stream_frame(
                x,
                frame_in_window,
                frame_id=int(kf_id),
            )

        self.encoder.release_features([int(kf_id)])
        if self.shared_dino and self.encoder.lingbot_salad_head is not None:
            self.encoder._hook_lingbot_salad_descriptor = self.encoder._anchor_salad[
                int(kf_id)
            ].unsqueeze(0)

        self._retain_stream_frame(
            out,
            img_cpu,
            kf_id,
            timestamp,
            raw_frame_idx,
            robust_motion,
            frame_in_window,
            accepted_ordinal,
        )

    # ------------------------------------------------------------------ #
    # Trial-write probe API for in-model keyframe gating.
    # ------------------------------------------------------------------ #

    @property
    def phase(self) -> str:
        """``"scale"`` while the burst buffer fills, ``"stream"`` afterwards."""
        return self._phase

    def last_committed_image(self) -> Optional[torch.Tensor]:
        """CPU fp32 ``[3, H, W]`` of the most recently accepted frame.

        Valid in both phases (scale-buffered frames count — they are
        accepted by construction). None before the first accepted frame.
        """
        return self._tail_images[-1] if self._tail_images else None

    def last_committed_state(self) -> tuple[np.ndarray, torch.Tensor]:
        """(pose_enc ``[9]`` np, depth ``[H, W]`` device tensor) of the last
        committed kf, in the CURRENT window's gauge.

        The analytic gate composes probe-relative motion against this —
        both sides live in the same window-local frame, so the relative
        pose is gauge-consistent even right after a window rollover (the
        re-burst re-declared the overlap kfs in the new gauge).
        """
        if not self._cur_pose_enc or not self._cur_depth:
            raise RuntimeError(
                "no committed kf with depth in the current window yet"
            )

        pose_enc = (
            self._cur_pose_enc[-1][0, -1].detach().float().cpu().numpy()
            .astype(np.float32, copy=False)
        )
        depth = self._cur_depth[-1][0, -1, ..., 0].detach()

        return pose_enc, depth

    @torch.no_grad()
    def probe_stream_step(
        self,
        image: torch.Tensor,
        *,
        frame_id: Optional[int] = None,
    ) -> ProbeResult:
        """Trial-write one raw frame: forward now, commit/reject later.

        The frame's K/V land in the ring slab's next slot and the manager's
        device frame pointer advances (position encoding, write indices and
        seqused all derive from that one counter, so commit needs no further
        cache append and reject restores the saved cache counters). Exactly one
        probe may be outstanding at a time; scale-phase frames commit
        structurally through :meth:`feed` and must not be probed.
        """
        if self._failed_scratch_rollover is not None:
            raise RuntimeError("drain the failed scratch rollover first")

        if self._phase != "stream":
            raise RuntimeError(
                "probe_stream_step is only valid in stream phase; "
                "scale-phase frames commit structurally via feed()"
            )

        if self._outstanding_probe is not None and not self._outstanding_probe.consumed:
            raise RuntimeError(
                "another probe is outstanding — commit or reject it first "
                "(the graph path's static token/output buffers hold only the "
                "latest replay)"
            )

        agg = getattr(self.model, "aggregator", None)
        mgr = getattr(agg, "static_kv_manager", None) if agg is not None else None
        if mgr is None:
            raise RuntimeError(
                "probe_stream_step requires the static-KV backend "
                "(static KV); the dynamic KV path has no "
                "rollback support"
            )

        if (
            self.scratch_rollover_layout is not None
            and self._phase == "stream"
            and len(self._cur_kf_ids) == self.window_size
        ):
            self._validate_scratch_cache_state(mgr)

        if self.scratch_rollover_layout is not None and frame_id is None:
            raise ValueError("scratch rollover probe requires canonical frame_id")

        img_cpu = self._normalize_image(image)
        if self.shared_dino:
            if frame_id is None:
                raise ValueError("shared-DINO probe requires canonical frame_id")

            self.encoder.encode_frame(img_cpu, int(frame_id))

        frame_in_window = len(self._cur_kf_ids)
        saved_counters = [
            (holder, holder._frame_idx.clone(), int(holder._frame_count))
            for holder in self._stream_state_holders(mgr)
        ]
        saved_total_frames = int(getattr(agg, "total_frames_processed", 0))

        x = img_cpu.unsqueeze(0).unsqueeze(0).to(self.device, non_blocking=True)

        with self._throughput_cuda_span(
            "lmap_probe_gpu",
            frame_id=None if frame_id is None else int(frame_id),
            window_id=self._window_id,
            frame_in_window=frame_in_window,
        ):
            out = self._forward_stream_frame(
                x,
                frame_in_window,
                frame_id=None if frame_id is None else int(frame_id),
            )

        # Move the hook scratch into the probe: a rejected probe must not
        # leak its descriptor into the next committed frame's collector.
        if self.shared_dino:
            assert frame_id is not None
            lingbot_salad_descriptor = self.encoder.take_pending_salad(int(frame_id))
        else:
            lingbot_salad_descriptor = self.encoder._hook_lingbot_salad_descriptor
            self.encoder._hook_lingbot_salad_descriptor = None

        pose_enc = (
            out["pose_enc"][0, 0].detach().float().cpu().numpy()
            .astype(np.float32, copy=False)
        )
        depth = out.get("depth")
        depth_hw = depth[0, 0, ..., 0].detach() if depth is not None else None
        confidence = out.get("depth_conf")
        confidence_hw = (
            confidence[0, 0].detach() if confidence is not None else None
        )

        probe = ProbeResult(
            pose_enc=pose_enc,
            depth_hw=depth_hw,
            confidence_hw=confidence_hw,
            frame_id=None if frame_id is None else int(frame_id),
            phase=self._phase,
            frame_in_window=frame_in_window,
            out=out,
            img_cpu=img_cpu,
            lingbot_salad_descriptor=lingbot_salad_descriptor,
            saved_counters=saved_counters,
            saved_total_frames=saved_total_frames,
        )
        self._outstanding_probe = probe
        return probe

    def _stream_state_holders(self, mgr) -> list:
        """Every object whose frame counters advance per stream forward.

        Exactly two exist: the aggregator's patch/special KV manager and
        the camera head's per-frame token cache (present on the static
        path from the first scale burst onward). Both expose the same
        ``_frame_idx`` (device tensor) + ``_frame_count`` (eager shadow)
        surface, refreshed table-driven at begin_frame — so a probe
        rollback is a pointer restore on each.
        """
        holders = [mgr]
        cam_cache = getattr(
            getattr(self.model, "camera_head", None), "kv_cache", None
        )
        if cam_cache is not None and hasattr(cam_cache, "_frame_idx"):
            holders.append(cam_cache)

        return holders

    def _consume_probe(self, probe: ProbeResult) -> None:
        if probe.consumed:
            raise RuntimeError("probe already committed or rejected")

        if self._outstanding_probe is not probe:
            raise RuntimeError("probe is not the current outstanding trial write")

        probe.consumed = True
        self._outstanding_probe = None

    def _validate_declared_scratch_capacities(self) -> None:
        """Reject a model whose declared caches cannot hold a scratch probe."""
        assert self.scratch_rollover_layout is not None
        required = self.scratch_rollover_layout.static_cache_capacity_frames
        aggregator = getattr(self.model, "aggregator", None)
        camera_head = getattr(self.model, "camera_head", None)
        manager = getattr(aggregator, "static_kv_manager", None)
        camera_cache = getattr(camera_head, "kv_cache", None)
        declarations = (
            (
                "aggregator",
                getattr(
                    aggregator,
                    "static_kv_window_frames",
                    getattr(manager, "window_frames", None),
                ),
            ),
            (
                "camera",
                getattr(
                    camera_head,
                    "static_kv_window_frames",
                    getattr(camera_cache, "window_frames", None),
                ),
            ),
        )

        for owner, capacity in declarations:
            if capacity is None:
                raise ValueError(
                    f"scratch rollover requires a declared {owner} cache capacity"
                )

            if int(capacity) < required:
                raise ValueError(
                    f"declared {owner} cache capacity is smaller than the "
                    f"scratch layout: {int(capacity)} < {required}"
                )

    def _validate_scratch_cache_state(self, mgr) -> None:
        """Check both materialized caches before writing the scratch slot."""
        assert self.scratch_rollover_layout is not None
        holders = self._stream_state_holders(mgr)
        if len(holders) != 2:
            raise RuntimeError(
                "scratch rollover requires aggregator and camera cache owners"
            )

        required = self.scratch_rollover_layout.static_cache_capacity_frames
        for holder in holders:
            capacity = int(getattr(holder, "window_frames", 0))
            if capacity < required:
                raise RuntimeError(
                    "materialized static cache is smaller than the declared "
                    f"scratch capacity: {capacity} < {required}"
                )

            frame_idx = int(holder._frame_idx.item())
            if frame_idx != self.window_size:
                raise RuntimeError(
                    "full-window cache counter mismatch: "
                    f"{frame_idx} != {self.window_size}"
                )

    def _validate_probe_for_resolution(
        self,
        probe: ProbeResult,
        *,
        expected_phase: str,
        expected_frame_id: Optional[int],
    ) -> None:
        """Validate identity and the one-frame counter advance transaction."""
        if probe.consumed:
            raise RuntimeError("probe already committed or rejected")

        if self._outstanding_probe is not probe:
            raise RuntimeError("probe is not the current outstanding trial write")

        if self._phase != expected_phase or probe.phase != expected_phase:
            raise RuntimeError(
                f"probe phase mismatch: probe={probe.phase}, current={self._phase}, "
                f"expected={expected_phase}"
            )

        if (
            (self.shared_dino or self.scratch_rollover_layout is not None)
            and probe.frame_id != expected_frame_id
        ):
            raise ValueError(
                f"probe frame_id {probe.frame_id} does not match commit "
                f"{expected_frame_id}"
            )

        committed_count = len(self._cur_kf_ids)
        if committed_count != probe.frame_in_window:
            raise RuntimeError(
                "stale probe: another frame was committed since this probe ran"
            )

        mgr = getattr(self.model.aggregator, "static_kv_manager", None)
        current_holders = self._stream_state_holders(mgr)
        saved_holders = [entry[0] for entry in probe.saved_counters]
        if current_holders != saved_holders:
            raise RuntimeError("probe cache-owner identity changed")

        for holder, frame_idx_snap, frame_count_snap in probe.saved_counters:
            saved_idx = int(frame_idx_snap.item())
            current_idx = int(holder._frame_idx.item())
            if saved_idx != probe.frame_in_window or current_idx != saved_idx + 1:
                raise RuntimeError(
                    "probe cache counters do not describe one trial write: "
                    f"saved={saved_idx}, current={current_idx}, "
                    f"committed={probe.frame_in_window}"
                )

            current_count = int(holder._frame_count)
            if current_count not in (frame_count_snap, frame_count_snap + 1):
                raise RuntimeError(
                    "probe eager cache counter changed by more than one frame"
                )

    def _rollback_probe(self, probe: ProbeResult) -> None:
        for holder, frame_idx_snap, frame_count_snap in probe.saved_counters:
            holder._frame_idx.copy_(frame_idx_snap)
            holder._frame_count = frame_count_snap
        self.model.aggregator.total_frames_processed = probe.saved_total_frames

        if probe.frame_id is not None:
            self.encoder.release_features([probe.frame_id], accepted=False)

        self._consume_probe(probe)

    def _rollback_failed_probe(self, probe: ProbeResult) -> None:
        if self._outstanding_probe is probe and not probe.consumed:
            self._rollback_probe(probe)

    @torch.no_grad()
    def reject_probe(self, probe: ProbeResult) -> None:
        """Roll the trial write back; the next probe overwrites the slot."""
        self._validate_probe_for_resolution(
            probe,
            expected_phase=probe.phase,
            expected_frame_id=probe.frame_id,
        )

        self._rollback_probe(probe)

    @torch.no_grad()
    def commit_probe(
        self,
        probe: ProbeResult,
        kf_id: int,
        timestamp: float = 0.0,
        raw_frame_idx: int = -1,
        robust_motion: float = 0.0,
        accepted_ordinal: Optional[int] = None,
    ) -> Optional[Window]:
        """Keep the trial write and run the normal retention tail.

        Mirrors :meth:`feed`'s stream branch (tail bookkeeping + retention +
        window rollover); the forward itself already happened at probe time.
        ``robust_motion`` carries the production projective-flow gate value.
        """
        try:
            self._validate_probe_for_resolution(
                probe,
                expected_phase="stream",
                expected_frame_id=int(kf_id),
            )
        except Exception:
            self._rollback_failed_probe(probe)
            raise

        if (
            self.scratch_rollover_layout is not None
            and len(self._cur_kf_ids) == self.window_size
        ):
            return self._commit_scratch_rollover(
                probe,
                kf_id=int(kf_id),
                timestamp=float(timestamp),
                raw_frame_idx=int(raw_frame_idx),
                robust_motion=float(robust_motion),
                accepted_ordinal=int(
                    kf_id if accepted_ordinal is None else accepted_ordinal
                ),
            )

        if self.shared_dino:
            self.encoder.accept_salad(int(kf_id), probe.lingbot_salad_descriptor)

        self._consume_probe(probe)

        img_cpu = probe.img_cpu
        robust_motion_f = float(robust_motion)

        # Rolling image tail (mirrors feed()).
        self._tail_images.append(img_cpu)
        self._tail_kf_ids.append(int(kf_id))
        self._tail_timestamps.append(float(timestamp))
        self._tail_raw_idx.append(int(raw_frame_idx))
        self._tail_robust_motion.append(robust_motion_f)
        ordinal = int(kf_id if accepted_ordinal is None else accepted_ordinal)
        self._tail_accepted_ordinals.append(ordinal)

        # Hand the probe's descriptor back to the collector.
        if self.shared_dino and self.encoder.lingbot_salad_head is not None:
            self.encoder._hook_lingbot_salad_descriptor = self.encoder._anchor_salad[
                int(kf_id)
            ].unsqueeze(0)
        elif not self.shared_dino:
            self.encoder._hook_lingbot_salad_descriptor = probe.lingbot_salad_descriptor

        self.encoder.release_features([int(kf_id)])

        self._retain_stream_frame(
            probe.out,
            img_cpu,
            int(kf_id),
            float(timestamp),
            int(raw_frame_idx),
            robust_motion_f,
            probe.frame_in_window,
            ordinal,
        )
        self._release_unused_retrieval_features()

        if (
            len(self._cur_kf_ids) >= self.window_size
            and self.scratch_rollover_layout is None
        ):
            win = self._build_window()
            self._roll_to_next_window()
            return win
        return None

    def _commit_scratch_rollover(
        self,
        probe: ProbeResult,
        *,
        kf_id: int,
        timestamp: float,
        raw_frame_idx: int,
        robust_motion: float,
        accepted_ordinal: int,
    ) -> Window:
        """Publish the full old window, then recompute overlap plus one new anchor."""
        assert self.scratch_rollover_layout is not None
        overlap = self.overlap_keyframes
        old_tail_ids = list(self._tail_kf_ids)
        if len(old_tail_ids) != overlap:
            raise RuntimeError(
                f"scratch rollover needs {overlap} replay owners, "
                f"got {len(old_tail_ids)}"
            )

        try:
            old_window = self._build_window()
        except Exception:
            self._rollback_probe(probe)
            raise

        replay_images = list(self._tail_images)
        replay_timestamps = list(self._tail_timestamps)
        replay_raw_idx = list(self._tail_raw_idx)
        replay_motion = list(self._tail_robust_motion)
        replay_ordinals = list(self._tail_accepted_ordinals)

        try:
            if self.shared_dino:
                self.encoder.accept_salad(kf_id, probe.lingbot_salad_descriptor)

            self._prev_tail_kf_ids = old_tail_ids
            self._window_id += 1
            self._reset_cur_collectors()
            self._scale_buf_images = replay_images + [probe.img_cpu]
            self._scale_buf_kf_ids = old_tail_ids + [kf_id]
            self._scale_buf_timestamps = replay_timestamps + [timestamp]
            self._scale_buf_raw_idx = replay_raw_idx + [raw_frame_idx]
            self._scale_buf_robust_motion = replay_motion + [robust_motion]
            self._scale_buf_accepted_ordinals = replay_ordinals + [accepted_ordinal]
            self._scale_replay_prefix_count = overlap
            self._phase = "scale"

            self._run_scale_phase()
        except Exception as exc:
            self._record_failed_scratch_rollover(
                old_window=old_window,
                probe=probe,
                accepted_frame_id=kf_id,
                cause=exc,
            )
            raise RuntimeError(
                "scratch rollover successor was not committed; call "
                "drain_scratch_rollover() to recover the old window"
            ) from exc

        self._consume_probe(probe)

        self._tail_images.append(probe.img_cpu)
        self._tail_kf_ids.append(kf_id)
        self._tail_timestamps.append(timestamp)
        self._tail_raw_idx.append(raw_frame_idx)
        self._tail_robust_motion.append(robust_motion)
        self._tail_accepted_ordinals.append(accepted_ordinal)
        self._release_unused_retrieval_features()

        return old_window

    def _release_unused_retrieval_features(self) -> None:
        """Keep only retrieval inputs that a later scale burst can replay.

        Call after successful output collection and callback handoff. Deferred
        LC callbacks own their token copies independently of the encoder cache.
        """
        if not self.shared_dino:
            return

        retained_ids = set(self._tail_kf_ids) | set(self._scale_buf_kf_ids)
        for frame_id in tuple(self.encoder._anchor_salad):
            if frame_id not in retained_ids:
                del self.encoder._anchor_salad[frame_id]

    def _record_failed_scratch_rollover(
        self,
        *,
        old_window: Window,
        probe: ProbeResult,
        accepted_frame_id: int,
        cause: Exception,
    ) -> None:
        """Keep the old formal window deliverable after successor failure."""
        if self.shared_dino:
            self.encoder._anchor_salad.pop(int(accepted_frame_id), None)
            self.encoder.release_features([accepted_frame_id], accepted=False)

        if self._outstanding_probe is probe and not probe.consumed:
            self._consume_probe(probe)

        try:
            if hasattr(self.model, "clean_kv_cache"):
                self.model.clean_kv_cache()
        except Exception:  # noqa: BLE001
            logger.exception("failed to clean cache after scratch rollover failure")

        self._reset_cur_collectors()

        self._scale_buf_images.clear()
        self._scale_buf_kf_ids.clear()
        self._scale_buf_timestamps.clear()
        self._scale_buf_raw_idx.clear()
        self._scale_buf_robust_motion.clear()
        self._scale_buf_accepted_ordinals.clear()
        self._prev_tail_kf_ids = None
        self._scale_replay_prefix_count = 0
        self._window_id = old_window.window_id + 1
        self._phase = "scale"

        self._failed_scratch_rollover = ScratchDrainResult(
            state="rollover_failed",
            window=old_window,
            diagnostic=(
                f"accepted_frame_id={accepted_frame_id}; successor not "
                f"committed: {type(cause).__name__}: {cause}"
            ),
        )

    def _emit_per_kf_callback(self, count: int, batch_offset: int = 0) -> None:
        """Fire ``self.per_kf_callback`` once per just-committed kf.

        Read the current output batch starting at ``batch_offset`` and
        associate it with the last ``count`` committed identities. Include
        depth and confidence only when ``emit_depth_in_callback`` is True.
        The payload contains CPU NumPy arrays and reuses retained raw images.

        Scale and stream retention invoke this callback. ``batch_offset``
        skips replayed overlap entries in a mixed scale burst. Exceptions
        are logged here; the frontend adapter records its own errors and
        raises them after the producer returns.
        """
        if self.per_kf_callback is None:
            return

        last_pose_enc = self._cur_pose_enc[-1]  # [1, count, 9]
        last_depth = (
            self._cur_depth[-1]
            if self.emit_depth_in_callback and self._cur_depth
            else None
        )                                       # [1, count, H, W, 1]
        last_depth_conf = (
            self._cur_depth_conf[-1]
            if self.emit_depth_in_callback and self._cur_depth_conf
            else None
        )                                       # [1, count, H, W]
        last_images = (
            self._cur_preprocessed_images[-1]
            if self._cur_preprocessed_images else None
        )                                       # [count, 3, H, W]
        scale_outputs = self._scale_outputs_cpu() if self._phase == "scale" else None

        # kf_id/timestamp/raw_frame_idx are stored in Python lists and were
        # extended right before this helper fires, so the last ``count``
        # entries correspond to the just-committed frames.
        for i in range(count):
            batch_i = batch_offset + i
            if scale_outputs is not None:
                pose_enc_np = scale_outputs["pose_enc"][batch_i].copy()
            else:
                pose_enc_np = (
                    last_pose_enc[0, batch_i].detach().float().cpu().numpy()
                    .astype(np.float32, copy=False)
                )

            payload: PerKfPayload = {
                "kf_id": int(self._cur_kf_ids[-count + i]),
                "raw_frame_idx": int(self._cur_raw_idx[-count + i]),
                "timestamp": float(self._cur_timestamps[-count + i]),
                "pose_enc_local": pose_enc_np,
                "depth": None,
                "depth_conf": None,
                "preprocessed_image": (
                    None
                    if last_images is None
                    else np.ascontiguousarray(
                        last_images[batch_i].numpy(), dtype=np.float32,
                    )
                ),
            }
            if last_depth is not None:
                if scale_outputs is not None:
                    payload["depth"] = scale_outputs["depth"][batch_i].copy()
                else:
                    payload["depth"] = (
                        last_depth[0, batch_i, ..., 0]
                        .detach().to(torch.float16).cpu().numpy()
                    )

            if last_depth_conf is not None:
                if scale_outputs is not None:
                    payload["depth_conf"] = scale_outputs["depth_conf"][batch_i].copy()
                else:
                    payload["depth_conf"] = (
                        last_depth_conf[0, batch_i]
                        .detach().to(torch.float16).cpu().numpy()
                    )

            try:
                self.per_kf_callback(payload)
            except Exception:  # noqa: BLE001
                # Log callback failures here; the frontend adapter captures
                # its errors and propagates them outside this callback boundary.
                logger.exception("per_kf_callback raised; continuing")

    def _emit_lc_frame_callback(self, count: int, batch_offset: int = 0) -> None:
        """Publish just-committed keyframes without waiting for a Window.

        Callback failures propagate to the producer. Publish the first scale
        burst in order. At rollover skip replayed overlap entries and publish
        only newly accepted owners. Deferred aggregation hands off readonly
        L17 tokens; otherwise the handoff contains a completed descriptor.
        """
        if self.lc_frame_callback is None:
            return

        if not self._cur_lingbot_salad_descriptors:
            raise RuntimeError("retrieval SALAD descriptor missing for LC observation")

        if not self._cur_preprocessed_images:
            raise RuntimeError("preprocessed image missing for LC observation")

        descriptors = self._cur_lingbot_salad_descriptors[-1]
        images = self._cur_preprocessed_images[-1]
        pose_enc_batch = (
            self._scale_outputs_cpu()["pose_enc"]
            if self._phase == "scale"
            else self._cur_pose_enc[-1][0].detach().float().cpu().numpy()
        )
        batch_end = batch_offset + count
        if descriptors.shape[0] < batch_end or images.shape[0] < batch_end:
            raise RuntimeError(
                "LC observation batch mismatch: "
                f"descriptors={tuple(descriptors.shape)}, "
                f"images={tuple(images.shape)}, offset={batch_offset}, "
                f"count={count}"
            )

        first_local_idx = len(self._cur_kf_ids) - count
        for offset in range(count):
            batch_i = batch_offset + offset
            kf_id = int(self._cur_kf_ids[first_local_idx + offset])
            image_hw = (
                int(images[batch_i].shape[-2]),
                int(images[batch_i].shape[-1]),
            )
            deferred = bool(
                getattr(self.encoder.lingbot_salad_head, "deferred_aggregation", False)
            )
            captured = np.ascontiguousarray(descriptors[batch_i].numpy(), dtype=np.float32)
            tokens = None
            if deferred:
                tokens = captured.reshape(
                    -1,
                    self.encoder.lingbot_salad_head.num_channels,
                ).copy()
                tokens.setflags(write=False)

            observation = LCFrameObservation(
                accepted_ordinal=int(
                    self._cur_accepted_ordinals[first_local_idx + offset]
                ),
                frame_id=kf_id,
                raw_frame_idx=int(
                    self._cur_raw_idx[first_local_idx + offset]
                ),
                timestamp=float(
                    self._cur_timestamps[first_local_idx + offset]
                ),
                frontend_window_id=int(self._window_id),
                frontend_local_idx=int(first_local_idx + offset),
                salad_descriptor=np.empty(0, dtype=np.float32) if deferred else captured,
                salad_tokens=tokens,
                preprocessed_image=np.ascontiguousarray(
                    images[batch_i].numpy(), dtype=np.float32,
                ),
                intrinsics=_intrinsics_from_pose_fov(
                    pose_enc_batch[batch_i],
                    image_hw,
                ),
            )

            self.lc_frame_callback(observation)

    def _collect_frame_outputs(self, out: dict, count: int) -> None:
        """Detach + retain the model outputs we care about.

        Drain retrieval scratch into the current callback batch. On the
        shared-DINO path it is populated from accepted encoding results;
        direct-model graph replay restores the captured scratch explicitly.
        Raw input images are retained separately by ``_cache_preprocessed``.
        """
        self._cur_pose_enc.append(out["pose_enc"].detach())
        if "depth" in out and out["depth"] is not None:
            self._cur_depth.append(out["depth"].detach())
        if "depth_conf" in out and out["depth_conf"] is not None:
            self._cur_depth_conf.append(out["depth_conf"].detach())

        if self.encoder._hook_lingbot_salad_descriptor is not None:
            descriptor = self.encoder._hook_lingbot_salad_descriptor
            if descriptor.shape[0] != count:
                descriptor = descriptor.reshape(count, -1)

            self._cur_lingbot_salad_descriptors[:] = [descriptor.float().to("cpu")]
            self.encoder._hook_lingbot_salad_descriptor = None

    def _cache_preprocessed(self, imgs_cpu: torch.Tensor) -> None:
        """Retain the latest ``[count, 3, H, W]`` fp32 [0, 1] CPU input batch.
        The bounded overlap tail owns replay images. No-op when
        ``capture_preprocessed_images`` is False.
        """
        if not self.capture_preprocessed_images:
            return

        self._cur_preprocessed_images[:] = [imgs_cpu.contiguous()]

    # ------------------------------------------------------------------ #
    # Window assembly + rollover
    # ------------------------------------------------------------------ #

    def _build_window(self) -> Window:
        """Finalize window identity and overlap without exporting geometry."""
        profile_enabled = bool(
            getattr(self._throughput_profiler, "enabled", False)
        )
        profile_started = time.perf_counter() if profile_enabled else 0.0

        n = sum(batch.shape[1] for batch in self._cur_pose_enc)
        # Ordinary rollover and scratch rollover assemble full windows;
        # flush and scratch drain may assemble a completed partial window.
        assert self.num_scale_frames <= n <= self.window_size, (
            f"window has {n} frames, expected in [{self.num_scale_frames}, "
            f"{self.window_size}]"
        )

        # --- overlap_kf_local_in_prev / overlap_kf_local_in_curr ---
        # Match by stable kf_id; the first overlap_keyframes of THIS window
        # should equal the last overlap_keyframes of the previous window.
        overlap_kf_local_in_prev: Optional[list[int]] = None
        overlap_kf_local_in_curr: Optional[list[int]] = None
        if self._prev_tail_kf_ids is not None:
            prev_tail_len = len(self._prev_tail_kf_ids)
            assert prev_tail_len == self.overlap_keyframes
            curr_head_ids = self._cur_kf_ids[: self.overlap_keyframes]
            for k in range(self.overlap_keyframes):
                if self._prev_tail_kf_ids[k] != curr_head_ids[k]:
                    raise RuntimeError(
                        "overlap kf_id mismatch at k={}: prev_tail={} curr_head={}"
                        .format(k, self._prev_tail_kf_ids[k], curr_head_ids[k])
                    )

            prev_overlap_start = self.window_size - self.overlap_keyframes
            overlap_kf_local_in_prev = list(
                range(prev_overlap_start, prev_overlap_start + self.overlap_keyframes)
            )
            overlap_kf_local_in_curr = list(range(self.overlap_keyframes))

        timestamps = list(self._cur_timestamps)
        win = Window(
            window_id=self._window_id,
            timestamp_start=float(timestamps[0]),
            timestamp_end=float(timestamps[-1]),
            slam_kf_global_ids=list(self._cur_kf_ids),
            slam_kf_timestamps=timestamps,
            raw_frame_indices=list(self._cur_raw_idx),
            overlap_kf_local_in_prev=overlap_kf_local_in_prev,
            overlap_kf_local_in_curr=overlap_kf_local_in_curr,
            robust_motion=list(self._cur_robust_motion),
        )

        if profile_enabled:
            self._throughput_profiler.record(
                "window_build_wall",
                time.perf_counter() - profile_started,
                window_id=self._window_id,
                frame_count=int(n),
            )

        return win

    def _roll_to_next_window(self) -> None:
        """Reset per-window state and re-prime the scale phase from the tail."""
        # Snapshot the tail kf_ids BEFORE we mutate state — these are the
        # kf_ids that should appear at the head of the next window's
        # overlap region.
        self._prev_tail_kf_ids = list(self._tail_kf_ids)

        self._window_id += 1
        self._reset_cur_collectors()

        # Seed scale buffer from the tail. With overlap == num_scale_frames the
        # tail already has exactly the right count.
        self._scale_buf_images = list(self._tail_images)
        self._scale_buf_kf_ids = list(self._tail_kf_ids)
        self._scale_buf_timestamps = list(self._tail_timestamps)
        self._scale_buf_raw_idx = list(self._tail_raw_idx)
        self._scale_buf_robust_motion = list(self._tail_robust_motion)
        self._scale_buf_accepted_ordinals = list(
            self._tail_accepted_ordinals
        )

        self._phase = "scale"
        self._scale_replay_prefix_count = self.num_scale_frames
        if len(self._scale_buf_images) >= self.num_scale_frames:
            # Eager scale phase: caller's next feed lands directly in stream.
            self._run_scale_phase()

    def _reset_cur_collectors(self) -> None:
        self._scale_cpu_outputs = None
        self._cur_pose_enc.clear()
        self._cur_depth.clear()
        self._cur_depth_conf.clear()
        self._cur_lingbot_salad_descriptors.clear()
        self._cur_preprocessed_images.clear()
        self._cur_kf_ids.clear()
        self._cur_timestamps.clear()
        self._cur_raw_idx.clear()
        self._cur_robust_motion.clear()
        self._cur_accepted_ordinals.clear()


@dataclass
class Window:
    """Committed window identities and their overlap transaction metadata.

    Geometry, images and retrieval observations are handed off per keyframe.
    This value marks window completion and verifies the physical overlap.
    """

    window_id: int
    timestamp_start: float
    timestamp_end: float
    slam_kf_global_ids: list[int]
    slam_kf_timestamps: list[float]
    raw_frame_indices: list[int]

    # Previous indices begin at window_size - overlap_keyframes; current
    # indices begin at zero and identify the same physical keyframes.
    overlap_kf_local_in_prev: Optional[list[int]] = None
    overlap_kf_local_in_curr: Optional[list[int]] = None
    robust_motion: list[float] = field(default_factory=list)
