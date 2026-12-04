"""Anchor decisions and backend publication for the selected LMap runtime."""

from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from types import MappingProxyType
import time
from typing import Callable, Mapping

import numpy as np
import torch

from map2slam.inference.lingbot import pose_enc_to_K
from map2slam.inference.lingbot import pose_enc_to_se3
from map2slam.runtime.devices import SerializedGpuStages
from map2slam.tracking.geometry import (
    DenseInverseDepthInitialization,
    ANCHOR_MOTION_THRESHOLD,
    apply_sim3,
    pose_c2a,
    projective_mean_flow,
    selects_anchor,
)
from map2slam.tracking.window import ProbeResult, WindowProducer
from map2slam.tracking.geometry import _intrinsics_from_pose_fov
from map2slam.tracking.window import ScratchRolloverLayout
from map2slam.scene.features import FeatureStore
from map2slam.scene.frame import AnchorLink
from map2slam.scene.frame import Frame
from map2slam.scene.frame import LCFrameObservation
from map2slam.tracking.window import Window

from map2slam.tracking.geometry import (
    estimate_overlap_log_scale,
    initialize_additive_inverse_depth,
)
from map2slam.scene.geometry import SimilarityGraphEdge
from map2slam.scene.geometry import unit_relative_similarity


@dataclass(frozen=True)
class FrontendAdapterTelemetry:
    anchor_frames: int
    finalized_anchor_frames: int
    non_anchor_frames: int
    formal_windows: int
    sequential_revision: int
    overlap_pose_revisions: int
    drained_state: str | None


class OnlineFrontendAdapter:
    """Own anchor decisions and publish frontend observations to the backend.

    The adapter owns no image reader and does not reproduce the producer's
    rollover state machine. Datasets read, resize and preprocess images;
    the caller supplies those in-memory tensors. The producer owns model
    normalization, shared-DINO/LMap execution and probe/commit/rollback.
    """

    def __init__(
        self,
        *,
        producer: WindowProducer,
        feature_store: FeatureStore,
        window_layout: ScratchRolloverLayout,
        trajectory_backend,
        initial_anchor_id: int,
        sequential_sigmas_gtsam_order: np.ndarray,
        sequential_source_identity: str,
        anchor_image_sink: Callable[[int, np.ndarray], None] | None = None,
        diagnostics_callback: Callable[..., object] | None = None,
        capture_anchor_timestamps: bool = False,
        pose_only_nonanchors: bool = False,
        gpu_stages: SerializedGpuStages | None = None,
    ) -> None:
        self.producer = producer
        self.feature_store = feature_store
        self.window_layout = window_layout
        self.trajectory_backend = trajectory_backend
        self.gpu_stages = gpu_stages
        self.pose_only_nonanchors = bool(pose_only_nonanchors)
        self._initial_anchor_id = int(initial_anchor_id)
        self._sequential_source_identity = str(sequential_source_identity)
        self._sequential_sigmas = np.asarray(
            sequential_sigmas_gtsam_order, dtype=np.float64
        ).copy()

        self._anchor_image_sink = anchor_image_sink
        self._diagnostics_callback = diagnostics_callback
        self._capture_anchor_timestamps = bool(capture_anchor_timestamps)
        self._diagnostic_frame_ids: set[int] = set()
        self._prepared_anchor_rgb: dict[int, np.ndarray] = {}

        self._anchor_ids: list[int] = []
        self._finalized_anchor_ids: list[int] = []
        self._finalized_anchor_set: set[int] = set()
        self._finalized_anchor_occurred_at: dict[int, float] | None = (
            {} if self._capture_anchor_timestamps else None
        )

        self._pending_anchor_ids: deque[int] = deque()
        self._pending_anchor_frames: dict[int, Frame] = {}
        self._pending_non_anchor_frames: dict[int, Frame] = {}
        self._pending_non_anchor_links: dict[int, AnchorLink] = {}
        self._pending_physical_ids: deque[int] = deque()
        self._pending_lc_observations: dict[int, LCFrameObservation] = {}

        self._sequential_edge_count = 0
        self._initial_pose_by_id: dict[int, np.ndarray] = {}
        self._lmap_observations: dict[int, Frame] = {}
        self._overlap_inverse_depth_by_id: dict[int, np.ndarray] = {}
        self._overlap_valid_by_id: dict[int, np.ndarray] = {}
        self._overlap_pose_revisions = 0
        self._window_alignments: dict[int, np.ndarray] = {}
        self._seen_window_ids: set[int] = set()
        self._previous_window_anchor_ids: tuple[int, ...] | None = None

        self._callback_error: BaseException | None = None
        self._non_anchor_frames = 0
        self._drained_state: str | None = None
        self._drained = False

        self._validate_and_bind()

    def _validate_and_bind(self) -> None:
        if self.trajectory_backend is None:
            raise ValueError("runtime frontend adapter requires an async backend")

        self._validate_common()

        if (
            self.producer.per_kf_callback is not None
            or self.producer.lc_frame_callback is not None
            or self.producer.encoder.encoded_frame_ids
        ):
            raise ValueError("async adapter must bind exclusive callbacks before tracking")

        self._sequential_revision = 0
        self._sequential_sigmas.setflags(write=False)
        self.producer.per_kf_callback = self._on_anchor_output
        if self.producer.encoder.lingbot_salad_head is not None:
            self.producer.lc_frame_callback = self._on_lc_observation

    def _validate_common(self) -> None:
        if self._initial_anchor_id < 0:
            raise ValueError("initial_anchor_id must be non-negative")

        if not self._sequential_source_identity:
            raise ValueError("sequential source identity must be non-empty")

        if (
            self._sequential_sigmas.shape != (7,)
            or not np.all(np.isfinite(self._sequential_sigmas))
            or np.any(self._sequential_sigmas <= 0.0)
        ):
            raise ValueError("sequential sigmas must be finite and positive [7]")

        if self.producer.scratch_rollover_layout != self.window_layout:
            raise ValueError("producer does not use the candidate scratch layout")

        if not self.producer.shared_dino:
            raise ValueError("runtime frontend adapter requires shared DINO")

        if self.producer.feature_store is not self.feature_store:
            raise ValueError("producer and candidate must share one projected store")

        if not self.producer.capture_preprocessed_images:
            raise ValueError("stored-input correspondence requires retained images")

    def process_frame(
        self,
        image: torch.Tensor,
        *,
        frame_id: int,
        timestamp: float,
        raw_frame_idx: int,
        accepted_ordinal: int,
        accept_anchor: bool,
        robust_motion: float = 0.0,
    ) -> Window | None:
        """Process one physical frame; scale-burst inputs must be anchors."""
        self._ensure_open()
        self._raise_callback_error()

        frame_id = int(frame_id)
        if self.producer.phase == "scale":
            if not accept_anchor:
                raise ValueError("scale-burst frames are structurally selected anchors")

            window = self.producer.feed(
                image,
                kf_id=frame_id,
                timestamp=timestamp,
                raw_frame_idx=raw_frame_idx,
                robust_motion=robust_motion,
                accepted_ordinal=accepted_ordinal,
            )
        else:
            probe = self.producer.probe_stream_step(image, frame_id=frame_id)
            if accept_anchor:
                window = self.producer.commit_probe(
                    probe,
                    kf_id=frame_id,
                    timestamp=timestamp,
                    raw_frame_idx=raw_frame_idx,
                    robust_motion=robust_motion,
                    accepted_ordinal=accepted_ordinal,
                )
            else:
                window = None
                try:
                    self._commit_non_anchor(
                        probe,
                        frame_id=frame_id,
                        timestamp=timestamp,
                    )
                finally:
                    self.producer.reject_probe(probe)

        self._raise_callback_error()
        if window is not None:
            self._commit_formal_window(window)

        return window

    def process_raw_frame(
        self,
        image: torch.Tensor,
        *,
        frame_id: int,
        timestamp: float,
        raw_frame_idx: int,
        anchor_motion_threshold: float = ANCHOR_MOTION_THRESHOLD,
        flow_stride: int = 8,
    ) -> tuple[bool, Window | None]:
        """Apply the shared production projective rule to one physical frame.

        The first scale block consists of consecutive raw seed anchors. Its
        joint forward supplies pose, depth, per-frame cameras and the KV cache.
        Subsequent frames use ordinary motion selection and scratch probes.
        """
        self._ensure_open()
        self._raise_callback_error()

        frame_id = int(frame_id)
        raw_frame_idx = int(raw_frame_idx)
        if self.producer.phase == "scale":
            seed_count = len(self.producer._scale_buf_kf_ids)
            if (
                seed_count == 0
                and not self._anchor_ids
                and frame_id != self._initial_anchor_id
            ):
                raise ValueError("first raw frame differs from the runtime seed")

            window = self.process_frame(
                image,
                frame_id=frame_id,
                timestamp=timestamp,
                raw_frame_idx=raw_frame_idx,
                accepted_ordinal=len(self._anchor_ids) + seed_count,
                accept_anchor=True,
            )
            return True, window

        probe = self.producer.probe_stream_step(image, frame_id=frame_id)
        try:
            reference_pose_enc, reference_depth = self.producer.last_committed_state()
            image_hw = tuple(map(int, reference_depth.shape[-2:]))

            flow = projective_mean_flow(
                reference_depth,
                pose_enc_to_K(reference_pose_enc, image_hw),
                pose_enc_to_se3(reference_pose_enc),
                pose_enc_to_se3(probe.pose_enc),
                K_cur=pose_enc_to_K(probe.pose_enc, image_hw),
                stride=int(flow_stride),
            )

            accept_anchor = selects_anchor(flow, anchor_motion_threshold)
        except BaseException:
            self.producer.reject_probe(probe)
            raise

        if accept_anchor:
            window = self.producer.commit_probe(
                probe,
                kf_id=frame_id,
                timestamp=timestamp,
                raw_frame_idx=raw_frame_idx,
                robust_motion=float(flow),
                accepted_ordinal=len(self._anchor_ids),
            )
        else:
            window = None
            try:
                self._commit_non_anchor(
                    probe,
                    frame_id=frame_id,
                    timestamp=timestamp,
                )
            finally:
                self.producer.reject_probe(probe)

        self._raise_callback_error()
        if window is not None:
            self._commit_formal_window(window)

        return bool(accept_anchor), window

    def drain(self, *, timeout: float | None = None):
        """Emit the terminal formal window, then drain accepted backend work."""
        if self._drained:
            raise RuntimeError("runtime frontend adapter is already drained")

        terminal_error: BaseException | None = self._callback_error
        try:
            with self.gpu_stages.stage() if self.gpu_stages is not None else nullcontext():
                result = self.producer.drain_scratch_rollover()

            self._drained_state = result.state
            if result.window is not None:
                self._commit_formal_window(result.window)

            if result.state in ("unresolved_probe", "rollover_failed"):
                terminal_error = RuntimeError(
                    "producer cannot drain cleanly: "
                    f"{result.state}: {result.diagnostic}"
                )
        except BaseException as exc:
            if terminal_error is None:
                terminal_error = exc

        try:
            self._finalize_all_pending_causal()
        except BaseException as exc:
            if terminal_error is None:
                terminal_error = exc

        try:
            output = self._drain_backend(timeout=timeout)
        except BaseException as exc:
            if terminal_error is not None:
                raise exc from terminal_error
            raise
        finally:
            self._drained = True
            self.producer.close()

        if terminal_error is not None:
            raise terminal_error

        return output

    def telemetry(self) -> FrontendAdapterTelemetry:
        return FrontendAdapterTelemetry(
            anchor_frames=len(self._anchor_ids),
            finalized_anchor_frames=len(self._finalized_anchor_ids),
            non_anchor_frames=self._non_anchor_frames,
            formal_windows=len(self._seen_window_ids),
            sequential_revision=self._sequential_revision,
            overlap_pose_revisions=self._overlap_pose_revisions,
            drained_state=self._drained_state,
        )

    @property
    def lmap_observations(self) -> Mapping[int, Frame]:
        """Latest loop-free pose/depth revision for each physical anchor."""
        return MappingProxyType(self._lmap_observations)

    def new_anchor_ids_since(self, cursor: int) -> tuple[int, ...]:
        """Return only backend-finalized anchors after a caller's prior cursor."""
        if cursor < 0 or cursor > len(self._finalized_anchor_ids):
            raise ValueError("anchor cursor is outside the finalized prefix")

        return tuple(self._finalized_anchor_ids[cursor:])

    def finalized_anchor_occurred_at(self, frame_id: int) -> float:
        """Return the monotonic time captured at causal anchor finalization."""
        if self._finalized_anchor_occurred_at is None:
            raise RuntimeError("anchor timestamp capture is disabled")

        try:
            return self._finalized_anchor_occurred_at[int(frame_id)]
        except KeyError as error:
            raise ValueError(f"anchor {frame_id} has not finalized") from error

    def take_prepared_anchor_rgb(self) -> dict[int, np.ndarray]:
        """Transfer RGB8 prepared while recording finalized anchor diagnostics."""
        prepared = self._prepared_anchor_rgb
        self._prepared_anchor_rgb = {}
        return prepared

    def _on_anchor_output(self, payload: dict[str, object]) -> None:
        if self._callback_error is not None:
            return

        try:
            self._commit_anchor_payload(payload)
        except BaseException as exc:
            self._callback_error = exc

    def _commit_anchor_payload(self, payload: dict[str, object]) -> None:
        frame_id = int(payload["kf_id"])
        if not self._anchor_ids and frame_id != self._initial_anchor_id:
            raise ValueError("first producer anchor differs from the runtime seed")

        if frame_id in self._initial_pose_by_id:
            raise ValueError(f"duplicate physical anchor callback {frame_id}")

        pose_enc = np.asarray(payload["pose_enc_local"], dtype=np.float64)
        depth_value = payload.get("depth")
        confidence_value = payload.get("depth_conf")
        if depth_value is None or confidence_value is None:
            raise RuntimeError("committed anchor lacks LMap depth/confidence")

        depth_local = np.asarray(depth_value)
        confidence = np.asarray(confidence_value)
        if confidence.shape != depth_local.shape:
            raise ValueError("LMap depth and confidence shapes differ")

        alignment = self._alignment_for_current_window()
        base_pose, base_depth = apply_sim3(
            pose_enc_to_se3(pose_enc), depth_local, alignment
        )

        frame = Frame(
            frame_id=frame_id,
            timestamp=float(payload["timestamp"]),
            is_anchor=True,
            pose_c2w=base_pose,
            intrinsics=self._camera_intrinsics(pose_enc, depth_local.shape),
            depth=np.asarray(base_depth, dtype=np.float32),
            confidence=np.asarray(confidence, dtype=np.float32),
        )

        self._lmap_observations[frame_id] = frame
        self._append_anchor(frame)
        self._anchor_ids.append(frame_id)
        self._initial_pose_by_id[frame_id] = base_pose.copy()
        self._initial_pose_by_id[frame_id].setflags(write=False)

        initialized_depth = initialize_additive_inverse_depth(depth_local)
        alignment_scale = float(np.cbrt(np.linalg.det(alignment[:3, :3])))
        self._overlap_inverse_depth_by_id[frame_id] = np.asarray(
            initialized_depth.inverse_depth / alignment_scale,
            dtype=np.float64,
        )
        self._overlap_valid_by_id[frame_id] = np.asarray(
            initialized_depth.valid_mask, dtype=bool
        )

        self._finalize_causal_prefix()

        image = payload.get("preprocessed_image")
        if image is None:
            raise RuntimeError("committed anchor lacks its preprocessed image")

        if self._anchor_image_sink is not None:
            self._anchor_image_sink(frame_id, image)

        prepared_rgb = self._emit_diagnostics(
            frame_id=frame_id,
            timestamp=float(payload["timestamp"]),
            image=image,
            depth=base_depth,
            confidence=confidence,
            retain_rgb=True,
        )
        if prepared_rgb is not None:
            self._prepared_anchor_rgb[frame_id] = prepared_rgb

    def _on_lc_observation(self, observation: LCFrameObservation) -> None:
        frame_id = int(observation.frame_id)
        if frame_id in self._finalized_anchor_set:
            self._publish_lc_observation(observation)
            return

        if frame_id not in self._pending_anchor_frames:
            raise ValueError("LC observation has no provisional tracking anchor")

        if frame_id in self._pending_lc_observations:
            raise ValueError("duplicate provisional LC observation")

        self._pending_lc_observations[frame_id] = observation

    def _commit_non_anchor(
        self,
        probe: ProbeResult,
        *,
        frame_id: int,
        timestamp: float,
    ) -> None:
        if not self._anchor_ids:
            raise RuntimeError("non-anchor publication has no causal anchor")

        if not self.pose_only_nonanchors and (
            probe.depth_hw is None or probe.confidence_hw is None
        ):
            raise RuntimeError("non-anchor probe lacks LMap depth/confidence")

        if self._diagnostics_callback is not None and (
            probe.depth_hw is None or probe.confidence_hw is None
        ):
            raise RuntimeError("non-anchor diagnostics lack LMap depth/confidence")

        alignment = self._alignment_for_current_window()
        if self.pose_only_nonanchors:
            pose, _ = apply_sim3(pose_enc_to_se3(probe.pose_enc), None, alignment)
            depth = confidence = None
            raster = tuple(map(int, probe.img_cpu.shape[-2:]))
        else:
            pose, depth = apply_sim3(
                pose_enc_to_se3(probe.pose_enc),
                probe.depth_hw.detach().to(torch.float16).cpu().numpy(),
                alignment,
            )
            confidence = probe.confidence_hw.detach().to(torch.float16).cpu().numpy()
            raster = depth.shape

        self._submit_non_anchor(
            frame_id=frame_id,
            timestamp=timestamp,
            anchor_id=self._anchor_ids[-1],
            pose=pose,
            depth=depth,
            confidence=confidence,
            intrinsics=self._camera_intrinsics(probe.pose_enc, raster),
        )

        if probe.depth_hw is not None and probe.confidence_hw is not None:
            alignment_scale = float(
                np.cbrt(np.linalg.det(alignment[:3, :3]))
            )
            self._emit_diagnostics(
                frame_id=frame_id,
                timestamp=timestamp,
                image=probe.img_cpu,
                depth=probe.depth_hw * alignment_scale,
                confidence=probe.confidence_hw,
            )

    def _emit_diagnostics(
        self,
        *,
        frame_id: int,
        timestamp: float,
        image,
        depth,
        confidence,
        retain_rgb: bool = False,
    ) -> np.ndarray | None:
        if frame_id in self._diagnostic_frame_ids:
            raise RuntimeError(f"duplicate physical-frame diagnostics {frame_id}")

        self._diagnostic_frame_ids.add(frame_id)

        if self._diagnostics_callback is None:
            return None

        try:
            arguments = (frame_id, timestamp, image, depth, confidence)
            prepared_rgb = (
                self._diagnostics_callback(*arguments, retain_rgb=True)
                if retain_rgb
                else self._diagnostics_callback(*arguments)
            )
            if not retain_rgb or prepared_rgb is None:
                return None

            prepared_rgb = np.asarray(prepared_rgb)
            if prepared_rgb.dtype != np.uint8 or (
                prepared_rgb.ndim != 3 or prepared_rgb.shape[2] != 3
            ):
                raise ValueError("prepared anchor RGB must be uint8 [H,W,3]")

            return prepared_rgb
        except Exception:
            # Visualization remains observational and cannot fail tracking.
            return None

    def _camera_intrinsics(self, pose_enc, image_hw):
        return _intrinsics_from_pose_fov(pose_enc, image_hw)

    def _submit_non_anchor(
        self,
        *,
        frame_id: int,
        timestamp: float,
        anchor_id: int,
        pose: np.ndarray,
        depth: np.ndarray | None,
        confidence: np.ndarray | None,
        intrinsics: np.ndarray,
    ) -> None:
        link = AnchorLink(
            frame_id,
            anchor_id,
            pose_c2a(pose, self._initial_pose_by_id[anchor_id]),
        )

        frame = Frame(
            frame_id=frame_id,
            timestamp=float(timestamp),
            is_anchor=False,
            pose_c2w=pose,
            intrinsics=intrinsics,
            depth=None if depth is None else np.asarray(depth, dtype=np.float32),
            confidence=(
                None if confidence is None else np.asarray(confidence, dtype=np.float32)
            ),
        )

        self._append_non_anchor_frame(frame, link)
        self._non_anchor_frames += 1

    def _append_anchor(self, frame: Frame) -> None:
        frame_id = int(frame.frame_id)
        if frame_id in self._pending_anchor_frames:
            raise ValueError("duplicate provisional anchor")

        self._pending_anchor_ids.append(frame_id)
        self._pending_anchor_frames[frame_id] = frame
        self._pending_physical_ids.append(frame_id)

        self.trajectory_backend.publish_provisional_frame(frame)

    def _append_lc(self, observation: LCFrameObservation) -> None:
        self.trajectory_backend.append_lc(observation)

    def _append_non_anchor_frame(self, frame: Frame, link: AnchorLink) -> None:
        frame_id = int(frame.frame_id)
        if frame_id in self._pending_non_anchor_frames:
            raise ValueError("duplicate provisional non-anchor")

        self._pending_non_anchor_frames[frame_id] = frame
        self._pending_non_anchor_links[frame_id] = link
        self._pending_physical_ids.append(frame_id)

        self.trajectory_backend.publish_provisional_frame(frame, link=link)

        self._flush_finalized_physical_prefix()

    def _publish_lc_observation(self, observation: LCFrameObservation) -> None:
        self._append_lc(observation)

    def _make_sequential_edge(
        self,
        predecessor_id: int,
        frame_id: int,
    ) -> SimilarityGraphEdge:
        return SimilarityGraphEdge(
            first_frame_id=int(predecessor_id),
            second_frame_id=int(frame_id),
            measurement=unit_relative_similarity(
                self._initial_pose_by_id[int(predecessor_id)],
                self._initial_pose_by_id[int(frame_id)],
            ),
            sigmas_gtsam_order=self._sequential_sigmas,
            edge_class="sequential",
            owner=f"lmap-sequential:{int(predecessor_id)}:{int(frame_id)}",
            source_identity=self._sequential_source_identity,
        )

    def _finalize_anchor(self, frame_id: int) -> None:
        frame_id = int(frame_id)
        if not self._pending_anchor_ids or self._pending_anchor_ids[0] != frame_id:
            raise RuntimeError("anchors must finalize in causal order")

        self._pending_anchor_ids.popleft()
        self._finalized_anchor_set.add(frame_id)
        self._finalized_anchor_ids.append(frame_id)
        if self._finalized_anchor_occurred_at is not None:
            self._finalized_anchor_occurred_at[frame_id] = time.perf_counter()

        self._flush_finalized_physical_prefix()

        observation = self._pending_lc_observations.pop(frame_id, None)
        if observation is not None:
            self._publish_lc_observation(observation)

        # Finalized anchors can no longer participate in overlap revision.
        self._overlap_inverse_depth_by_id.pop(frame_id, None)
        self._overlap_valid_by_id.pop(frame_id, None)

    def _flush_finalized_physical_prefix(self) -> None:
        while self._pending_physical_ids:
            frame_id = int(self._pending_physical_ids[0])
            anchor = self._pending_anchor_frames.get(frame_id)
            if anchor is not None:
                if frame_id not in self._finalized_anchor_set:
                    break

                self._pending_physical_ids.popleft()
                predecessor = (
                    None
                    if len(self._finalized_anchor_ids) == 1
                    else self._finalized_anchor_ids[-2]
                )
                edge = (
                    None
                    if predecessor is None
                    else self._make_sequential_edge(predecessor, frame_id)
                )

                self.trajectory_backend.append_frame(
                    anchor,
                    sequential_edge=edge,
                )
                del self._pending_anchor_frames[frame_id]
                if edge is not None:
                    self._sequential_edge_count += 1

                self._publish_sequential_chain()
                continue

            frame = self._pending_non_anchor_frames.get(frame_id)
            link = self._pending_non_anchor_links.get(frame_id)
            if frame is None or link is None:
                raise RuntimeError("provisional physical frame payload is missing")

            if int(link.anchor_id) not in self._finalized_anchor_set:
                break

            self._pending_physical_ids.popleft()
            self.trajectory_backend.append_frame(frame, link=link)
            del self._pending_non_anchor_frames[frame_id]
            del self._pending_non_anchor_links[frame_id]

    def _finalize_causal_prefix(self) -> None:
        overlap = int(self.window_layout.replay_overlap_frames)
        while len(self._pending_anchor_ids) > overlap:
            self._finalize_anchor(self._pending_anchor_ids[0])

    def _finalize_all_pending_causal(self) -> None:
        while self._pending_anchor_ids:
            self._finalize_anchor(self._pending_anchor_ids[0])

        self._flush_finalized_physical_prefix()
        if self._pending_physical_ids:
            raise RuntimeError("terminal provisional physical frames did not finalize")

    def _drain_backend(self, *, timeout: float | None):
        return self.trajectory_backend.drain(timeout=timeout)

    def _alignment_for_current_window(self) -> np.ndarray:
        window_id = self.producer.current_window_id
        cached = self._window_alignments.get(window_id)
        if cached is not None:
            return cached

        encoded = self.producer.scale_phase_pose_enc
        depth = self.producer.scale_phase_depth
        confidence = self.producer.scale_phase_confidence
        layout = self.window_layout
        if encoded is None or encoded.shape[0] != layout.scale_frames:
            raise RuntimeError("current window has no complete scale-phase output")

        if depth is None or depth.shape[0] != layout.scale_frames:
            raise RuntimeError("current window has no complete scale-phase depth")

        if confidence is None or confidence.shape != depth.shape:
            raise RuntimeError("current window has no complete scale-phase confidence")

        local = pose_enc_to_se3(np.asarray(encoded, dtype=np.float64))
        if window_id == 0:
            rotation = local[0, :3, :3].T
            alignment = np.eye(4, dtype=np.float64)
            alignment[:3, :3] = rotation
            alignment[:3, 3] = -(rotation @ local[0, :3, 3])
        else:
            overlap_count = layout.replay_overlap_frames
            overlap_ids = tuple(self._anchor_ids[-overlap_count:])
            if len(overlap_ids) != overlap_count:
                raise RuntimeError("successor window lacks its canonical overlap")

            base_poses = np.stack(
                [self._initial_pose_by_id[frame_id] for frame_id in overlap_ids]
            )
            alignment = self._fit_overlap_alignment(
                local[:overlap_count],
                depth[:overlap_count],
                confidence[:overlap_count],
                base_poses,
                overlap_ids=overlap_ids,
            )

        alignment.setflags(write=False)
        self._window_alignments[window_id] = alignment
        return alignment

    def _fit_overlap_alignment(
        self,
        local: np.ndarray,
        local_depth: np.ndarray,
        local_confidence: np.ndarray,
        global_poses: np.ndarray,
        *,
        overlap_ids: tuple[int, ...],
    ) -> np.ndarray:
        initialized = [
            initialize_additive_inverse_depth(item) for item in local_depth
        ]
        current_inverse_depth = np.stack(
            [item.inverse_depth for item in initialized]
        )
        current_valid = np.stack([item.valid_mask for item in initialized])
        canonical_inverse_depth = np.stack(
            [self._overlap_inverse_depth_by_id[item] for item in overlap_ids]
        )
        canonical_valid = np.stack(
            [self._overlap_valid_by_id[item] for item in overlap_ids]
        )

        log_scale, _frame_log_scales = estimate_overlap_log_scale(
            current_inverse_depth,
            current_valid,
            canonical_inverse_depth,
            canonical_valid,
        )
        scale = float(np.exp(log_scale))

        local = np.asarray(local, dtype=np.float64)
        global_poses = np.asarray(global_poses, dtype=np.float64)
        rotation = global_poses[0, :3, :3] @ local[0, :3, :3].T
        alignment = np.eye(4, dtype=np.float64)
        alignment[:3, :3] = scale * rotation
        alignment[:3, 3] = (
            global_poses[0, :3, 3]
            - scale * rotation @ local[0, :3, 3]
        )

        self._revise_pending_overlap(
            local,
            local_depth,
            local_confidence,
            alignment,
            overlap_ids=overlap_ids,
            initialized_depths=initialized,
        )

        return alignment

    def _revise_pending_overlap(
        self,
        local: np.ndarray,
        local_depth: np.ndarray,
        local_confidence: np.ndarray,
        alignment: np.ndarray,
        *,
        overlap_ids: tuple[int, ...],
        initialized_depths: list[DenseInverseDepthInitialization],
    ) -> None:
        pending = tuple(self._pending_anchor_ids)
        if pending != overlap_ids:
            raise RuntimeError(
                "successor Prefix can only revise the complete provisional overlap"
            )

        revised_frames: dict[int, Frame] = {}
        alignment_scale = float(np.cbrt(np.linalg.det(alignment[:3, :3])))
        for index, frame_id in enumerate(overlap_ids):
            old_frame = self._pending_anchor_frames[frame_id]
            pose, depth = apply_sim3(
                local[index],
                np.asarray(local_depth[index]),
                alignment,
            )
            confidence = np.asarray(local_confidence[index], dtype=np.float32)
            revised = Frame(
                frame_id=old_frame.frame_id,
                timestamp=old_frame.timestamp,
                is_anchor=True,
                pose_c2w=pose,
                intrinsics=old_frame.intrinsics,
                depth=np.asarray(depth, dtype=np.float32),
                confidence=confidence,
            )

            self._pending_anchor_frames[frame_id] = revised
            self._lmap_observations[frame_id] = revised
            pose_copy = np.asarray(pose, dtype=np.float64).copy()
            pose_copy.setflags(write=False)
            self._initial_pose_by_id[frame_id] = pose_copy

            initialized = initialized_depths[index]
            canonical_inverse = np.asarray(
                initialized.inverse_depth / alignment_scale,
                dtype=np.float64,
            )
            canonical_inverse.setflags(write=False)
            self._overlap_inverse_depth_by_id[frame_id] = canonical_inverse
            canonical_valid = np.asarray(initialized.valid_mask, dtype=bool).copy()
            canonical_valid.setflags(write=False)
            self._overlap_valid_by_id[frame_id] = canonical_valid

            revised_frames[frame_id] = revised

        child_updates: dict[int, Frame] = {}
        overlap_set = set(overlap_ids)
        for frame_id, link in tuple(self._pending_non_anchor_links.items()):
            if int(link.anchor_id) not in overlap_set:
                continue

            current = self._pending_non_anchor_frames[frame_id]
            child_pose = (
                self._initial_pose_by_id[int(link.anchor_id)] @ link.pose_c2a
            )
            updated = current.with_pose(child_pose)
            self._pending_non_anchor_frames[frame_id] = updated
            child_updates[frame_id] = updated

        self.trajectory_backend.revise_provisional_frames(
            {**revised_frames, **child_updates}
        )

        self._overlap_pose_revisions += 1

        for frame_id in overlap_ids:
            self._finalize_anchor(frame_id)

    def _publish_sequential_chain(self) -> None:
        expected_existing = max(0, len(self._finalized_anchor_ids) - 1)
        if self._sequential_edge_count != expected_existing:
            raise RuntimeError("cached sequential edge population differs")

        self._sequential_revision += 1

    def _commit_formal_window(self, window: Window) -> None:
        if window.window_id in self._seen_window_ids:
            raise ValueError(f"duplicate formal window {window.window_id}")

        ids = tuple(map(int, window.slam_kf_global_ids))
        if len(ids) != len(set(ids)):
            raise ValueError("formal window repeats a physical frame")

        if any(frame_id not in self._initial_pose_by_id for frame_id in ids):
            raise ValueError("formal window references an uncommitted anchor")

        overlap = self.window_layout.replay_overlap_frames
        if self._previous_window_anchor_ids is not None:
            if ids[:overlap] != self._previous_window_anchor_ids[-overlap:]:
                raise ValueError("formal windows violate the declared overlap identity")

        self._seen_window_ids.add(window.window_id)
        self._previous_window_anchor_ids = ids

    def _raise_callback_error(self) -> None:
        if self._callback_error is not None:
            raise RuntimeError("frontend producer callback failed") from self._callback_error

    def _ensure_open(self) -> None:
        self._check_backend_error()

        if self._drained:
            raise RuntimeError("runtime frontend adapter is already drained")

    def _check_backend_error(self) -> None:
        self.trajectory_backend.check_error()


__all__ = [
    "FrontendAdapterTelemetry",
    "OnlineFrontendAdapter",
]
