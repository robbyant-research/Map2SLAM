"""One-pass frozen DINO block-23 extraction for runtime feature reuse."""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import nullcontext
from typing import Any, Optional

import torch
from torch import nn

from map2slam.scene.features import PatchFeatures, FeatureStore
from map2slam import get_logger

logger = get_logger("encoder")


class PrecomputedPatchEmbed(nn.Module):
    """Project-owned bridge from cached block-23 tokens into LMap.

    The vendored aggregator still calls ``patch_embed(images)``. This bridge
    ignores the normalized image values and returns the explicitly staged
    tokens. During CUDA Graph capture the staged tensor becomes a static graph
    input; callers copy a new block-23 tensor into that buffer before replay.
    """

    def __init__(self) -> None:
        super().__init__()
        self._tokens: torch.Tensor | None = None

    def stage(self, tokens: torch.Tensor) -> None:
        if tokens.ndim != 3:
            raise ValueError(
                f"precomputed DINO tokens must be [B*S,P,C], got {tokens.shape}"
            )

        if self._tokens is not None:
            raise RuntimeError("precomputed patch tokens are already staged")

        self._tokens = tokens

    def clear(self) -> None:
        self._tokens = None

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if self._tokens is None:
            raise RuntimeError("no precomputed DINO tokens are staged")

        if images.shape[0] != self._tokens.shape[0]:
            raise ValueError(
                "precomputed token batch does not match LMap image batch: "
                f"{self._tokens.shape[0]} != {images.shape[0]}"
            )

        return self._tokens


@dataclass(frozen=True)
class EncodedFeatureBatch:
    """Transient batch output; only patch tensors enter persistent storage."""

    grid_hw: tuple[int, int]
    patch_tokens: torch.Tensor  # [B, patches, channels]

    def frame_features(self, index: int, *, frame_id: int) -> PatchFeatures:
        """Own L23 before a later CUDA Graph replay overwrites static outputs."""
        batch = int(self.patch_tokens.shape[0])
        if index < 0 or index >= batch:
            raise IndexError(index)

        return PatchFeatures(
            int(frame_id),
            self.grid_hw,
            self.patch_tokens[index].detach().float().clone(),
        )


class FrozenDinoEncoder(nn.Module):
    """Harvest normalized block-23 patch tokens in one frozen DINO pass."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        patch_size: int = 14,
        register_tokens: int = 4,
    ) -> None:
        super().__init__()

        if not hasattr(backbone, "get_intermediate_layers"):
            raise TypeError("DINO backbone must expose get_intermediate_layers")

        if int(getattr(backbone, "num_register_tokens", -1)) != register_tokens:
            raise ValueError(
                f"expected {register_tokens} DINO register tokens, got "
                f"{getattr(backbone, 'num_register_tokens', None)}"
            )

        blocks = getattr(backbone, "blocks", None)
        if blocks is None or len(blocks) <= 23:
            raise ValueError(
                "DINO backbone does not contain block 23"
            )

        self.backbone = backbone
        self.patch_size = int(patch_size)
        self.register_tokens = int(register_tokens)

        try:
            backbone_dtype = next(backbone.parameters()).dtype
        except StopIteration:
            backbone_dtype = torch.float32

        self.register_buffer(
            "_mean",
            torch.tensor(
                [0.485, 0.456, 0.406], dtype=backbone_dtype
            ).view(1, 1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_std",
            torch.tensor(
                [0.229, 0.224, 0.225], dtype=backbone_dtype
            ).view(1, 1, 3, 1, 1),
            persistent=False,
        )

        self.backbone.eval()
        self.backbone.requires_grad_(False)

        self.encode_calls = 0
        self.encoded_frames = 0

    def train(self, mode: bool = True) -> "FrozenDinoEncoder":
        super().train(False)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> EncodedFeatureBatch:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"expected images [B,3,H,W], got {tuple(images.shape)}")

        height, width = (int(images.shape[-2]), int(images.shape[-1]))
        if height % self.patch_size or width % self.patch_size:
            raise ValueError("image dimensions must be divisible by DINO patch size")

        # Preserve the vendored aggregator's exact 5D normalization path.
        # A mathematically equivalent 4D broadcast changes CUDA rounding
        # enough to move borderline anchor decisions after DINO propagation.
        normalized = (
            images.unsqueeze(1)
            - self._mean.to(device=images.device, dtype=images.dtype)
        ) / self._std.to(device=images.device, dtype=images.dtype)
        normalized = normalized.flatten(0, 1)

        outputs = self.backbone.get_intermediate_layers(
            normalized,
            n=[23],
            reshape=False,
            return_class_token=True,
            norm=True,
        )

        if len(outputs) != 1:
            raise RuntimeError(f"DINO returned {len(outputs)} taps, expected 1")

        patch_tokens = outputs[0][0]
        expected_patches = (height // self.patch_size) * (width // self.patch_size)
        reference = patch_tokens.shape

        if len(reference) != 3 or reference[1] != expected_patches:
            raise RuntimeError(
                f"DINO patch output {reference} does not match image grid"
            )

        self.encode_calls += 1
        self.encoded_frames += int(images.shape[0])

        return EncodedFeatureBatch(
            grid_hw=(height // self.patch_size, width // self.patch_size),
            patch_tokens=patch_tokens,
        )


class FrameEncoder:
    """Own DINO/retrieval hooks, encoded frame identities and graph feature buffers.

    Window transactions decide acceptance and when to release encoded features.
    The feature store remains the shared owner of accepted patch tensors.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        device: torch.device,
        autocast_dtype: Optional[torch.dtype],
        use_cuda_graph: bool,
        feature_store: FeatureStore,
        num_scale_frames: int,
        lingbot_salad_head: Optional[nn.Module],
        throughput_profiler: object | None,
        lingbot_salad_harvest_layer: int = 17,
    ) -> None:
        self.model = model
        self.device = device
        self.autocast_dtype = autocast_dtype
        self.use_cuda_graph = use_cuda_graph
        self.feature_store = feature_store
        self.num_scale_frames = num_scale_frames
        self._throughput_profiler = throughput_profiler
        self.dino_encoder: Optional[FrozenDinoEncoder] = None
        self._patch_bridge: Optional[PrecomputedPatchEmbed] = None
        self._encoded_frame_ids: set[int] = set()
        self._encoded_frame_order: list[int] = []
        self._dino_encode_count = 0
        self._encoder_graph_replays = 0
        self._pending_salad: dict[int, torch.Tensor] = {}
        self._anchor_salad: dict[int, torch.Tensor] = {}
        self._encoder_graph: Optional[torch.cuda.CUDAGraph] = None
        self._encoder_static_img: Optional[torch.Tensor] = None
        self._encoder_static_batch: Optional[EncodedFeatureBatch] = None
        self._encoder_static_salad: Optional[torch.Tensor] = None
        self._active_dino: dict[int, PatchFeatures] = {}

        aggregator = getattr(self.model, "aggregator", None)
        backbone = getattr(aggregator, "patch_embed", None)
        if aggregator is None or backbone is None:
            raise ValueError("shared_dino requires model.aggregator.patch_embed")

        patch_size = int(getattr(aggregator, "patch_size", 14))
        self.dino_encoder = FrozenDinoEncoder(
            backbone,
            patch_size=patch_size,
        ).to(self.device).eval()
        self._patch_bridge = PrecomputedPatchEmbed().to(self.device)
        aggregator.patch_embed = self._patch_bridge

        self.lingbot_salad_head = lingbot_salad_head
        self.lingbot_salad_harvest_layer = int(lingbot_salad_harvest_layer)
        self._hook_lingbot_salad_descriptor: Optional[torch.Tensor] = None
        self._retrieval_feature_hook_handle = None

    def prepare_salad_head(self) -> None:
        """Freeze the optional retrieval head on the encoding device."""
        if self.lingbot_salad_head is not None:
            self.lingbot_salad_head.to(self.device).eval()

            for parameter in self.lingbot_salad_head.parameters():
                parameter.requires_grad_(False)

    def install_hooks(self) -> None:
        """Register the optional retrieval feature hook at the selected ViT block.

        Normalize the selected block's CLS and patch tokens before passing
        them to the retrieval head. Register tokens are excluded. On the
        shared-DINO path the hook runs during frame encoding; the producer
        retains raw images separately for observations and visualization.
        The harvest layer remains selectable for layer-sweep research; the
        default retrieval checkpoint requires L17 features.
        """
        agg = getattr(self.model, "aggregator", None)
        if agg is None or not hasattr(agg, "patch_embed"):
            return  # graceful no-op for tests that pass a non-aggregator model

        if self.lingbot_salad_head is None:
            return

        vit = (
            self.dino_encoder.backbone
            if self.dino_encoder is not None
            else agg.patch_embed
        )

        blocks = getattr(vit, "blocks", None)
        norm = getattr(vit, "norm", None)
        num_register_tokens = int(getattr(vit, "num_register_tokens", -1))
        if blocks is None or norm is None:
            raise ValueError(
                "lingbot_salad_head requires a ViT patch_embed with blocks and norm"
            )

        if (
            self.lingbot_salad_harvest_layer < 0
            or self.lingbot_salad_harvest_layer >= len(blocks)
        ):
            raise ValueError(
                f"SALAD harvest layer {self.lingbot_salad_harvest_layer} is outside "
                f"the ViT block range [0, {len(blocks) - 1}]"
            )

        if num_register_tokens != 4:
            raise ValueError(
                f"L17 SALAD artifact requires 4 ViT register tokens, got "
                f"{num_register_tokens}"
            )

        def _retrieval_feature_hook(_module, _args, output):
            tokens = output[0] if isinstance(output, tuple) else output
            if not torch.is_tensor(tokens) or tokens.ndim != 3:
                raise RuntimeError(
                    "ViT L17 hook expected a [B, tokens, channels] tensor"
                )

            normalized = norm(tokens)
            cls_token = normalized[:, 0]
            patch_tokens = normalized[:, 1 + num_register_tokens :]

            descriptor = self.lingbot_salad_head(patch_tokens, cls_token)
            self._hook_lingbot_salad_descriptor = descriptor.detach()

        self._retrieval_feature_hook_handle = blocks[
            self.lingbot_salad_harvest_layer
        ].register_forward_hook(_retrieval_feature_hook)

    def close(self, *, close_feature_store: bool = True) -> None:
        """Detach retrieval and close the store when its owner is finished."""
        if self._retrieval_feature_hook_handle is not None:
            self._retrieval_feature_hook_handle.remove()
            self._retrieval_feature_hook_handle = None

        if close_feature_store:
            self.feature_store.close()

    def release_features(
        self,
        frame_ids: list[int] | tuple[int, ...],
        *,
        accepted: bool = True,
    ) -> None:
        owned = [
            self._active_dino.pop(int(frame_id))
            for frame_id in frame_ids
            if int(frame_id) in self._active_dino
        ]
        if not owned:
            return

        if not accepted:
            return

        if all(features.tokens.is_cuda for features in owned):
            done = torch.cuda.Event()
            done.record(torch.cuda.current_stream(self.device))

            for features in owned:
                self.feature_store.put_async(features, after=done)
        else:
            for features in owned:
                self.feature_store.put(features)

    def _autocast(self):
        if self.autocast_dtype is None or self.device.type != "cuda":
            return nullcontext()
        return torch.amp.autocast(self.device.type, dtype=self.autocast_dtype)

    @property
    def dino_encode_count(self) -> int:
        """Number of canonical physical frames encoded by the shared path."""
        return self._dino_encode_count

    @property
    def encoder_graph_replays(self) -> int:
        """Return completed fixed-shape DINO encoder graph replays."""
        return self._encoder_graph_replays

    @property
    def encoded_frame_ids(self) -> tuple[int, ...]:
        """Canonical identities encoded so far, in physical stream order."""
        return tuple(self._encoded_frame_order)

    @property
    def anchor_salad_frame_ids(self) -> tuple[int, ...]:
        """Canonical identities with retrieval inputs retained for replay."""
        return tuple(self._anchor_salad)

    def accept_salad(
        self,
        frame_id: int,
        descriptor: Optional[torch.Tensor] = None,
    ) -> None:
        if self.lingbot_salad_head is None:
            return

        canonical_id = int(frame_id)
        if descriptor is None:
            try:
                descriptor = self._pending_salad.pop(canonical_id)
            except KeyError as exc:
                raise RuntimeError(
                    f"SALAD descriptor missing for anchor frame {canonical_id}"
                ) from exc

        if canonical_id in self._anchor_salad:
            raise RuntimeError(
                f"duplicate SALAD ownership for anchor frame {canonical_id}"
            )

        owned = descriptor.detach()
        if owned.ndim == 2 and owned.shape[0] == 1:
            owned = owned[0]

        if owned.ndim != 1 or owned.numel() == 0:
            raise ValueError(
                "anchor SALAD descriptor must be a non-empty vector, got "
                f"{tuple(owned.shape)}"
            )

        self._anchor_salad[canonical_id] = (
            owned.float().to("cpu").contiguous().clone()
        )

    def take_pending_salad(self, frame_id: int) -> Optional[torch.Tensor]:
        if self.lingbot_salad_head is None:
            return None

        try:
            return self._pending_salad.pop(int(frame_id))
        except KeyError as exc:
            raise RuntimeError(
                f"SALAD descriptor missing for probed frame {frame_id}"
            ) from exc

    def _encoder_forward(self, images: torch.Tensor) -> EncodedFeatureBatch:
        assert self.dino_encoder is not None

        with self._autocast():
            return self.dino_encoder(images)

    def _capture_encoder_graph(self, image: torch.Tensor) -> None:
        """Capture one fixed-shape raw-frame DINO execution."""
        with torch.cuda.device(self.device):
            self._encoder_static_img = image.clone()
            side = torch.cuda.Stream(device=self.device)
            side.wait_stream(torch.cuda.current_stream(self.device))

            with torch.cuda.stream(side):
                for _ in range(2):
                    self._encoder_forward(self._encoder_static_img)

            torch.cuda.current_stream(self.device).wait_stream(side)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                graph,
                stream=side,
                capture_error_mode="thread_local",
            ):
                batch = self._encoder_forward(self._encoder_static_img)

        self._encoder_graph = graph
        self._encoder_static_batch = batch
        self._encoder_static_salad = self._hook_lingbot_salad_descriptor
        self._hook_lingbot_salad_descriptor = None

        logger.info(
            "DINO encoder CUDA graph captured (block=23, grid=%s)",
            batch.grid_hw,
        )

    def encode_frame(
        self,
        image: torch.Tensor,
        frame_id: int,
    ) -> EncodedFeatureBatch:
        """Encode one frame and retain features until acceptance is resolved.

        Duplicate physical-frame identities are rejected. Accepted features
        enter the feature store when ``release_features`` is called.
        """
        canonical_id = int(frame_id)
        if canonical_id in self._encoded_frame_ids:
            raise RuntimeError(
                f"physical frame {canonical_id} would be encoded more than once"
            )

        image_gpu = image.unsqueeze(0).to(self.device, non_blocking=True)

        with self._throughput_cuda_span(
            "dino_encode_gpu",
            frame_id=canonical_id,
            graph_replay=self._encoder_graph is not None,
        ):
            if (
                self.use_cuda_graph
                and self.device.type == "cuda"
                and self._encoder_graph is None
            ):
                self._capture_encoder_graph(image_gpu)

            if self._encoder_graph is not None:
                assert self._encoder_static_img is not None
                assert self._encoder_static_batch is not None
                self._encoder_static_img.copy_(image_gpu)
                self._encoder_graph.replay()
                self._encoder_graph_replays += 1
                batch = self._encoder_static_batch

                if self._encoder_static_salad is not None:
                    self._hook_lingbot_salad_descriptor = self._encoder_static_salad
            else:
                batch = self._encoder_forward(image_gpu)

        features = batch.frame_features(0, frame_id=canonical_id)
        if features.tokens.is_cuda:
            self.feature_store.prepare_async_buffers(
                features,
                count=self.num_scale_frames,
            )

        # Accepted-frame ownership must survive until probe resolution on both
        # CPU and CUDA. Encoder graph outputs require a clone before the next
        # replay overwrites their static buffers.
        self._active_dino[canonical_id] = features

        if self.lingbot_salad_head is not None:
            descriptor = self._hook_lingbot_salad_descriptor
            if descriptor is None:
                raise RuntimeError(
                    f"shared DINO did not produce SALAD for frame {canonical_id}"
                )

            self._pending_salad[canonical_id] = descriptor.detach().clone()
            self._hook_lingbot_salad_descriptor = None

        self._encoded_frame_ids.add(canonical_id)
        self._encoded_frame_order.append(canonical_id)
        self._dino_encode_count += 1

        return batch

    def patch_tokens(self, frame_ids: list[int] | tuple[int, ...]) -> torch.Tensor:
        """Stage ordered block-23 tokens from canonical feature ownership."""
        return torch.stack(
            [
                (
                    self._active_dino[int(frame_id)].tokens
                    if int(frame_id) in self._active_dino
                    else self.feature_store.get_tokens(
                        int(frame_id),
                        device=self.device,
                    )
                )
                for frame_id in frame_ids
            ],
            dim=0,
        )

    def forward_tokens(
        self,
        images: torch.Tensor,
        tokens: torch.Tensor,
        *,
        num_frame_for_scale: int,
        num_frame_per_block: int,
    ) -> dict:
        """Run LMap from explicitly staged final normalized patch tokens."""
        assert self._patch_bridge is not None

        self._patch_bridge.stage(tokens)

        try:
            return self.model.forward(
                images,
                num_frame_for_scale=num_frame_for_scale,
                num_frame_per_block=num_frame_per_block,
                causal_inference=True,
            )
        finally:
            self._patch_bridge.clear()

    def _throughput_cuda_span(self, stage: str, **metadata: Any):
        profiler = self._throughput_profiler
        if profiler is None:
            return nullcontext()
        return profiler.cuda_span(stage, device=self.device, **metadata)
