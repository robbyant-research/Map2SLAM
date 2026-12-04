"""Fresh dense-query predictions from retained images and encoded patch tokens."""
from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import torch

from map2slam.inference.lingbot import pose_enc_to_K
from map2slam.inference.lingbot import pose_enc_to_se3
from map2slam.inference.lingbot import forward_complete_bidirectional
from map2slam.inference.encoder import PrecomputedPatchEmbed


class DensePredictor:
    """A single-consumer model owner; no reader, DINO encode or shared KV state.

    load_frame(id) returns frame_id, image [3,H,W], tokens [patches,channels].
    The supplied model is dedicated to this predictor, not the tracking model.
    """

    def __init__(
        self,
        model,
        load_frame,
        *,
        device='cuda:0',
        timing_ledger=None,
    ):
        self.model = model
        self.load_frame = load_frame
        self.device = torch.device(device)

        self.timing_ledger = timing_ledger

        if isinstance(self.model.aggregator.patch_embed, PrecomputedPatchEmbed):
            self.bridge = self.model.aggregator.patch_embed
        else:
            self.bridge = PrecomputedPatchEmbed()
            self.model.aggregator.patch_embed = self.bridge

        from map2slam.inference.lingbot import remove_fresh_global_cache

        self._fresh_hooks = remove_fresh_global_cache(model)

    def __call__(self, frame_ids):
        frame_ids = tuple(map(int, frame_ids))
        count = len(frame_ids)

        if not count:
            raise ValueError('query requires at least one physical frame')

        ledger = self.timing_ledger

        def cpu_span(stage):
            return ledger.cpu_span(stage) if ledger is not None else nullcontext()

        def cuda_span(stage):
            return (
                ledger.cuda_span(stage, device=self.device)
                if ledger is not None
                else nullcontext()
            )

        with cpu_span("prefix_retained_input_wall"):
            records = [self.load_frame(i) for i in frame_ids]

        if any(
            int(record['frame_id']) != i
            for i, record in zip(frame_ids, records)
        ):
            raise ValueError('retained frame identity/order mismatch')

        with cpu_span("prefix_image_stack_wall"):
            images_cpu = torch.stack([r['image'] for r in records])

        with cpu_span("prefix_token_stack_wall"):
            tokens_cpu = torch.stack([r['tokens'] for r in records])

        with cuda_span("prefix_image_h2d"):
            images = images_cpu.to(self.device)

        with cuda_span("prefix_token_h2d"):
            tokens = tokens_cpu.to(self.device)

        if images.ndim != 4 or images.shape[1] != 3 or tokens.ndim != 3:
            raise ValueError('invalid retained image/token raster')

        height, width = images.shape[-2:]

        if tokens.shape[1] != (height // 14) * (width // 14):
            raise ValueError('DINO token grid differs from image raster')

        images = images.unsqueeze(0)

        self.model.clean_kv_cache()

        for module in self.model.modules():
            if hasattr(module, 'kv_cache_scale_frames'):
                module.kv_cache_scale_frames = count

        positions = []
        original = self.model.aggregator._get_3d_positions_streaming

        def audited_positions(*args, **kwargs):
            first = kwargs.get('f_start', args[4] if len(args) > 4 else None)
            last = kwargs.get('f_end', args[5] if len(args) > 5 else None)
            positions.append((int(first), int(last)))

            return original(*args, **kwargs)

        self.model.aggregator._get_3d_positions_streaming = audited_positions

        autocast = (
            torch.autocast('cuda', dtype=torch.bfloat16)
            if self.device.type == 'cuda'
            else nullcontext()
        )

        # Keep preparation timing free of unrelated device work; same-stream
        # transfer dependencies and output CPU copies still complete the query.
        def forward(query_images, query_tokens):
            return forward_complete_bidirectional(
                self.model, query_images, query_tokens, self.bridge
            )

        prediction = None
        try:
            with torch.inference_mode(), autocast:
                with cuda_span("prefix_forward"):
                    prediction = forward(images, tokens)

            # Copies outlive the next forward even with reusable model buffers.
            with cuda_span("prefix_pose_d2h"):
                pose_cpu = prediction['pose_enc'].float().cpu()

            with cuda_span("prefix_depth_d2h"):
                depth_cpu = prediction['depth'].float().cpu()

            with cuda_span("prefix_confidence_d2h"):
                confidence_cpu = prediction['depth_conf'].float().cpu()

            prediction = images = tokens = None
            with cpu_span("prefix_numpy_materialization_wall"):
                pose_enc = pose_cpu.numpy().copy()
                dense = {
                    'depth': depth_cpu.numpy().copy(),
                    'depth_conf': confidence_cpu.numpy().copy(),
                }
        finally:
            del prediction, images, tokens
            self.bridge.clear()
            self.model.aggregator._get_3d_positions_streaming = original
            self.model.clean_kv_cache()

        if not positions or any(pair != (0, count) for pair in positions):
            raise ValueError(f'prefix RoPE identity mismatch: {positions}')

        if pose_enc.shape != (1, count, 9) or not np.isfinite(pose_enc).all():
            raise ValueError('undefined predicted pose population')

        if np.any(np.linalg.norm(pose_enc[..., 3:7], axis=-1) == 0):
            raise ValueError('undefined predicted quaternion')

        if (
            dense['depth'].shape != (1, count, height, width, 1)
            or dense['depth_conf'].shape != (1, count, height, width)
        ):
            raise ValueError('predicted raster identity mismatch')

        with cpu_span("prefix_cpu_postprocess_wall"):
            # Removing the singleton batch axis shares the owned CPU snapshot.
            pose_enc_output = pose_enc[0]
            poses = pose_enc_to_se3(pose_enc_output)

            intrinsics = np.stack(
                [pose_enc_to_K(p, (height, width)) for p in pose_enc_output]
            )

            dense_output = {k: value[0] for k, value in dense.items()}

        return dict(
            frame_ids=np.array(frame_ids),
            rope_positions=np.arange(count),
            pose_enc=pose_enc_output,
            poses=poses,
            intrinsics=intrinsics,
            **dense_output,
        )
