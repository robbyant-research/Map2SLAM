# SPDX-License-Identifier: GPL-3.0-only
"""Production SALAD head for frozen lingbot-map ViT-L L17 tokens.

The aggregation math is adapted from ``serizba/salad`` (CVPR 2024), which is
distributed under GPL-3.0. This adapted source is distributed under
GPL-3.0-only; the license is retained at ``licenses/SALAD-GPL-3.0.txt``.

Modified for Map2SLAM on 2026-09-19. This runtime copy removes all
training and Lightning imports, accepts a resolution-independent token set,
and strictly validates the compact head-only deployment artifact.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


ARTIFACT_FORMAT_VERSION = 1
ARTIFACT_MODEL = "lingbot-vitl-salad-head"
HARVEST_LAYER = 17
NUM_REGISTER_TOKENS = 4
DESCRIPTOR_DIM = 8448
NUM_PARAMETERS = 1_804_225
AGG_CONFIG = {
    "num_channels": 1024,
    "num_clusters": 64,
    "cluster_dim": 128,
    "token_dim": 256,
}


def _log_otp_solver(
    log_a: torch.Tensor,
    log_b: torch.Tensor,
    scores: torch.Tensor,
    *,
    num_iters: int = 20,
    reg: float = 1.0,
) -> torch.Tensor:
    """Run Sinkhorn matrix scaling in log space."""
    scores = scores / reg

    u, v = torch.zeros_like(log_a), torch.zeros_like(log_b)
    for _ in range(num_iters):
        u = log_a - torch.logsumexp(scores + v.unsqueeze(1), dim=2)
        v = log_b - torch.logsumexp(scores + u.unsqueeze(2), dim=1)

    return scores + u.unsqueeze(2) + v.unsqueeze(1)


def _matching_probs(
    scores: torch.Tensor,
    dustbin_score: torch.Tensor,
    *,
    num_iters: int = 3,
    reg: float = 1.0,
) -> torch.Tensor:
    """Assign patch tokens to clusters plus one dustbin row."""
    batch_size, num_clusters, num_tokens = scores.shape
    augmented = torch.empty(
        batch_size,
        num_clusters + 1,
        num_tokens,
        dtype=scores.dtype,
        device=scores.device,
    )
    augmented[:, :num_clusters, :] = scores
    augmented[:, num_clusters, :] = dustbin_score

    # Keep scalar construction capture-safe: torch.tensor(..., device="cuda")
    # performs a CPU-to-GPU scalar copy, which CUDA graphs reject during
    # capture. torch.full launches a normal device fill kernel instead.
    norm = -math.log(num_tokens + num_clusters)
    log_a = torch.full(
        (num_clusters + 1,), norm, device=scores.device, dtype=scores.dtype
    )
    log_b = torch.full(
        (num_tokens,), norm, device=scores.device, dtype=scores.dtype
    )
    log_a[-1] = log_a[-1] + math.log(num_tokens - num_clusters)
    log_a = log_a.expand(batch_size, -1)
    log_b = log_b.expand(batch_size, -1)

    return _log_otp_solver(
        log_a,
        log_b,
        augmented,
        num_iters=num_iters,
        reg=reg,
    ) - norm


class RetrievalInputCapture(nn.Module):
    """Capture normalized shared-DINO inputs for deferred LC aggregation."""

    deferred_aggregation = True
    num_channels = 1024

    def forward(self, patch_tokens: torch.Tensor, global_token: torch.Tensor):
        return torch.cat((global_token[:, None], patch_tokens), dim=1).flatten(1)


class LingbotSaladHead(nn.Module):
    """SALAD aggregation head for normalized ViT-L patch and CLS tokens."""

    def __init__(
        self,
        num_channels: int = AGG_CONFIG["num_channels"],
        num_clusters: int = AGG_CONFIG["num_clusters"],
        cluster_dim: int = AGG_CONFIG["cluster_dim"],
        token_dim: int = AGG_CONFIG["token_dim"],
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.num_channels = int(num_channels)
        self.num_clusters = int(num_clusters)
        self.cluster_dim = int(cluster_dim)
        self.token_dim = int(token_dim)

        dropout_layer: nn.Module
        if dropout > 0:
            dropout_layer = nn.Dropout(dropout)
        else:
            dropout_layer = nn.Identity()

        self.token_features = nn.Sequential(
            nn.Linear(self.num_channels, 512),
            nn.ReLU(),
            nn.Linear(512, self.token_dim),
        )
        self.cluster_features = nn.Sequential(
            nn.Conv2d(self.num_channels, 512, 1),
            dropout_layer,
            nn.ReLU(),
            nn.Conv2d(512, self.cluster_dim, 1),
        )
        self.score = nn.Sequential(
            nn.Conv2d(self.num_channels, 512, 1),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.ReLU(),
            nn.Conv2d(512, self.num_clusters, 1),
        )
        self.dust_bin = nn.Parameter(torch.tensor(1.0))

    @property
    def descriptor_dim(self) -> int:
        return self.num_clusters * self.cluster_dim + self.token_dim

    def forward(
        self,
        patch_tokens: torch.Tensor,
        global_token: torch.Tensor,
    ) -> torch.Tensor:
        """Aggregate patches and CLS to ``[B, descriptor_dim]`` (8448 by default)."""
        if patch_tokens.ndim != 3:
            raise ValueError(
                f"patch_tokens must be [B, P, C], got {tuple(patch_tokens.shape)}"
            )

        if global_token.ndim != 2:
            raise ValueError(
                f"global_token must be [B, C], got {tuple(global_token.shape)}"
            )

        if patch_tokens.shape[0] != global_token.shape[0]:
            raise ValueError("patch_tokens and global_token batch sizes differ")

        if (
            patch_tokens.shape[2] != self.num_channels
            or global_token.shape[1] != self.num_channels
        ):
            raise ValueError(
                f"tokens must have C={self.num_channels}, got "
                f"{patch_tokens.shape[2]} and {global_token.shape[1]}"
            )

        num_tokens = patch_tokens.shape[1]
        if num_tokens <= self.num_clusters:
            raise ValueError(
                f"P={num_tokens} tokens must exceed num_clusters={self.num_clusters}"
            )

        x = patch_tokens.transpose(1, 2).unsqueeze(-1)
        local_features = self.cluster_features(x).flatten(2)
        scores = self.score(x).flatten(2)
        global_features = self.token_features(global_token)

        assignments = torch.exp(_matching_probs(scores, self.dust_bin, num_iters=3))
        assignments = assignments[:, :-1, :]
        vlad = torch.einsum("bdn,bkn->bdk", local_features, assignments)

        descriptor = torch.cat(
            [
                F.normalize(global_features, p=2, dim=-1),
                F.normalize(vlad, p=2, dim=1).flatten(1),
            ],
            dim=-1,
        )

        return F.normalize(descriptor, p=2, dim=-1)


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"SALAD artifact {name} must be a mapping")
    return value


def _validate_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "model": ARTIFACT_MODEL,
        "harvest_layer": HARVEST_LAYER,
        "descriptor_dim": DESCRIPTOR_DIM,
        "num_parameters": NUM_PARAMETERS,
    }
    for key, expected in required.items():
        if metadata.get(key) != expected:
            raise ValueError(
                f"SALAD artifact metadata {key!r} must be {expected!r}, "
                f"got {metadata.get(key)!r}"
            )

    agg_config = _require_mapping(metadata.get("agg_config"), "metadata.agg_config")
    if dict(agg_config) != AGG_CONFIG:
        raise ValueError(
            f"SALAD artifact agg_config must be {AGG_CONFIG}, got {dict(agg_config)}"
        )

    return dict(metadata)


def load_lingbot_salad_head(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[LingbotSaladHead, dict[str, Any]]:
    """Strictly load and freeze a compact L17 SALAD deployment artifact."""
    artifact_path = Path(path)
    payload = _require_mapping(
        torch.load(artifact_path, map_location="cpu", weights_only=True),
        "root",
    )
    if set(payload) != {"format_version", "state_dict", "metadata"}:
        raise ValueError(
            "SALAD artifact root must contain exactly format_version, "
            "state_dict, and metadata"
        )

    if payload["format_version"] != ARTIFACT_FORMAT_VERSION:
        raise ValueError(
            f"SALAD artifact format_version must be {ARTIFACT_FORMAT_VERSION}, "
            f"got {payload['format_version']!r}"
        )

    metadata = _validate_metadata(_require_mapping(payload["metadata"], "metadata"))
    state_dict = _require_mapping(payload["state_dict"], "state_dict")

    head = LingbotSaladHead(**AGG_CONFIG)
    head.load_state_dict(state_dict, strict=True)
    if head.descriptor_dim != DESCRIPTOR_DIM:
        raise ValueError(
            f"loaded SALAD descriptor dim is {head.descriptor_dim}, expected {DESCRIPTOR_DIM}"
        )

    num_parameters = sum(parameter.numel() for parameter in head.parameters())
    if num_parameters != NUM_PARAMETERS:
        raise ValueError(
            f"loaded SALAD head has {num_parameters} parameters, expected {NUM_PARAMETERS}"
        )

    head.eval().to(device)

    for parameter in head.parameters():
        parameter.requires_grad_(False)

    return head, metadata
