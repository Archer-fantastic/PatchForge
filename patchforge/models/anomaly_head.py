"""Lightweight anomaly head — fallback path when no memory bank is available.

    - score(fused, prototype) : 1 - cosine(fused, prototype) in [0, 2]
    - heatmap(patches)       : per-patch self-distance -> upsample -> [0, 1]

For best results use PatchMemoryBank (memory_bank.py); this head exists for
the 1KB/prototype edge case where storing a memory bank isn't feasible.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.config import PrototypeConfig


class AnomalyHead(nn.Module):
    """Cosine-distance score + per-patch self-distance heatmap."""

    def __init__(self, cfg: Optional[PrototypeConfig] = None):
        super().__init__()
        self.cfg = cfg or PrototypeConfig()

    def score(self, fused: torch.Tensor, prototype: torch.Tensor) -> torch.Tensor:
        """[B, D] vs [D] -> [B] cosine distance in [0, 2]."""
        proto = prototype.to(fused)
        sim = F.cosine_similarity(fused, proto, dim=-1)
        return 1.0 - sim

    def heatmap(self, patch_features: torch.Tensor) -> torch.Tensor:
        """[B, N, D] -> [B, H, W] in [0, 1] (per-image min-max self-distance)."""
        B, N, _ = patch_features.shape
        grid = self.cfg.patch_grid
        assert N == grid * grid, f"expected {grid*grid} patches, got {N}"

        centroid = patch_features.mean(dim=1, keepdim=True)            # [B,1,D]
        dist = torch.norm(patch_features - centroid, dim=-1)            # [B,N]
        hm = dist.view(B, 1, grid, grid)
        hm = F.interpolate(
            hm, size=(self.cfg.heatmap_size, self.cfg.heatmap_size),
            mode="bilinear", align_corners=False,
        ).squeeze(1)

        flat = hm.flatten(1)
        mn = flat.min(dim=1, keepdim=True)[0].view(B, 1, 1)
        mx = flat.max(dim=1, keepdim=True)[0].view(B, 1, 1)
        return ((hm - mn) / (mx - mn + self.cfg.eps)).clamp(0.0, 1.0)

    def forward(self, fused: torch.Tensor, patch_features: torch.Tensor,
                prototype: torch.Tensor):
        """Return (score [B], heatmap [B, H, W])."""
        return self.score(fused, prototype), self.heatmap(patch_features)