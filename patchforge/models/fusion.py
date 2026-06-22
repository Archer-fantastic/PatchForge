"""Cross-modal fusion: combines CLS visual feature + CLIP text feature.

Maps (visual_cls [B,192], text [B,512]) -> fused [B, fused_dim].
Approx 0.7M trainable parameters with default dims (192/512 -> 256).
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ..utils.config import FusionConfig


class CrossModalFusion(nn.Module):
    """Gated cross-modal fusion head.

    f = LayerNorm(W_v v + W_t t)
    g = sigmoid(W_g [v; t])
    fused = g * f + (1 - g) * proj_t(t)   (text-conditioned gating)
    """

    def __init__(self, cfg: Optional[FusionConfig] = None):
        super().__init__()
        self.cfg = cfg or FusionConfig()
        vd, td, fd, hd = (
            self.cfg.visual_dim,
            self.cfg.text_dim,
            self.cfg.fused_dim,
            self.cfg.hidden_dim,
        )

        self.ln_v = nn.LayerNorm(vd)
        self.ln_t = nn.LayerNorm(td)
        self.proj_v = nn.Linear(vd, hd)
        self.proj_t = nn.Linear(td, hd)
        self.fuse = nn.Linear(hd, fd)
        self.gate = nn.Linear(vd + td, hd)
        self.act = nn.GELU()
        self.drop = nn.Dropout(self.cfg.dropout)

    def forward(self, visual_cls: torch.Tensor, text_feat: torch.Tensor) -> torch.Tensor:
        v = self.ln_v(visual_cls)
        t = self.ln_t(text_feat)

        hv = self.act(self.proj_v(v))
        ht = self.act(self.proj_t(t))

        fused = self.act(self.fuse(hv + ht))
        fused = self.drop(fused)

        g = torch.sigmoid(self.gate(torch.cat([v, t], dim=-1)))
        g = self.act(self.proj_t(t)) * g  # broadcast gate over text path
        g = self.drop(g)

        # Combine: text-gated fused representation
        proj_t_fd = self.fuse(ht)  # reuse fuse head to project text path
        out = g * fused + (1.0 - g) * proj_t_fd
        return out
