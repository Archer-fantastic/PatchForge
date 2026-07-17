"""Bottleneck adapter injected into the ViT backbone (AdaptFormer style).

Approx. 0.22M trainable params when inserted into all 12 ViT-Tiny blocks.
The adapter is a *residual* module: out = x + s * downsample(relu(up(x))).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BottleneckAdapter(nn.Module):
    """A single LoRA/bottleneck adapter applied to a token sequence.

    Args:
        dim: input/output token dimension (192 for ViT-Tiny).
        adapter_dim: bottleneck inner dim (48 by default -> ~0.22M across 12 blocks).
        dropout: dropout on the inner activations.
        init_scale: residual scaling factor s, kept small for stable init.
    """

    def __init__(self, dim: int = 192, adapter_dim: int = 48,
                 dropout: float = 0.1, init_scale: float = 1e-3):
        super().__init__()
        self.dim = dim
        self.adapter_dim = adapter_dim
        self.scale = init_scale

        self.ln = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, adapter_dim)
        self.act = nn.GELU()
        self.up = nn.Linear(adapter_dim, dim)
        self.drop = nn.Dropout(dropout)

        # Zero-init the up-projection so the adapter is identity at start.
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, N, dim] -> [B, N, dim] (residual)."""
        h = self.ln(x)
        h = self.down(h)
        h = self.act(h)
        h = self.drop(h)
        h = self.up(h)
        return x + self.scale * h

    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def count_adapter_params(num_blocks: int = 12, dim: int = 192,
                         adapter_dim: int = 48) -> int:
    """Estimate total adapter params across N blocks."""
    ln = 2 * dim                       # weight + bias (layernorm shares stats)
    down = dim * adapter_dim + adapter_dim
    up = adapter_dim * dim + dim
    return num_blocks * (ln + down + up)
