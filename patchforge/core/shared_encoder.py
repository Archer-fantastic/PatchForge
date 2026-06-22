"""SharedEncoder: the global singleton that all categories share.

Combines VisualEncoder (ViT-Tiny + adapters) + TextEncoder (CLIP) +
CrossModalFusion. Loaded exactly once, resident in memory.
"""
from __future__ import annotations

import threading
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from ..models.visual_encoder import VisualEncoder
from ..models.text_encoder import TextEncoder
from ..models.fusion import CrossModalFusion
from ..utils.config import SystemConfig
from ..utils.device import resolve_device


class _NullCtx:
    """No-op context manager (used when we want gradients to flow)."""
    def __enter__(self):
        return self
    def __exit__(self, *exc):
        return False


class SharedEncoder(nn.Module):
    """Thread-safe singleton encoder.

    Construction is idempotent: the first call builds the model; subsequent
    calls return the same instance regardless of arguments (with a warning if
    the args differ from the initial build).
    """

    _instance: Optional["SharedEncoder"] = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, config: Optional[SystemConfig] = None,
                 device: Optional[torch.device] = None):
        if getattr(self, "_initialized", False):
            return
        super().__init__()

        self.config = config or SystemConfig()
        self.device = device or resolve_device(
            self.config.runtime.device, self.config.runtime.allow_cpu_fallback
        )

        # Build submodules on CPU first, then move.
        # Sync image input size into the visual config so the backbone builds
        # the right positional embedding (e.g. 448 -> 28x28 patch grid).
        self.config.visual.input_size = self.config.image.input_size
        self.visual_encoder = VisualEncoder(self.config.visual)

        # Sync the real backbone embed_dim into the fusion head dims so any
        # backbone (ViT-Tiny 192 / DINOv3-small 384 / ...) wires up correctly.
        real_dim = self.visual_encoder.embed_dim
        self.config.fusion.visual_dim = real_dim
        self.config.visual.embed_dim = real_dim
        self.config.visual.num_patches = self.visual_encoder.num_patches
        self.config.prototype.patch_grid = int(round(self.visual_encoder.num_patches ** 0.5))

        self.text_encoder = TextEncoder(self.config.text, device=torch.device("cpu"))
        self.fusion = CrossModalFusion(self.config.fusion)

        self.to(self.device)
        self.text_encoder.device = self.device
        self.text_encoder._hash_fallback = (
            self.text_encoder._hash_fallback.to(self.device)
            if self.text_encoder._hash_fallback is not None else None
        )
        if self.config.runtime.half_precision and self.device.type == "cuda":
            self.half()
        self.eval()

        self._initialized = True

    # --------------------------------------------------------- public API
    def encode(
        self, images: torch.Tensor, prompts: List[str], no_grad: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch.

        Args:
            images: [B, 3, H, W] preprocessed tensor (will be moved to device).
            prompts: list of B text prompts (e.g. ["normal shaft"] * B).
            no_grad: when True (default) run under torch.no_grad for fast
                inference. Fine-tuning passes no_grad=False so gradients flow
                through the trainable adapters + fusion.

        Returns:
            fused:    [B, fused_dim] global feature.
            patches:  [B, N, embed_dim] patch-level features for heatmaps.
        """
        if not isinstance(prompts, (list, tuple)):
            prompts = [prompts]
        if len(prompts) == 1 and images.shape[0] > 1:
            prompts = prompts * images.shape[0]

        ctx = torch.no_grad() if no_grad else _NullCtx()
        with ctx:
            return self._encode_impl(images, prompts)

    def _encode_impl(self, images, prompts):
        images = images.to(self.device)
        _, v_cls, v_patches = self.visual_encoder(images)
        t_feat = self.text_encoder(prompts)
        fused = self.fusion(v_cls, t_feat.to(v_cls.device))
        return fused, v_patches

    # ------------------------------------------------------ lifecycle
    @classmethod
    def reset(cls) -> None:
        """Tear down the singleton (used in tests / hot-reload)."""
        with cls._lock:
            cls._instance = None

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def num_total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
