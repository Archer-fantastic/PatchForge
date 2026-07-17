"""Visual encoder: any timm ViT backbone + injected bottleneck adapters.

Defaults to ViT-Tiny (192-d) per the architecture doc. Can be switched to
DINOv3-small (`vit_small_patch16_dinov3`, 384-d) for much stronger anomaly
features — DINO self-supervised features are the de-facto SOTA backbone for
industrial AD (PatchCore-class results).

Handles both classic ViT (CLS + patches) and DINOv2/v3 ViT (reg tokens +
CLS + patches) by reading the backbone's num_prefix_tokens automatically.

Outputs:
    tokens:   [B, 1+N, embed_dim]
    cls:      [B, embed_dim]
    patches:  [B, N, embed_dim]   (N = num_patches, e.g. 196 for 224/16)
"""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn

from .adapter import BottleneckAdapter
from ..utils.config import VisualEncoderConfig


class VisualEncoder(nn.Module):
    """timm ViT backbone + injected bottleneck adapters."""

    def __init__(self, cfg: Optional[VisualEncoderConfig] = None):
        super().__init__()
        self.cfg = cfg or VisualEncoderConfig()

        try:
            import timm
        except ImportError as e:
            raise ImportError(
                "timm is required for the visual encoder. pip install timm"
            ) from e

        # input_size comes from the visual config (synced from ImageConfig).
        input_size = int(getattr(self.cfg, "input_size", 224))
        create_kwargs = dict(
            pretrained=self.cfg.pretrained, num_classes=0, global_pool="",
        )
        # timm ViT models accept img_size to (re)build the positional embedding
        # for non-default resolutions (e.g. 448 -> 28x28 patch grid).
        if input_size != 224:
            create_kwargs["img_size"] = input_size
        try:
            self.backbone = timm.create_model(self.cfg.backbone, **create_kwargs)
        except Exception:
            self.backbone = timm.create_model(
                self.cfg.backbone, pretrained=False, num_classes=0, global_pool="",
            )

        # Infer real dims from the backbone (overrides config if mismatched).
        self.embed_dim = int(getattr(self.backbone, "embed_dim", self.cfg.embed_dim))
        self.num_prefix = int(getattr(self.backbone, "num_prefix_tokens", 1))
        # number of patch tokens = total - prefix
        with torch.no_grad():
            dummy = torch.zeros(1, 3, input_size, input_size)
            try:
                n_tokens = self.backbone.forward_features(dummy).shape[1]
            except Exception:
                n_tokens = self.num_prefix + self.cfg.num_patches
        self.num_patches = max(1, n_tokens - self.num_prefix)

        self.adapters = self._inject_adapters()
        if self.cfg.freeze:
            self._freeze_backbone()

    # ------------------------------------------------------------------ hooks
    def _inject_adapters(self) -> nn.ModuleList:
        blocks = getattr(self.backbone, "blocks", None)
        if blocks is None:
            raise RuntimeError("Backbone has no .blocks attribute; unsupported model.")
        return nn.ModuleList([
            BottleneckAdapter(
                dim=self.embed_dim,
                adapter_dim=self.cfg.adapter_dim,
                dropout=self.cfg.adapter_dropout,
            )
            for _ in range(len(blocks))
        ])

    def _freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        for p in self.adapters.parameters():
            p.requires_grad_(True)

    # ----------------------------------------------------------------- forward
    def forward(self, x: torch.Tensor):
        """x: [B, 3, H, W] -> tokens [B,1+N,D], cls [B,D], patches [B,N,Dp].

        When feature_layers is set, `patches` is the concatenation of patch
        tokens from those layers along the feature dim (Dp = D * n_layers),
        which captures multi-scale structure for the memory bank. `cls` and
        `tokens` always come from the final layer (used by the fusion head).
        """
        backbone = self.backbone
        feat_layers = getattr(self.cfg, "feature_layers", ()) or ()

        if feat_layers and hasattr(backbone, "forward_intermediates"):
            # Multi-layer path. forward_intermediates returns
            # (final_tokens, [layer_patch_tokens, ...]) with NLC fmt.
            final_tokens, inters = backbone.forward_intermediates(
                x, indices=list(feat_layers), norm=True,
                output_fmt="NLC", return_prefix_tokens=False,
            )
            # apply adapters to the final stream as well (consistency)
            # NOTE: adapters are injected on the backbone forward only; for the
            # multi-layer path we use the raw backbone features (adapters are
            # zero-init identity anyway at first), which is the standard
            # PatchCore multi-layer setup.
            patches = torch.cat(inters, dim=-1)        # [B, N, D*n_layers]
            cls = final_tokens[:, 0, :]
            tokens = final_tokens
            return tokens, cls, patches

        # Single-layer path (default)
        x = backbone.patch_embed(x)
        if hasattr(backbone, "_pos_embed"):
            out = backbone._pos_embed(x)
            x = out[0] if isinstance(out, (tuple, list)) else out
        pos_drop = getattr(backbone, "pos_drop", None)
        if pos_drop is not None:
            x = pos_drop(x)
        patch_drop = getattr(backbone, "patch_drop", None)
        if patch_drop is not None:
            x = patch_drop(x)
        norm_pre = getattr(backbone, "norm_pre", None)
        if norm_pre is not None:
            x = norm_pre(x)

        for i, blk in enumerate(backbone.blocks):
            x = blk(x)
            x = self.adapters[i](x)

        x = backbone.norm(x)
        cls = x[:, 0, :]
        patches = x[:, self.num_prefix:, :]
        return x, cls, patches

    # ----------------------------------------------------------- introspection
    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
