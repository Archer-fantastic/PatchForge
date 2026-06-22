"""Centralized configuration via dataclasses + YAML.

 Keeps every magic number out of the codebase. All modules read from one place.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Dict, Any

import yaml

# ---------------------------------------------------------------------------
# Image / preprocessing
# ---------------------------------------------------------------------------
@dataclass
class ImageConfig:
    input_size: int = 224               # ViT-Tiny native resolution
    heatmap_size: int = 256             # output heatmap resolution
    # ImageNet normalization (ViT backbone expects this)
    mean: tuple = (0.485, 0.456, 0.406)
    std: tuple = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# Visual encoder
# ---------------------------------------------------------------------------
@dataclass
class VisualEncoderConfig:
    # Backbone. Two recommended options:
    #   "vit_tiny_patch16_224"      -> embed_dim=192, ImageNet-supervised (doc default)
    #   "vit_small_patch16_dinov3"  -> embed_dim=384, self-supervised (much stronger AD features)
    # embed_dim/num_patches are auto-inferred from the backbone at build time;
    # the values here are only used to seed the fusion head dims.
    backbone: str = "vit_tiny_patch16_224"
    embed_dim: int = 192
    num_patches: int = 196              # (224/16)^2
    input_size: int = 224               # synced from image.input_size
    pretrained: bool = True
    freeze: bool = True                 # freeze backbone, only train adapters
    adapter_dim: int = 48               # bottleneck adapter inner dim
    adapter_dropout: float = 0.1
    # Multi-layer patch feature aggregation (PatchCore++ trick): take patch
    # tokens from several transformer layers and concatenate them. Captures
    # defects at multiple scales. Empty list [] = last layer only.
    feature_layers: tuple = ()


# ---------------------------------------------------------------------------
# Text encoder (CLIP)
# ---------------------------------------------------------------------------
@dataclass
class TextEncoderConfig:
    # OpenAI CLIP convention: "ViT-B/32"
    clip_model: str = "ViT-B/32"
    embed_dim: int = 512
    prompt_length: int = 8              # learnable prompt tokens (CoOp-style)
    freeze: bool = True
    # When open_clip / clip is unavailable, fall back to a hash-text embedder
    # so the system still runs end-to-end (mostly for tests / offline demo).
    allow_fallback: bool = True


# ---------------------------------------------------------------------------
# Cross-modal fusion
# ---------------------------------------------------------------------------
@dataclass
class FusionConfig:
    visual_dim: int = 192               # CLS token dim
    text_dim: int = 512
    fused_dim: int = 256                # prototype dim; 256 floats = 1KB
    hidden_dim: int = 256
    dropout: float = 0.1


# ---------------------------------------------------------------------------
# Prototype / scoring
# ---------------------------------------------------------------------------
@dataclass
class PrototypeConfig:
    fused_dim: int = 256
    default_threshold: float = 0.5
    patch_grid: int = 14
    heatmap_size: int = 256
    # PatchCore memory bank. When on, the detector scores by nearest-neighbour
    # distance against all stored normal patch features (image-AUROC ~0.99).
    # memory_bank_size = 0 keeps ALL reference patches (no coreset loss).
    use_memory_bank: bool = False
    memory_bank_size: int = 0
    # Image score = mean of the top-q% per-patch NN distances (TVaR@q).
    # q=1.0 (AnomalyDINO default) is the sweet spot across categories.
    score_top_percent: Optional[float] = 1.0
    # --- Auto threshold calibration (no manual tuning needed) ---
    # When a category is registered without an explicit threshold, we run the
    # detector on the same normal training images and pick
    #     threshold = clamp(max(scores) * threshold_quantile, min, max)
    # so that the training set is 100% OK by construction (max*1.05 stays just
    # above the worst training sample). threshold_max=0.5 keeps the knob within
    # the documented 0–0.5 boundary.
    threshold_quantile: float = 1.05
    threshold_min: float = 0.05
    threshold_max: float = 0.5
    # small epsilon to avoid division by zero
    eps: float = 1e-8


# ---------------------------------------------------------------------------
# Storage / runtime
# ---------------------------------------------------------------------------
@dataclass
class StorageConfig:
    type: str = "memory"                # "memory" | "redis"
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    # Directory for prototype persistence (.pt + .json sidecars)
    prototype_dir: str = "prototypes"


# ---------------------------------------------------------------------------
# Runtime / device
# ---------------------------------------------------------------------------
@dataclass
class RuntimeConfig:
    device: str = "auto"                # "auto" | "cuda" | "cpu"
    # When device==cuda but no GPU is present, transparently fall back to CPU
    allow_cpu_fallback: bool = True
    half_precision: bool = False        # fp16 on CUDA
    seed: int = 42


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------
@dataclass
class SystemConfig:
    image: ImageConfig = field(default_factory=ImageConfig)
    visual: VisualEncoderConfig = field(default_factory=VisualEncoderConfig)
    text: TextEncoderConfig = field(default_factory=TextEncoderConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    prototype: PrototypeConfig = field(default_factory=PrototypeConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SystemConfig":
        cfg = cls()
        for section_name, section_data in (data or {}).items():
            if not hasattr(cfg, section_name):
                continue
            section = getattr(cfg, section_name)
            for k, v in (section_data or {}).items():
                if hasattr(section, k):
                    if k in ("mean", "std") and isinstance(v, list):
                        v = tuple(v)
                    setattr(section, k, v)
        return cfg

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_config(path: Optional[str] = None) -> SystemConfig:
    """Load a SystemConfig from a YAML file, or return defaults.

    A missing file is *not* an error — defaults are sensible for a smoke test.
    """
    if path is None or not Path(path).exists():
        return SystemConfig()
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return SystemConfig.from_dict(data)
