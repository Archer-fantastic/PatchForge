"""Image loading & preprocessing utilities.

Single source of truth for the transforms applied to every image that enters
the system — both at registration time and at inspection time. They MUST match.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Union, List

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from .config import ImageConfig

ImageLike = Union[str, Path, Image.Image, np.ndarray, torch.Tensor]


def _to_pil(img: ImageLike) -> Image.Image:
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, (str, Path)):
        return Image.open(img).convert("RGB")
    if isinstance(img, np.ndarray):
        return Image.fromarray(img.astype("uint8")).convert("RGB")
    if isinstance(img, torch.Tensor):
        arr = (img.detach().cpu().numpy() * 255).astype("uint8")
        if arr.ndim == 3 and arr.shape[0] in (1, 3):  # CHW -> HWC
            arr = np.transpose(arr, (1, 2, 0))
        return Image.fromarray(arr).convert("RGB")
    raise TypeError(f"Unsupported image type: {type(img)}")


def build_transform(cfg: ImageConfig) -> T.Compose:
    """Build the canonical eval transform from an ImageConfig."""
    return T.Compose([
        T.Resize((cfg.input_size, cfg.input_size), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=list(cfg.mean), std=list(cfg.std)),
    ])


class ImageProcessor:
    """Wraps the canonical transform + batch tensor assembly."""

    def __init__(self, cfg: ImageConfig):
        self.cfg = cfg
        self.transform = build_transform(cfg)

    @torch.no_grad()
    def preprocess(self, img: ImageLike) -> torch.Tensor:
        """Preprocess a single image -> [C, H, W] tensor (CPU)."""
        return self.transform(_to_pil(img))

    @torch.no_grad()
    def preprocess_batch(self, images: Union[ImageLike, List[ImageLike]]) -> torch.Tensor:
        """Preprocess one or many images -> [B, C, H, W] tensor (CPU)."""
        if not isinstance(images, (list, tuple)):
            images = [images]
        tensors = [self.preprocess(im) for im in images]
        return torch.stack(tensors, dim=0)
