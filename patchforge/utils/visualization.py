"""Heatmap overlay / anomaly visualization."""
from __future__ import annotations

from typing import Optional, Union

import numpy as np
from PIL import Image


def heatmap_to_rgb(
    heatmap: np.ndarray,
    colormap: str = "jet",
) -> np.ndarray:
    """Map a [H, W] float heatmap in [0,1] to a [H, W, 3] uint8 RGB array."""
    hm = np.clip(heatmap, 0.0, 1.0)
    hm = (hm * 255).astype(np.uint8)
    try:
        import cv2  # optional but usually present
        cmap = getattr(cv2, f"COLORMAP_{colormap.upper()}", cv2.COLORMAP_JET)
        colored = cv2.applyColorMap(hm, cmap)
        return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    except Exception:
        # Pure-numpy fallback (a simple red-white-blue ramp)
        colored = np.zeros((hm.shape[0], hm.shape[1], 3), dtype=np.uint8)
        norm = hm.astype(np.float32) / 255.0
        colored[..., 0] = (norm * 255).astype(np.uint8)                 # R
        colored[..., 1] = ((0.5 - np.abs(norm - 0.5)) * 2 * 200).astype(np.uint8)  # G
        colored[..., 2] = ((1.0 - norm) * 255).astype(np.uint8)         # B
        return colored


def overlay_heatmap(
    image: Union[np.ndarray, Image.Image],
    heatmap: np.ndarray,
    alpha: float = 0.5,
    colormap: str = "jet",
) -> np.ndarray:
    """Overlay a heatmap on an image. Image can be HxWx3 uint8 or PIL."""
    if isinstance(image, Image.Image):
        image = np.array(image.convert("RGB"))
    if image.dtype != np.uint8:
        image = (np.clip(image, 0, 1) * 255).astype(np.uint8)

    hm_rgb = heatmap_to_rgb(heatmap, colormap)
    # Resize heatmap to image size if mismatched (pure PIL, no cv2 dep at this step)
    if hm_rgb.shape[:2] != image.shape[:2]:
        hm_pil = Image.fromarray(hm_rgb).resize((image.shape[1], image.shape[0]), Image.BILINEAR)
        hm_rgb = np.array(hm_pil)
    blended = (image.astype(np.float32) * (1 - alpha) + hm_rgb.astype(np.float32) * alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)
