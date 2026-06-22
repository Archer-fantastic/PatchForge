"""Synthetic data generator — lets the project run & smoke-test with zero data.

Generates per-category "normal" texture patterns and injects defects to
create anomalies, with matching pixel masks. Useful for:
    - CI smoke tests (no MVTec download)
    - quick end-to-end demos
    - threshold calibration before real data arrives
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Per-category base texture templates (deterministic per category seed)
# ---------------------------------------------------------------------------
def _generate_normal(category: str, size: int = 256, rng: Optional[random.Random] = None) -> np.ndarray:
    """Generate a 'normal' looking texture unique to a category name."""
    rng = rng or random.Random(hash(category) & 0xFFFFFFFF)
    base = rng.randint(30, 200)
    img = np.full((size, size, 3), base, dtype=np.float32)

    style = rng.choice(["dots", "stripes", "grid", "gradient"])
    if style == "dots":
        for _ in range(rng.randint(20, 60)):
            y, x = rng.randint(0, size - 1), rng.randint(0, size - 1)
            r = rng.randint(3, 10)
            cv2_like = (slice(max(0, y - r), min(size, y + r)),
                        slice(max(0, x - r), min(size, x + r)))
            img[cv2_like[0], cv2_like[1]] += rng.randint(-15, 15)
    elif style == "stripes":
        period = rng.randint(8, 20)
        for i in range(size):
            if (i // period) % 2 == 0:
                img[i, :, :] += 10
    elif style == "grid":
        img[::8, :, :] += 8
        img[:, ::8, :] += 8
    elif style == "gradient":
        grad = np.linspace(0, 30, size, dtype=np.float32)
        img += grad[:, None, None]

    # mild noise
    img += rng.gauss(0, 1) * np.random.RandomState(rng.randint(0, 2 ** 31)).randn(size, size, 3)
    return np.clip(img, 0, 255).astype(np.uint8)


def _inject_defect(img: np.ndarray, rng: Optional[random.Random] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Inject a random defect; return (defective_image, mask)."""
    rng = rng or random.Random()
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    kind = rng.choice(["scratch", "stain", "hole"])

    out = img.copy()
    if kind == "scratch":
        y = rng.randint(0, h)
        x0, x1 = sorted([rng.randint(0, w - 1), rng.randint(0, w - 1)])
        thickness = rng.randint(2, 5)
        y0 = max(0, y - thickness // 2)
        y1 = min(h, y + thickness // 2 + 1)
        out[y0:y1, x0:x1] = 0
        mask[y0:y1, x0:x1] = 1
    elif kind == "stain":
        cy, cx = rng.randint(20, h - 20), rng.randint(20, w - 20)
        r = rng.randint(8, 18)
        yy, xx = np.ogrid[:h, :w]
        circle = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
        out[circle] = out[circle].astype(np.int32).clip(0, 255)
        out[circle] = np.clip(out[circle].astype(np.int32) + rng.randint(60, 120), 0, 255)
        mask[circle] = 1
    else:  # hole
        cy, cx = rng.randint(20, h - 20), rng.randint(20, w - 20)
        r = rng.randint(4, 10)
        yy, xx = np.ogrid[:h, :w]
        circle = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
        out[circle] = 0
        mask[circle] = 1
    return out, mask


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
class SyntheticGenerator:
    """Create synthetic normal/defect image pairs for one or more categories."""

    def __init__(self, seed: int = 42, size: int = 256):
        self.size = size
        self.rng = random.Random(seed)

    def normal(self, category: str, count: int = 1) -> List[np.ndarray]:
        return [_generate_normal(category, self.size, self.rng) for _ in range(count)]

    def defect(self, category: str, count: int = 1) -> List[Tuple[np.ndarray, np.ndarray]]:
        out = []
        for base in self.normal(category, count):
            out.append(_inject_defect(base, self.rng))
        return out

    def to_directory(
        self,
        categories: List[str],
        root: str,
        n_train: int = 8,
        n_test_good: int = 5,
        n_test_bad: int = 5,
    ) -> str:
        """Write an MVTec-shaped directory tree to disk and return root."""
        root = Path(root)
        for cat in categories:
            for base in (root / cat / "train" / "good",
                         root / cat / "test" / "good"):
                base.mkdir(parents=True, exist_ok=True)
            for i, im in enumerate(self.normal(cat, n_train)):
                Image.fromarray(im).save(root / cat / "train" / "good" / f"{i:03d}.png")
            for i, im in enumerate(self.normal(cat, n_test_good)):
                Image.fromarray(im).save(root / cat / "test" / "good" / f"{i:03d}.png")
            for i, (im, mask) in enumerate(self.defect(cat, n_test_bad)):
                defect_dir = root / cat / "test" / "defect"
                defect_dir.mkdir(parents=True, exist_ok=True)
                (root / cat / "ground_truth" / "defect").mkdir(parents=True, exist_ok=True)
                Image.fromarray(im).save(defect_dir / f"{i:03d}.png")
                Image.fromarray(mask * 255).save(
                    root / cat / "ground_truth" / "defect" / f"{i:03d}_mask.png"
                )
        return str(root)
