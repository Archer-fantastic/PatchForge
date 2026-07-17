"""MVTec AD dataset loader.

The standard industrial anomaly-detection benchmark:
    <root>/<category>/{train,test}/<good|defect_class>/<image>.png
    <root>/<category>/ground_truth/<defect_class>/<mask>.png

This loader supports both real MVTec layouts and any folder with the same
structure (VisA, custom datasets, etc.).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset

from ..utils.image import ImageLike


@dataclass
class MVTecSample:
    path: str
    category: str
    split: str               # "train" | "test"
    label: str               # "good" | defect type
    is_anomaly: bool
    mask_path: Optional[str] = None


class MVTecAD(Dataset):
    """File-system dataset over an MVTec-style directory tree.

    Args:
        root: dataset root containing category subfolders.
        category: which category to load ("all" loads every category).
        split: "train" | "test" | "all".
        include_masks: load defect masks when present.
    """

    IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

    def __init__(
        self,
        root: str,
        category: str = "all",
        split: str = "all",
        include_masks: bool = True,
    ):
        self.root = Path(root)
        self.category = category
        self.split = split
        self.include_masks = include_masks
        self.samples: List[MVTecSample] = self._scan()
        self._image_cache: Dict[int, Image.Image] = {}

    # ------------------------------------------------------- scan
    def _scan(self) -> List[MVTecSample]:
        samples: List[MVTecSample] = []
        if not self.root.exists():
            return samples

        categories = (
            [self.category] if self.category != "all"
            else sorted([p.name for p in self.root.iterdir() if p.is_dir()])
        )

        for cat in categories:
            cat_dir = self.root / cat
            if not cat_dir.is_dir():
                continue

            splits = [self.split] if self.split != "all" else ["train", "test"]
            for sp in splits:
                sp_dir = cat_dir / sp
                if not sp_dir.is_dir():
                    continue
                for label_dir in sorted(sp_dir.iterdir()):
                    if not label_dir.is_dir():
                        continue
                    label = label_dir.name
                    is_anom = label.lower() != "good"
                    for img_path in sorted(label_dir.iterdir()):
                        if img_path.suffix.lower() not in self.IMAGE_EXTS:
                            continue
                        mask_path = None
                        if is_anom and self.include_masks:
                            stem = img_path.stem
                            mask_path = str(
                                cat_dir / "ground_truth" / label /
                                f"{stem}_mask.png"
                            )
                            if not Path(mask_path).exists():
                                mask_path = None
                        samples.append(MVTecSample(
                            path=str(img_path), category=cat, split=sp,
                            label=label, is_anomaly=is_anom, mask_path=mask_path,
                        ))
        return samples

    # ------------------------------------------------------- access
    def __len__(self) -> int:
        return len(self.samples)

    def load_image(self, idx: int) -> Image.Image:
        return Image.open(self.samples[idx].path).convert("RGB")

    def load_mask(self, idx: int) -> Optional[np.ndarray]:
        s = self.samples[idx]
        if s.mask_path is None:
            return None
        m = Image.open(s.mask_path).convert("L")
        m = m.resize((self.load_image(idx).size), Image.NEAREST)
        return (np.array(m) > 0).astype(np.uint8)

    def __getitem__(self, idx: int) -> Tuple[Image.Image, MVTecSample]:
        return self.load_image(idx), self.samples[idx]

    def categories(self) -> List[str]:
        return sorted({s.category for s in self.samples})

    def split_by(self, **kwargs) -> List[MVTecSample]:
        """Filter samples, e.g. split_by(category="bottle", is_anomaly=False)."""
        out = []
        for s in self.samples:
            if all(getattr(s, k) == v for k, v in kwargs.items()):
                out.append(s)
        return out

    def summary(self) -> str:
        lines = [f"MVTecAD(root={self.root})  total={len(self.samples)}"]
        for cat in self.categories():
            n_train = sum(1 for s in self.samples if s.category == cat and s.split == "train")
            n_test_good = sum(1 for s in self.samples if s.category == cat and s.split == "test" and not s.is_anomaly)
            n_test_bad = sum(1 for s in self.samples if s.category == cat and s.split == "test" and s.is_anomaly)
            lines.append(f"  {cat}: train={n_train}, test_good={n_test_good}, test_bad={n_test_bad}")
        return "\n".join(lines)
