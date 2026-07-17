"""Real MVTec AD evaluation: image-level AUROC + pixel-level AUROC.

Usage:
    python scripts/eval_mvtec.py --dataset /tmp/mvtec_data \
        --categories cable metal_nut capsule --config configs/system.yaml

Reports per-category and mean metrics. Pixel AUROC needs ground-truth masks.
"""
from __future__ import annotations

import argparse
import json
import sys
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from patchforge import MultiCategoryDetector
from patchforge.core.shared_encoder import SharedEncoder
from patchforge.data import MVTecAD
from patchforge.utils.config import SystemConfig, load_config


def _auroc(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def evaluate_category(
    detector: MultiCategoryDetector,
    dataset_root: str,
    category: str,
    n_train: int = 8,
    combine: str = "max",
    image_size_for_mask: int = 256,
) -> Dict[str, float]:
    """Register from n_train normal images, evaluate image+pixel AUROC on test."""
    root = Path(dataset_root) / category
    train_good_dir = root / "train" / "good"
    train_imgs = sorted(train_good_dir.glob("*.png"))
    if not train_imgs:
        return {"category": category, "error": "no train images"}
    # subsample train normals for fast registration
    if len(train_imgs) > n_train:
        idx = np.linspace(0, len(train_imgs) - 1, n_train).astype(int)
        train_imgs = [train_imgs[i] for i in idx]
    normals = [Image.open(p).convert("RGB") for p in train_imgs]
    detector.register_category(category, normals, prompt=f"a photo of a normal {category}")

    # iterate test split
    test_dir = root / "test"
    gt_dir = root / "ground_truth"
    img_labels, img_scores = [], []
    pix_labels, pix_scores = [], []

    for label_dir in sorted(test_dir.iterdir()):
        if not label_dir.is_dir():
            continue
        is_anom = label_dir.name.lower() != "good"
        for img_path in sorted(label_dir.glob("*.png")):
            img = Image.open(img_path).convert("RGB")
            res = detector.inspect(img, category_id=category, combine=combine)
            img_labels.append(int(is_anom))
            img_scores.append(res.score)

            if is_anom:
                mask_path = gt_dir / label_dir.name / f"{img_path.stem}_mask.png"
                if mask_path.exists():
                    mask = Image.open(mask_path).convert("L").resize(
                        (image_size_for_mask, image_size_for_mask), Image.NEAREST
                    )
                    mask = (np.array(mask) > 0).astype(np.uint8).flatten()
                    hm = res.heatmap.flatten()
                    pix_labels.extend(mask.tolist())
                    pix_scores.extend(hm.tolist())

    return {
        "category": category,
        "image_auroc": _auroc(img_labels, img_scores),
        "pixel_auroc": _auroc(pix_labels, pix_scores) if pix_labels else float("nan"),
        "n_test": len(img_labels),
        "n_pos": int(sum(img_labels)),
        "n_train": len(normals),
    }


def main():
    ap = argparse.ArgumentParser(description="Real MVTec AD evaluation")
    ap.add_argument("--dataset", required=True, help="MVTec root with category subfolders")
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--n-train", type=int, default=8, help="normal images used for registration")
    ap.add_argument("--combine", default="max", choices=["max", "cosine_only", "patch_only"])
    ap.add_argument("--reset-encoder", action="store_true", help="rebuild SharedEncoder fresh")
    ap.add_argument("--out", default=None)
    ap.add_argument("--load-tuned", default=None,
                    help="path to tuned encoder checkpoint (adapters+fusion)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.reset_encoder:
        SharedEncoder.reset()
    detector = MultiCategoryDetector(cfg)
    if args.load_tuned:
        ckpt = torch.load(args.load_tuned, map_location=detector.device)
        detector.encoder.visual_encoder.adapters.load_state_dict(ckpt["adapters"])
        detector.encoder.fusion.load_state_dict(ckpt["fusion"])
        print(f"loaded tuned weights from {args.load_tuned}")
        detector.encoder.eval()

    cats = args.categories or sorted([
        d.name for d in Path(args.dataset).iterdir() if d.is_dir()
    ])

    results = []
    for cat in tqdm(cats, desc="categories"):
        try:
            r = evaluate_category(detector, args.dataset, cat,
                                  n_train=args.n_train, combine=args.combine)
        except Exception as e:
            r = {"category": cat, "error": f"{type(e).__name__}: {e}"}
        results.append(r)
        print(f"  {cat}: " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                       for k, v in r.items() if k != "error"))

    # summary
    img_aurocs = [r["image_auroc"] for r in results if "image_auroc" in r and not np.isnan(r["image_auroc"])]
    pix_aurocs = [r["pixel_auroc"] for r in results if "pixel_auroc" in r and not np.isnan(r["pixel_auroc"])]
    print("\n===== Summary =====")
    print(f"  mean image-AUROC = {np.mean(img_aurocs):.4f}  ({len(img_aurocs)} cats)")
    print(f"  mean pixel-AUROC = {np.mean(pix_aurocs):.4f}  ({len(pix_aurocs)} cats)")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"results": results,
                       "mean_image_auroc": float(np.mean(img_aurocs)) if img_aurocs else None,
                       "mean_pixel_auroc": float(np.mean(pix_aurocs)) if pix_aurocs else None,
                       "combine": args.combine, "n_train": args.n_train}, f, indent=2)
        print(f"  saved -> {args.out}")


if __name__ == "__main__":
    main()
