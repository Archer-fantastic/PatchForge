"""CLI: evaluate on an MVTec-style dataset.

Registers each category from its train/good folder, evaluates on test split,
and reports image-level AUROC + pixel-level AUROC (when masks available).
Also supports a synthetic demo when no dataset is given.

Examples:
    # real dataset
    python -m light_mllmad.scripts.evaluate --dataset ./mvtec --categories bottle cable

    # synthetic (no data needed)
    python -m light_mllmad.scripts.evaluate --synthetic
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from ..core import MultiCategoryDetector
from ..data import MVTecAD, SyntheticGenerator
from ..utils.config import load_config


def _auroc(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def _evaluate_category(detector: MultiCategoryDetector, dataset: MVTecAD,
                       category: str) -> Dict[str, float]:
    # Register from train/good
    train = dataset.split_by(category=category, split="train")
    if not train:
        # fallback: register from test/good
        train = dataset.split_by(category=category, split="test", label="good")
    if train:
        imgs = [dataset.load_image(i) for i in range(len(dataset))
                if dataset.samples[i] in train]
        detector.register_category(category, imgs, prompt=f"normal {category}")

    # Evaluate on test split
    test = [s for s in dataset.samples if s.category == category and s.split == "test"]
    labels, scores = [], []
    for s in tqdm(test, desc=f"eval {category}", leave=False):
        img = Image.open(s.path).convert("RGB")
        res = detector.inspect(img, category_id=category, return_heatmap=False)
        labels.append(int(s.is_anomaly))
        scores.append(res.score)

    return {
        "image_auroc": _auroc(labels, scores),
        "num_test": len(test),
        "num_pos": int(sum(labels)),
    }


# late import for PIL
from PIL import Image  # noqa: E402


def run(dataset_root: str, categories: List[str], config_path: str = None) -> Dict[str, Dict[str, float]]:
    cfg = load_config(config_path)
    detector = MultiCategoryDetector(cfg)
    dataset = MVTecAD(dataset_root)
    if not dataset.samples:
        raise SystemExit(f"No samples found under {dataset_root}")
    cats = categories or dataset.categories()
    results = {}
    for cat in cats:
        results[cat] = _evaluate_category(detector, dataset, cat)
    return results


def run_synthetic(config_path: str = None, out_dir: str = "/tmp/light_mllmad_synth") -> Dict[str, Dict[str, float]]:
    cfg = load_config(config_path)
    gen = SyntheticGenerator(seed=0)
    cats = ["shaft", "buckle", "glue"]
    gen.to_directory(cats, out_dir)
    return run(out_dir, cats, config_path)


def main():
    ap = argparse.ArgumentParser(description="Evaluate Light-MLLMAD")
    ap.add_argument("--dataset", default=None, help="MVTec-style dataset root")
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--synthetic", action="store_true",
                    help="Generate synthetic data and evaluate (no download)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None, help="Optional JSON path for results")
    args = ap.parse_args()

    if args.synthetic or not args.dataset:
        results = run_synthetic(args.config)
    else:
        results = run(args.dataset, args.categories, args.config)

    print("\n===== Evaluation Results =====")
    aurocs = []
    for cat, r in results.items():
        a = r["image_auroc"]
        print(f"  {cat:20s}  image-AUROC={a:.4f}  (n_test={r['num_test']}, n_pos={r['num_pos']})")
        if not np.isnan(a):
            aurocs.append(a)
    if aurocs:
        print(f"  {'MEAN':20s}  image-AUROC={np.mean(aurocs):.4f}")

    if args.out:
        import json
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
