"""CLI: register a category from a folder of normal images.

Examples:
    python -m light_mllmad.scripts.register_category \
        --category shaft --normal-dir ./data/shaft_train --prompt "normal shaft" \
        --threshold 0.5 --config configs/system.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from ..core import MultiCategoryDetector
from ..utils.config import load_config

EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def main():
    ap = argparse.ArgumentParser(description="Register a category from normal images")
    ap.add_argument("--category", required=True)
    ap.add_argument("--normal-dir", required=True, help="Folder of normal images")
    ap.add_argument("--prompt", default="normal")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--save-dir", default=None, help="Where to persist prototype")
    args = ap.parse_args()

    cfg = load_config(args.config)
    detector = MultiCategoryDetector(cfg)

    img_dir = Path(args.normal_dir)
    if not img_dir.is_dir():
        raise SystemExit(f"Not a directory: {img_dir}")

    images = [Image.open(p).convert("RGB")
              for p in sorted(img_dir.iterdir()) if p.suffix.lower() in EXTS]
    if not images:
        raise SystemExit(f"No images found in {img_dir}")

    proto = detector.register_category(
        args.category, images, prompt=args.prompt, threshold=args.threshold
    )
    print(f"Registered [{args.category}] from {len(images)} images, "
          f"prototype dim={proto.shape[0]}, "
          f"footprint={proto.numel()*4} bytes")

    if args.save_dir:
        detector.proto_manager.save(args.category, args.save_dir)
        print(f"Saved prototype to {args.save_dir}/{args.category}.pt")


if __name__ == "__main__":
    main()
