"""一键注册一个或多个品类。

用法示例：
    # 用 MVTec AD 数据集注册 cable / capsule / metal_nut
    python scripts/register_categories.py --dataset data/mvtec_ad \
        --categories cable capsule metal_nut

    # 用合成数据注册 shaft（不需要任何真实数据）
    python scripts/register_categories.py --synthetic shaft --count 10

    # 用某个目录下的全部图片注册一个品类
    python scripts/register_categories.py --dir data/mvtec_ad/cable/train/good --category-id cable
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path
from typing import List

import requests
from PIL import Image


def register_from_dir(base: str, category_id: str, prompt: str, dir_path: Path,
                      limit: int | None = None) -> None:
    files = sorted(p for p in dir_path.iterdir()
                   if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"})
    if not files:
        print(f"  [skip] {dir_path} has no images")
        return
    if limit:
        files = files[:limit]
    payload = []
    for p in files:
        buf = io.BytesIO(); Image.open(p).convert("RGB").save(buf, format="PNG"); buf.seek(0)
        payload.append(("files", (p.name, buf, "image/png")))
    r = requests.post(f"{base}/categories/register",
                      data={"category_id": category_id, "prompt": prompt},
                      files=payload, timeout=300)
    print(f"  register {category_id:>14s}  <- {len(files):3d} files from {dir_path}  "
          f"-> {r.status_code} {r.json()}")


def register_synthetic(base: str, category_id: str, prompt: str, count: int) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from patchforge.data.synthetic import SyntheticGenerator
    gen = SyntheticGenerator(seed=1)
    arrs = gen.normal(category_id, count=count)
    payload = []
    for i, arr in enumerate(arrs):
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG"); buf.seek(0)
        payload.append(("files", (f"{category_id}_{i:03d}.png", buf, "image/png")))
    r = requests.post(f"{base}/categories/register",
                      data={"category_id": category_id, "prompt": prompt},
                      files=payload, timeout=300)
    print(f"  register {category_id:>14s}  <- {count:3d} synthetic normals  "
          f"-> {r.status_code} {r.json()}")


def main() -> None:
    p = argparse.ArgumentParser(description="Register one or more categories to PatchForge")
    p.add_argument("--base", default="http://127.0.0.1:8000",
                   help="PatchForge HTTP base URL")
    p.add_argument("--dataset", help="MVTec-style dataset root containing <category>/train/good/")
    p.add_argument("--categories", nargs="+",
                   help="Category IDs to register from --dataset")
    p.add_argument("--limit", type=int, default=None,
                   help="Max number of train images per category (for quick tests)")
    p.add_argument("--dir", help="Single directory of normal images to register")
    p.add_argument("--category-id", help="Category ID for --dir mode")
    p.add_argument("--prompt", help="Optional prompt (defaults to 'normal <category>')")
    p.add_argument("--synthetic", help="Generate N synthetic normals for this category_id")
    p.add_argument("--count", type=int, default=10, help="Synthetic normal count")
    args = p.parse_args()

    if not any([args.dataset, args.dir, args.synthetic]):
        p.error("Specify one of --dataset, --dir, or --synthetic")

    if args.synthetic:
        prompt = args.prompt or f"normal {args.synthetic}"
        register_synthetic(args.base, args.synthetic, prompt, args.count)

    if args.dir:
        if not args.category_id:
            p.error("--dir requires --category-id")
        prompt = args.prompt or f"normal {args.category_id}"
        register_from_dir(args.base, args.category_id, prompt, Path(args.dir), args.limit)

    if args.dataset:
        for cat in args.categories or []:
            train_good = Path(args.dataset) / cat / "train" / "good"
            if not train_good.is_dir():
                print(f"  [skip] {train_good} does not exist")
                continue
            prompt = args.prompt or f"normal {cat}"
            register_from_dir(args.base, cat, prompt, train_good, args.limit)

    print("done.")


if __name__ == "__main__":
    main()