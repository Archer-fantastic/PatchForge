"""批量注册 MVTec AD 品类并持久化到 prototypes/ 目录。

用法：
    python scripts/batch_register.py --dataset "Z:/14-调试数据/lxm/Dataset/mvtec_anomaly_detection" --config configs/system_sota.yaml --limit 20
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image
from tqdm import tqdm

from patchforge import MultiCategoryDetector
from patchforge.core.shared_encoder import SharedEncoder
from patchforge.utils.config import load_config


def main():
    ap = argparse.ArgumentParser(description="Batch register + persist MVTec AD categories")
    ap.add_argument("--dataset", required=True, help="MVTec AD root directory")
    ap.add_argument("--config", default="configs/system_sota.yaml")
    ap.add_argument("--categories", nargs="*", default=None,
                    help="Categories to register (default: all subdirs)")
    ap.add_argument("--limit", type=int, default=None,
                    help="Max train images per category (None = all)")
    ap.add_argument("--save-dir", default="prototypes",
                    help="Directory to save .pt files")
    args = ap.parse_args()

    dataset_root = Path(args.dataset)
    if args.categories:
        cats = args.categories
    else:
        cats = sorted([d.name for d in dataset_root.iterdir()
                       if d.is_dir() and (d / "train" / "good").is_dir()])

    print(f"品类列表: {cats}")
    print(f"配置: {args.config}")
    print(f"每类最多 {args.limit or '全部'} 张训练图")
    print()

    cfg = load_config(args.config)
    # 强制使用 GPU（如果可用）
    import torch
    if torch.cuda.is_available():
        cfg.runtime.device = "cuda"
        print(f"使用 GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("使用 CPU")
    SharedEncoder.reset()  # 重置单例，确保用新设备重建
    detector = MultiCategoryDetector(cfg)

    for cat in tqdm(cats, desc="注册品类"):
        train_dir = dataset_root / cat / "train" / "good"
        if not train_dir.is_dir():
            print(f"  [跳过] {cat}: 没有 train/good/ 目录")
            continue

        images = sorted(p for p in train_dir.rglob("*")
                        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"})
        if not images:
            print(f"  [跳过] {cat}: 没有图片")
            continue

        if args.limit and len(images) > args.limit:
            images = images[:args.limit]

        print(f"  {cat}: 加载 {len(images)} 张图片...")
        pil_images = [Image.open(p).convert("RGB") for p in tqdm(images, desc=f"  加载图片", leave=False)]

        tqdm.write(f"  {cat}: 注册中...")
        detector.register_category(cat, pil_images, prompt=f"a photo of a normal {cat}")
        tqdm.write(f"  {cat}: ✓ 已注册")

    # 持久化
    print(f"\n正在保存到 {args.save_dir}/ ...")
    saved = detector.proto_manager.save_all(args.save_dir)
    for name in saved:
        print(f"  ✓ {name}")
    print(f"\n完成！{len(saved)} 个品类已保存到 {args.save_dir}/")


if __name__ == "__main__":
    main()
