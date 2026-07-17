"""持久化已注册品类到磁盘，下次启动自动加载。

用法：
    python scripts/persist.py --config configs/system_sota.yaml
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from patchforge.core.shared_encoder import SharedEncoder
from patchforge.core.prototype_manager import PrototypeManager
from patchforge.utils.config import load_config


def main():
    ap = argparse.ArgumentParser(description="Persist prototypes to disk")
    ap.add_argument("--config", default="configs/system_sota.yaml")
    ap.add_argument("--dir", default=None, help="Save directory (default: from config)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    save_dir = args.dir or cfg.storage.prototype_dir

    # 构建 detector 会触发 SharedEncoder 加载 + 从 disk 恢复已有原型
    from patchforge.core.multi_category_detector import MultiCategoryDetector
    detector = MultiCategoryDetector(cfg)

    cats = detector.list_categories()
    if not cats:
        print("没有已注册的品类。请先通过 Web UI 或 CLI 注册。")
        return

    print(f"找到 {len(cats)} 个品类，正在保存到 {save_dir}/ ...")
    saved = detector.proto_manager.save_all(save_dir)
    for name in saved:
        print(f"  ✓ {name}")
    print(f"\n完成！{len(saved)} 个品类已保存到 {save_dir}/")


if __name__ == "__main__":
    main()
