"""一次性将内存中已注册的所有品类持久化到 prototypes/ 目录"""
from __future__ import annotations

import argparse
import requests

def main():
    ap = argparse.ArgumentParser(description="Save all registered categories to disk")
    ap.add_argument("--base", default="http://127.0.0.1:8000",
                    help="PatchForge HTTP base URL")
    args = ap.parse_args()

    # 先列出所有已注册品类
    resp = requests.get(f"{args.base}/categories")
    resp.raise_for_status()
    data = resp.json()
    categories = data.get("categories", [])
    
    if not categories:
        print("没有已注册的品类")
        return

    print(f"找到 {len(categories)} 个已注册品类:")
    for cat in categories:
        print(f"  - {cat['category_id']} ({cat['num_samples']} samples, threshold={cat.get('threshold', 'N/A')})")
    
    # 通过 save 端点持久化
    print("\n正在持久化...")
    for cat in categories:
        cat_id = cat['category_id']
        resp = requests.post(f"{args.base}/categories/{cat_id}/save")
        if resp.status_code == 200:
            print(f"  ✓ {cat_id} 已保存")
        elif resp.status_code == 404:
            print(f"  ✗ {cat_id} 端点不存在，请确认服务是否支持 save API")
        else:
            print(f"  ✗ {cat_id} 保存失败: {resp.status_code} {resp.text}")
    
    print("\n完成！下次启动服务时会自动从 prototypes/ 目录加载。")

if __name__ == "__main__":
    main()
