"""Demo: start the HTTP service and call it from Python (requests).

    python examples/serve_demo.py
"""
import io
import subprocess
import sys
import time

import requests
from PIL import Image
import numpy as np

sys.path.insert(0, "..")
from light_mllmad.data import SyntheticGenerator  # noqa: E402


def main():
    # 1. Start the service in a subprocess
    env = {**__import__("os").environ,
           "LIGHT_MLLMAD_CONFIG": "configs/system.yaml"}
    proc = subprocess.Popen(
        [sys.executable, "-m", "light_mllmad.serving.app",
         "--host", "127.0.0.1", "--port", "8765"],
        env=env,
    )
    try:
        # wait for health
        base = "http://127.0.0.1:8765"
        for _ in range(60):
            try:
                if requests.get(f"{base}/health", timeout=1).status_code == 200:
                    break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("service did not come up")

        # 2. Register a category with a synthetic normal image
        gen = SyntheticGenerator(seed=1)
        img = Image.fromarray(gen.normal("shaft", count=1)[0])
        buf = io.BytesIO(); img.save(buf, format="PNG"); buf.seek(0)
        r = requests.post(
            f"{base}/categories/register",
            data={"category_id": "shaft", "prompt": "normal shaft"},
            files={"files": ("shaft.png", buf, "image/png")},
        )
        print("register:", r.json())

        # 3. Inspect a defective image
        defect_img, _ = gen.defect("shaft", count=1)[0]
        buf = io.BytesIO(); Image.fromarray(defect_img).save(buf, format="PNG"); buf.seek(0)
        r = requests.post(
            f"{base}/inspect/shaft",
            files={"file": ("defect.png", buf, "image/png")},
        )
        j = r.json()
        print("inspect:", {k: v for k, v in j.items() if k != "heatmap_png_b64"})
        print("  heatmap_png_b64 length:", len(j.get("heatmap_png_b64") or ""))
    finally:
        proc.terminate()
        proc.wait()


if __name__ == "__main__":
    main()
