"""Quick-start example: full pipeline with discrimination verification.

Tries pretrained ViT weights first (best discrimination). If the machine is
offline and the download fails, it transparently falls back to a random
backbone so the script still runs end-to-end (scores will be weaker).

    python examples/quickstart.py
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from light_mllmad import MultiCategoryDetector, StationBinding
from light_mllmad.core.shared_encoder import SharedEncoder
from light_mllmad.data import SyntheticGenerator
from light_mllmad.utils.config import SystemConfig
from light_mllmad.utils.visualization import overlay_heatmap
from PIL import Image

# ---- 1. Build detector --------------------------------------------------
SharedEncoder.reset()
cfg = SystemConfig()
cfg.runtime.device = "cpu"
cfg.runtime.allow_cpu_fallback = True
cfg.text.allow_fallback = True       # hash text if CLIP unavailable
try:
    # Probe whether the pretrained ViT can be loaded (network may be off).
    import timm
    timm.create_model("vit_tiny_patch16_224", pretrained=True, num_classes=0)
    cfg.visual.pretrained = True
    print("[quickstart] using PRETRAINED ViT-Tiny backbone (best results)")
except Exception as e:
    cfg.visual.pretrained = False
    print(f"[quickstart] pretrained download failed ({type(e).__name__}); "
          f"falling back to random backbone (weaker scores)")

detector = MultiCategoryDetector(cfg)

# ---- 2. Register 3 categories from 5 normal images each -----------------
gen = SyntheticGenerator(seed=42)
for cat in ["shaft", "buckle", "glue"]:
    detector.register_category(cat, gen.normal(cat, count=5), prompt=f"normal {cat}")
print(f"\nRegistered {len(detector.list_categories())} categories: "
      f"{detector.list_categories()}")

# ---- 3. Bind stations ---------------------------------------------------
stations = StationBinding(detector)
stations.bind("station_001", "shaft")
stations.bind("station_002", "buckle")
stations.bind("station_003", "glue")

# ---- 4. Verify discrimination on the shaft line -------------------------
print("\n--- Shaft line verification (8 normal vs 8 defect) ---")
norm_scores, def_scores = [], []
for _ in range(8):
    r_n = stations.inspect_station("station_001", gen.normal("shaft", count=1)[0])
    norm_scores.append(r_n.score)
    defect_img, mask = gen.defect("shaft", count=1)[0]
    r_d = stations.inspect_station("station_001", defect_img)
    def_scores.append(r_d.score)
    # localization: is the defect region hotter than the rest?
    loc = r_d.heatmap[mask > 0].mean() - r_d.heatmap[mask == 0].mean()

print(f"  NORMAL  mean score = {np.mean(norm_scores):.4f}")
print(f"  DEFECT  mean score = {np.mean(def_scores):.4f}")
print(f"  separation gap     = {np.mean(def_scores) - np.mean(norm_scores):+.4f}")
print(f"  heatmap localization (defect - normal region) = {loc:+.4f}")

from sklearn.metrics import roc_auc_score
labels = [0] * len(norm_scores) + [1] * len(def_scores)
auroc = roc_auc_score(labels, norm_scores + def_scores)
print(f"  image-level AUROC  = {auroc:.4f}")

# ---- 5. Save a defect heatmap overlay -----------------------------------
defect_img, mask = gen.defect("shaft", count=1)[0]
r = stations.inspect_station("station_001", defect_img)
out_dir = "examples/outputs"
os.makedirs(out_dir, exist_ok=True)
if r.is_anomaly:
    overlay = overlay_heatmap(defect_img, r.heatmap)
    Image.fromarray(overlay).save(f"{out_dir}/shaft_defect_heatmap.png")
    print(f"\n  -> saved heatmap to {out_dir}/shaft_defect_heatmap.png")
    print(f"     score={r.score:.4f} threshold={r.threshold:.4f} "
          f"verdict=DEFECTIVE")
else:
    print(f"\n  verdict=OK (score {r.score:.4f} < threshold {r.threshold:.4f})")
