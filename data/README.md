# Datasets

This directory holds datasets used for training and evaluation. Datasets are
**not** bundled with this repository — they are copyrighted by their
respective owners and must be downloaded separately.

> ⚠️ Each dataset below has its own license. Please read and respect it.

## MVTec AD

Industrial anomaly-detection benchmark used in this project's evaluation.

- **Homepage:** https://www.mvtec.com/company/research/datasets/mvtec-ad
- **Paper:** Bergmann et al., *The MVTec Anomaly Detection Dataset (MVTec AD)*, CVPR 2019
- **License:** CC BY-NC-SA 4.0 (non-commercial)
- **Download:** register at the MVTec homepage and download `mvtec_anomaly_detection.tar.xz`

### Expected layout

After extracting, place the dataset here so the directory looks like:

```
data/
└── mvtec_ad/
    ├── cable/
    │   ├── train/good/*.png
    │   ├── test/good/*.png
    │   ├── test/<defect_type>/*.png
    │   └── ground_truth/<defect_type>/*.png   # masks, for pixel-AUROC
    ├── capsule/
    ├── metal_nut/
    └── ... (15 categories total)
```

### Quick start

```bash
# After downloading mvtec_anomaly_detection.tar.xz into data/
cd data
tar -xf mvtec_anomaly_detection.tar.xz
# Should produce data/mvtec_ad/<category>/...
```

Then run evaluation:

```bash
python scripts/eval_mvtec.py \
  --dataset data/mvtec_ad \
  --categories cable capsule metal_nut \
  --config configs/system_sota.yaml \
  --n-train 9999
```

## VisA (optional)

PatchForge's dataset loader is layout-agnostic — any dataset following the
same `train/good` + `test/<class>` structure works. [VisA](https://amazon-science.github.io/visa/)
is another common option; drop it under `data/visa/` with the same layout.

## Using your own data

For production deployment you only need a handful of **normal** images per
category. Organize them in any folder and register:

```bash
python scripts/register_categories.py \
  --dir path/to/your/normal_images \
  --category-id my_product
```

The detection threshold is auto-calibrated from the normal samples at
registration time (see README §Threshold Calibration).
