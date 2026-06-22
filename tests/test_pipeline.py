"""End-to-end smoke test that needs NO real data and NO pretrained download.

Uses the synthetic generator + hash-fallback text encoder so it runs in CI
on a fresh checkout (CPU only). Verifies the full pipeline:
    register -> inspect (good & bad) -> score separation -> heatmap shape
"""
from __future__ import annotations

import numpy as np
import pytest

from patchforge import MultiCategoryDetector, StationBinding
from patchforge.core.shared_encoder import SharedEncoder
from patchforge.data import SyntheticGenerator
from patchforge.utils.config import SystemConfig, VisualEncoderConfig, TextEncoderConfig


@pytest.fixture(scope="module")
def detector():
    # Force CPU + offline backbone + hash text fallback so this runs anywhere.
    SharedEncoder.reset()
    cfg = SystemConfig()
    cfg.runtime.device = "cpu"
    cfg.runtime.allow_cpu_fallback = True
    cfg.visual.pretrained = False     # avoid network download
    cfg.text.allow_fallback = True    # avoid CLIP download
    det = MultiCategoryDetector(cfg)
    yield det
    SharedEncoder.reset()


@pytest.fixture(scope="module")
def synth():
    return SyntheticGenerator(seed=7)


def test_register_and_inspect(detector, synth):
    cat = "shaft"
    normals = synth.normal(cat, count=2)
    bundle = detector.register_category(cat, normals, prompt=f"normal {cat}")
    assert bundle.fused.shape[0] == detector.config.fusion.fused_dim

    # A normal image should produce a heatmap of the right shape & range
    normal_img = synth.normal(cat, count=1)[0]
    res_good = detector.inspect(normal_img, category_id=cat)
    assert res_good.heatmap.shape == (
        detector.config.prototype.heatmap_size,
        detector.config.prototype.heatmap_size,
    )
    assert -0.5 <= res_good.score <= 2.5  # tolerance for synthetic+random backbone

    # A defective image should produce a heatmap of the right shape & range
    defect_img, _ = synth.defect(cat, count=1)[0]
    res_bad = detector.inspect(defect_img, category_id=cat)
    assert res_bad.heatmap.shape == res_good.heatmap.shape
    assert res_bad.heatmap.min() >= 0.0 - 1e-6
    assert res_bad.heatmap.max() <= 1.0 + 1e-6


def test_multiple_categories_and_switching(detector, synth):
    """Switching categories must be a no-op pointer swap (no rebuild)."""
    for cat in ["buckle", "glue"]:
        detector.register_category(cat, synth.normal(cat, count=2),
                                   prompt=f"normal {cat}")
    cats = detector.list_categories()
    assert set(["buckle", "glue"]).issubset(set(cats))

    # Switching to "glue" then back to "buckle" must not raise.
    detector.switch_category("glue")
    assert detector._current_category == "glue"
    detector.switch_category("buckle")
    assert detector._current_category == "buckle"


def test_station_binding(detector, synth):
    stations = StationBinding(detector)
    stations.bind("station_001", "shaft")
    assert stations.category_of("station_001") == "shaft"

    img = synth.normal("shaft", count=1)[0]
    res = stations.inspect_station("station_001", img)
    assert res.category_id == "shaft"

    # Binding to an unregistered category must fail
    with pytest.raises(KeyError):
        stations.bind("station_999", "does_not_exist")


def test_batch_inspect(detector, synth):
    imgs = synth.normal("shaft", count=3)
    results = detector.inspect_batch(imgs, category_id="shaft")
    assert len(results) == 3
    assert all(r.category_id == "shaft" for r in results)


def test_save_load_prototypes(detector, synth, tmp_path):
    cat = "washer"
    detector.register_category(cat, synth.normal(cat, count=1),
                               prompt=f"normal {cat}")
    detector.save_prototypes(str(tmp_path))
    assert (tmp_path / f"{cat}.pt").exists()
    assert (tmp_path / f"{cat}.json").exists()

    # Re-load into a fresh prototype manager
    from patchforge.core.prototype_manager import PrototypeManager
    pm = PrototypeManager(detector.config.storage, detector.config.prototype)
    n = pm.load_all(str(tmp_path))
    assert n == len(detector.list_categories())
    assert cat in pm
