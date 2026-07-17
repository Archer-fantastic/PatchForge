"""Unit tests for individual model components (no pretrained download)."""
from __future__ import annotations

import pytest
import torch

from patchforge.models.adapter import BottleneckAdapter, count_adapter_params
from patchforge.models.fusion import CrossModalFusion
from patchforge.models.anomaly_head import AnomalyHead
from patchforge.models.text_encoder import TextEncoder, _HashTextEncoder


def test_adapter_residual_and_shape():
    ad = BottleneckAdapter(dim=192, adapter_dim=48)
    x = torch.randn(2, 197, 192)
    y = ad(x)
    assert y.shape == x.shape
    # zero-init up-proj -> adapter is (near) identity at init
    assert torch.allclose(y, x, atol=1e-5)


def test_adapter_param_estimate():
    # 12 blocks, dim 192, adapter 48
    expected = count_adapter_params(12, 192, 48)
    # each adapter: ln(2*192) + down(192*48+48) + up(48*192+192)
    per_block = 2 * 192 + 192 * 48 + 48 + 48 * 192 + 192
    assert expected == 12 * per_block
    # Architecture doc claims ~0.22M across 12 blocks.
    assert 150_000 < expected < 350_000


def test_fusion_output_shape():
    f = CrossModalFusion()
    v = torch.randn(4, 192)
    t = torch.randn(4, 512)
    out = f(v, t)
    assert out.shape == (4, 256)


def test_anomaly_head_score_range():
    head = AnomalyHead()
    proto = torch.randn(256)
    proto = proto / proto.norm()
    fused = proto.unsqueeze(0) + 0.01 * torch.randn(1, 256)
    score = head.score(fused, proto)
    # identical-ish features -> score near 0
    assert score.item() < 0.1


def test_anomaly_head_heatmap_shape():
    head = AnomalyHead()
    patches = torch.randn(3, 196, 192)
    hm = head.heatmap(patches)
    assert hm.shape == (3, 256, 256)
    assert hm.min() >= -1e-6 and hm.max() <= 1 + 1e-6


def test_hash_text_encoder_deterministic():
    enc = _HashTextEncoder(512)
    a = enc(["normal shaft"])
    b = enc(["normal shaft"])
    assert torch.allclose(a, b)
    c = enc(["normal buckle"])
    # different strings -> different vectors
    assert not torch.allclose(a, c)
