"""Unit tests for the PatchCore memory bank."""
import numpy as np
import pytest
import torch

from patchforge.models.memory_bank import PatchMemoryBank


def test_memory_bank_build_and_score():
    D = 64
    bank = PatchMemoryBank(embedding_dim=D, max_size=50, coreset_ratio=0.1)
    # build from 8 normals, 196 patches each
    feats = torch.randn(8, 196, D)
    mem = bank.build(feats)
    assert mem.ndim == 2 and mem.shape[1] == D
    assert mem.shape[0] <= 50
    assert bank.memory is not None

    # score a batch
    test = torch.randn(4, 196, D)
    img_score, patch_dist = bank.score(test, topk_img=1)
    assert img_score.shape == (4,)
    assert patch_dist.shape == (4, 196)
    assert (img_score >= 0).all() and (img_score <= 1 + 1e-4).all()


def test_memory_bank_coreset_smaller_than_input():
    bank = PatchMemoryBank(embedding_dim=32, max_size=20)
    feats = torch.randn(5, 196, 32)  # 980 patches
    mem = bank.build(feats)
    assert mem.shape[0] == 20  # capped at max_size


def test_memory_bank_heatmap_shape():
    bank = PatchMemoryBank(embedding_dim=16, max_size=10)
    bank.build(torch.randn(2, 196, 16))
    _, patch_dist = bank.score(torch.randn(3, 196, 16))
    hm = bank.heatmap(patch_dist, grid=14, out_size=256)
    assert hm.shape == (3, 256, 256)
    assert hm.min() >= -1e-6 and hm.max() <= 1 + 1e-6


def test_memory_bank_anomaly_scores_higher_than_normal():
    """A patch with a novel *direction* (not just shifted magnitude) should
    score higher, because scoring uses cosine distance (direction-based)."""
    torch.manual_seed(0)
    D = 32
    bank = PatchMemoryBank(embedding_dim=D, max_size=100)
    # normals live in the first half of the dimensions
    base = torch.randn(4, 196, D)
    base[..., D // 2:] = 0.0
    bank.build(base)

    # normal-like: same subspace
    test_normal = torch.randn(1, 196, D)
    test_normal[..., D // 2:] = 0.0
    # anomalous: energy in the orthogonal (unseen) subspace
    test_anomaly = torch.randn(1, 196, D)
    test_anomaly[..., : D // 2] = 0.0

    s_n, _ = bank.score(test_normal)
    s_a, _ = bank.score(test_anomaly)
    assert s_a.item() > s_n.item()
