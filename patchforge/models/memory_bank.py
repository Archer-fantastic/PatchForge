"""PatchCore / AnomalyDINO-style memory bank for anomaly detection.

Implements the recipe that reaches ~0.99 image AUROC on MVTec AD:
    - store ALL reference patch features (no coreset loss), or an optional
      coreset for memory-constrained deployments
    - per-image background masking via PCA on patch features (DINO tricks):
      discard background patches so they don't dilute the score
    - image score = mean of the top-q% patch distances (TVaR@q),
      robust to single-patch noise
    - cosine (L2-normalized) distance, KNN with k=1

Trade-off vs the 1KB single-vector prototype:
    - prototype : 1KB/category, ~0.70 image AUROC
    - this bank : ~5-30MB/category (all patches), ~0.99 image AUROC
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


class PatchMemoryBank:
    """Memory bank of normal patch features for one category."""

    def __init__(
        self,
        embedding_dim: int,
        max_size: int = 0,           # 0 = keep ALL patches (AnomalyDINO default)
        coreset_ratio: float = 0.0,  # 0 = no coreset subsampling
        eps: float = 1e-8,
    ):
        self.embedding_dim = embedding_dim
        self.max_size = max_size
        self.coreset_ratio = coreset_ratio
        self.eps = eps
        self.memory: Optional[torch.Tensor] = None   # [M, D], L2-normalized

    # ------------------------------------------------------------- build
    def build(self, patch_features: torch.Tensor) -> torch.Tensor:
        """Build the memory from normal patches.

        Args:
            patch_features: [B, N, D] patch features of the registration normals
                            (already background-masked if masking is enabled).
        Returns:
            memory: [M, D] (L2-normalized), on CPU.
        """
        feats = patch_features.detach().cpu()
        if feats.ndim == 2:
            feats = feats.unsqueeze(0)
        B, N, D = feats.shape
        flat = feats.reshape(B * N, D)
        flat = F.normalize(flat, dim=-1)

        if self.max_size and self.max_size > 0 and flat.shape[0] > self.max_size:
            flat = self._coreset_fps(flat, self.max_size)
        self.memory = flat
        return flat

    @staticmethod
    def _coreset_fps(flat: torch.Tensor, target: int) -> torch.Tensor:
        n = flat.shape[0]
        if n <= target:
            return flat
        sims_to_mean = F.cosine_similarity(flat, flat.mean(0, keepdim=True), dim=-1)
        first = int(torch.argmax(sims_to_mean).item())
        selected = [first]
        dist = (1.0 - F.cosine_similarity(flat, flat[first:first + 1], dim=-1)).numpy()
        while len(selected) < target:
            nxt = int(np.argmax(dist))
            selected.append(nxt)
            new_d = (1.0 - F.cosine_similarity(flat, flat[nxt:nxt + 1], dim=-1)).numpy()
            dist = np.minimum(dist, new_d)
        return flat[torch.tensor(selected)]

    # ------------------------------------------------------------- mask
    @staticmethod
    def background_mask(
        patch_features: torch.Tensor,
        threshold: float = 10.0,
        center_frac: float = 0.2,
    ) -> torch.Tensor:
        """Estimate foreground mask via 1-component PCA on patch features.

        DINO features separate foreground/object from background in their first
        principal component. Returns a boolean [B, N] mask (True = keep).
        Mirrors AnomalyDINO's compute_background_mask.
        """
        feats = patch_features.detach().cpu().float()
        if feats.ndim == 2:
            feats = feats.unsqueeze(0)
        B, N, D = feats.shape
        grid = int(round(N ** 0.5))
        masks = []
        for b in range(B):
            x = feats[b].numpy()                       # [N, D]
            # PCA to 1 component via SVD on centered features
            xc = x - x.mean(0, keepdims=True)
            try:
                u, s, vt = np.linalg.svd(xc, full_matrices=False)
                first_pc = (xc @ vt[0]).reshape(-1)    # [N]
            except np.linalg.LinAlgError:
                masks.append(torch.ones(N, dtype=torch.bool))
                continue
            mask = first_pc > threshold
            # adaptive: if the center crop is mostly masked out, flip polarity
            gg = mask.reshape(grid, grid)
            center = gg[int(grid * center_frac):int(grid * (1 - center_frac)),
                        int(grid * center_frac):int(grid * (1 - center_frac))]
            if center.sum() <= center.size * 0.35:
                mask = first_pc < -threshold
            masks.append(torch.from_numpy(mask))
        return torch.stack(masks, dim=0)

    # ------------------------------------------------------------- score
    @torch.no_grad()
    def score(
        self,
        patch_features: torch.Tensor,
        topk_img: int = 1,
        top_percent: Optional[float] = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Score test patches against the memory bank via 1-NN.

        Args:
            patch_features: [B, N, D].
            topk_img: ignored if top_percent is set. Kept for API compat.
            top_percent: image score = mean of the top-q% per-patch distances
                         (TVaR). AnomalyDINO uses 1.0 (%). None disables it
                         and falls back to topk_img.
        Returns:
            image_score: [B].
            patch_dist:  [B, N] per-patch NN cosine distance (in [0,1]).
        """
        if self.memory is None:
            raise RuntimeError("Memory bank not built yet.")
        feats = patch_features.detach()
        B, N, D = feats.shape
        feats = F.normalize(feats, dim=-1)
        mem = self.memory.to(feats)                    # [M, D]

        feats_flat = feats.reshape(B * N, D)
        # chunked similarity to avoid OOM on big banks
        chunk = 8192
        nn_sim = []
        for i in range(0, feats_flat.shape[0], chunk):
            sims = feats_flat[i:i + chunk] @ mem.T      # [c, M]
            nn_sim.append(sims.max(dim=-1).values)
        nn_sim = torch.cat(nn_sim, dim=0)              # [B*N]
        patch_dist = (1.0 - nn_sim).reshape(B, N)      # cosine distance in [0,1]

        if top_percent is not None and top_percent > 0:
            k = max(1, int(round(N * top_percent / 100.0)))
            k = min(k, N)
            topk_vals, _ = torch.topk(patch_dist, k=k, dim=1)
            image_score = topk_vals.mean(dim=1)
        else:
            k = max(1, min(topk_img, N))
            topk_vals, _ = torch.topk(patch_dist, k=k, dim=1)
            image_score = topk_vals.mean(dim=1)
        return image_score, patch_dist

    @torch.no_grad()
    def leave_one_out_score(
        self,
        patch_features: torch.Tensor,
        top_percent: Optional[float] = 1.0,
    ) -> torch.Tensor:
        """Score training patches with leave-one-out (LOO) self-distance.

        Each patch in the bank is excluded from the NN search against itself,
        so the score reflects "how far is this normal sample from its peers?"
        rather than "how close is it to itself (≈0)". This is the right
        statistic for calibrating a detection threshold without labeled defects.

        Args:
            patch_features: [B, N, D] (same tensor passed to build()).
            top_percent:    TVaR top-q% per image.
        Returns:
            image_score: [B] (one per training image).
        """
        if self.memory is None:
            raise RuntimeError("Memory bank not built yet.")
        feats = patch_features.detach()
        B, N, D = feats.shape
        feats = F.normalize(feats, dim=-1)
        mem = self.memory.to(feats)                    # [M, D] = [B*N, D]
        M = mem.shape[0]
        assert M == B * N, "LOO expects patch_features to be the bank itself."

        # Full similarity [BN, M], then mask each row's self-similarity to -inf.
        sims_full = feats.reshape(B * N, D) @ mem.T                 # [BN, M]
        idx = torch.arange(M, device=sims_full.device)
        sims_full[torch.arange(M, device=sims_full.device), idx] = float("-inf")
        nn_sim = sims_full.max(dim=-1).values                       # [BN]
        patch_dist = (1.0 - nn_sim).reshape(B, N)                  # [B, N]

        if top_percent is not None and top_percent > 0:
            k = max(1, int(round(N * top_percent / 100.0)))
            k = min(k, N)
            topk_vals, _ = torch.topk(patch_dist, k=k, dim=1)
            return topk_vals.mean(dim=1)
        else:
            return patch_dist.mean(dim=1)

    # ----------------------------------------------------------- heatmap
    @torch.no_grad()
    def heatmap(self, patch_dist: torch.Tensor, grid: int = 14,
                out_size: int = 256, eps: float = 1e-8) -> torch.Tensor:
        """Upsample per-patch distances to [B, H, W] (per-image min-max)."""
        B, N = patch_dist.shape
        hm = patch_dist.view(B, 1, grid, grid)
        hm = F.interpolate(hm, size=(out_size, out_size), mode="bilinear",
                           align_corners=False).squeeze(1)
        flat = hm.flatten(1)
        mn = flat.min(dim=1, keepdim=True)[0].view(B, 1, 1)
        mx = flat.max(dim=1, keepdim=True)[0].view(B, 1, 1)
        hm = (hm - mn) / (mx - mn + eps)
        return hm.clamp(0.0, 1.0)

    # ----------------------------------------------------------- size
    def numel(self) -> int:
        return 0 if self.memory is None else self.memory.numel()

    def bytes(self) -> int:
        return 0 if self.memory is None else self.memory.numel() * 4

    def num_patches(self) -> int:
        return 0 if self.memory is None else self.memory.shape[0]
