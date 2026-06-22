"""MultiCategoryDetector: register categories, inspect images, switch instantly.

Composes the singleton encoder + a PatchCore memory bank per category.
Category switch is a pointer swap (~0ms).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch

from ..models.anomaly_head import AnomalyHead
from ..utils.config import SystemConfig
from ..utils.device import resolve_device
from ..utils.image import ImageLike, ImageProcessor
from .prototype_manager import PrototypeManager
from .shared_encoder import SharedEncoder


@dataclass
class InspectionResult:
    """Result of inspecting one image against one category."""
    category_id: str
    score: float
    threshold: float
    is_ok: bool
    is_anomaly: bool
    heatmap: np.ndarray                  # [H, W] float32 in [0,1]
    latency_ms: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category_id": self.category_id,
            "score": float(self.score),
            "threshold": float(self.threshold),
            "is_ok": bool(self.is_ok),
            "is_anomaly": bool(self.is_anomaly),
            "latency_ms": float(self.latency_ms),
            "heatmap_shape": list(self.heatmap.shape),
        }


class MultiCategoryDetector:
    """Multi-category anomaly detector with PatchCore memory banks."""

    def __init__(self, config: Optional[SystemConfig] = None,
                 load_prototypes_from: Optional[str] = None):
        self.config = config or SystemConfig()
        self.device = resolve_device(
            self.config.runtime.device, self.config.runtime.allow_cpu_fallback
        )

        self.encoder = SharedEncoder(self.config, device=self.device)
        self.proto_manager = PrototypeManager(
            self.config.storage, self.config.prototype
        )
        # AnomalyHead retained only as the no-bank fallback path.
        self.anomaly_head = AnomalyHead(self.config.prototype).to(self.device).eval()
        self.image_processor = ImageProcessor(self.config.image)

        # Current category cache (pointer swap for 0ms switch).
        self._current_category: Optional[str] = None
        self._current_fused: Optional[torch.Tensor] = None
        self._current_memory_bank = None
        self._current_threshold: float = self.config.prototype.default_threshold

        if load_prototypes_from is not None:
            self.load_prototypes(load_prototypes_from)

    # --------------------------------------------------------- register
    @torch.no_grad()
    def register_category(
        self,
        category_id: str,
        normal_images: Union[ImageLike, List[ImageLike]],
        prompt: str = "normal",
        threshold: Optional[float] = None,
        extra: Optional[Dict[str, Any]] = None,
    ):
        """Register a new category from 1+ normal images (~1 sec for 1 image).

        When ``threshold`` is None the detector self-calibrates a threshold by
        scoring the same normal training images and clamping ``max(scores) * k``
        to ``(threshold_min, threshold_max)``. That way the training set is OK
        by construction and no manual tuning is needed.
        """
        batch = self.image_processor.preprocess_batch(normal_images).to(self.device)
        fused, patches = self.encoder.encode(batch, [prompt] * batch.shape[0])

        # Build a temporary bank first so we can self-score the training images
        # with leave-one-out (LOO). Plain self-score would always be ~0 because
        # the bank contains the query patches themselves; LOO yields a meaningful
        # "distance to my normal peers" that we can use for calibration.
        normal_scores: Optional[torch.Tensor] = None
        if threshold is None and getattr(self.config.prototype, "use_memory_bank", False) \
                and patches is not None and patches.numel() > 0 \
                and patches.shape[0] >= 2:
            from ..models.memory_bank import PatchMemoryBank
            tmp_bank = PatchMemoryBank(
                embedding_dim=int(patches.shape[-1]),
                max_size=int(getattr(self.config.prototype, "memory_bank_size", 0)),
                eps=self.config.prototype.eps,
            )
            tmp_bank.build(patches)
            top_pct = getattr(self.config.prototype, "score_top_percent", 1.0)
            scores_t = tmp_bank.leave_one_out_score(patches, top_percent=top_pct)
            normal_scores = scores_t.detach().cpu()

        bundle = self.proto_manager.register(
            category_id, fused, patches, prompt, threshold, normal_scores, extra
        )
        if self._current_category == category_id:
            self._cache_bundle(bundle)
        return bundle

    def set_threshold(self, category_id: str, threshold: float) -> float:
        """Manually override the threshold (clamped to configured range)."""
        new = self.proto_manager.set_threshold(category_id, threshold)
        if self._current_category == category_id:
            self._current_threshold = new
        return new

    # ----------------------------------------------------------- switch
    def switch_category(self, category_id: str) -> None:
        """Pointer-replacement category switch (~0ms)."""
        if category_id == self._current_category:
            return
        bundle = self.proto_manager.get_bundle(category_id)
        if bundle is None:
            raise KeyError(
                f"Category {category_id!r} is not registered. "
                f"Known: {self.proto_manager.list_categories()}"
            )
        self._current_category = category_id
        self._cache_bundle(bundle)

    def _cache_bundle(self, bundle) -> None:
        self._current_fused = bundle.fused.to(self.device)
        self._current_memory_bank = bundle.memory_bank
        self._current_threshold = float(bundle.threshold)

    # ----------------------------------------------------------- inspect
    @torch.no_grad()
    def inspect(
        self,
        image: ImageLike,
        category_id: Optional[str] = None,
        return_heatmap: bool = True,
        **_: Any,
    ) -> InspectionResult:
        """Inspect one image. category_id=None uses the active category.
        Extra kwargs (e.g. combine/topk from older API) are ignored."""
        t0 = time.perf_counter()
        if category_id is not None:
            self.switch_category(category_id)
        if self._current_category is None:
            raise RuntimeError("No category active. Register/switch first.")

        batch = self.image_processor.preprocess_batch(image).to(self.device)
        _, patches = self.encoder.encode(batch, [""] if self._current_memory_bank is None else [self.proto_manager.get_bundle(self._current_category).prompt])

        # SOTA path: PatchCore memory bank.
        if self._current_memory_bank is not None:
            top_pct = getattr(self.config.prototype, "score_top_percent", 1.0)
            score_t, patch_dist = self._current_memory_bank.score(
                patches, top_percent=top_pct,
            )
            if return_heatmap:
                hm_t = self._current_memory_bank.heatmap(
                    patch_dist, grid=self.config.prototype.patch_grid,
                    out_size=self.config.prototype.heatmap_size,
                    eps=self.config.prototype.eps,
                )
            else:
                hm_t = torch.zeros(1, self.config.prototype.heatmap_size,
                                   self.config.prototype.heatmap_size, device=self.device)
        else:
            # Fallback: single-vector prototype + self-distance heatmap.
            score_t, hm_t = self.anomaly_head(self._current_fused, patches, self._current_fused)

        score = float(score_t.item())
        threshold = float(self._current_threshold)
        is_ok = score < threshold
        hm = hm_t.squeeze(0).detach().cpu().numpy() if return_heatmap \
             else np.zeros((1, 1), np.float32)

        return InspectionResult(
            category_id=self._current_category,
            score=score, threshold=threshold,
            is_ok=is_ok, is_anomaly=not is_ok,
            heatmap=hm,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # -------------------------------------------------------- batch
    @torch.no_grad()
    def inspect_batch(
        self,
        images: Union[ImageLike, List[ImageLike]],
        category_id: str,
    ) -> List[InspectionResult]:
        """Inspect a batch for one category (single encoder pass)."""
        self.switch_category(category_id)
        batch = self.image_processor.preprocess_batch(images).to(self.device)
        prompt = self.proto_manager.get_bundle(category_id).prompt
        _, patches = self.encoder.encode(batch, [prompt])

        results: List[InspectionResult] = []
        if self._current_memory_bank is not None:
            top_pct = getattr(self.config.prototype, "score_top_percent", 1.0)
            scores_t, patch_dist = self._current_memory_bank.score(patches, top_percent=top_pct)
            hm_t = self._current_memory_bank.heatmap(
                patch_dist, grid=self.config.prototype.patch_grid,
                out_size=self.config.prototype.heatmap_size, eps=self.config.prototype.eps,
            )
            for i in range(batch.shape[0]):
                s = float(scores_t[i].item())
                results.append(InspectionResult(
                    category_id=category_id, score=s,
                    threshold=float(self._current_threshold),
                    is_ok=s < self._current_threshold,
                    is_anomaly=not (s < self._current_threshold),
                    heatmap=hm_t[i].detach().cpu().numpy(),
                ))
        else:
            for i in range(batch.shape[0]):
                results.append(self.inspect(batch[i], category_id=category_id))
        return results

    # --------------------------------------------------------- disk IO
    def save_prototypes(self, save_dir: Optional[str] = None) -> List[str]:
        return self.proto_manager.save_all(save_dir)

    def load_prototypes(self, load_dir: str) -> int:
        return self.proto_manager.load_all(load_dir)

    # ------------------------------------------------------- listing
    def list_categories(self) -> List[str]:
        return self.proto_manager.list_categories()

    def remove_category(self, category_id: str) -> bool:
        ok = self.proto_manager.remove(category_id)
        if self._current_category == category_id:
            self._current_category = None
            self._current_fused = None
            self._current_memory_bank = None
        return ok