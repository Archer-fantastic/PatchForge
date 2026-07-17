"""PrototypeManager: per-category storage of (fused + memory bank).

A category bundle has:
    - fused:       [fused_dim] global feature mean (for the lightweight path)
    - memory_bank: PatchMemoryBank of normal patch features (the SOTA path)
    - prompt:      the text prompt used to register this category
    - threshold:   defect-detection threshold (None => use default)

The bank is built only when ``PrototypeConfig.use_memory_bank`` is True.
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from ..models.memory_bank import PatchMemoryBank
from ..utils.config import PrototypeConfig, StorageConfig


@dataclass
class CategoryPrototype:
    fused: torch.Tensor                           # [fused_dim]
    memory_bank: Optional[PatchMemoryBank] = None
    prompt: str = "normal"
    threshold: float = 0.5
    num_samples: int = 1
    fused_dim: int = 256
    extra: Dict[str, Any] = field(default_factory=dict)
    # Calibration info: how was the threshold chosen? auto = "max(scores)*k"
    # from normal training images; manual = user-supplied.
    threshold_source: str = "manual"   # "auto" | "manual"
    threshold_auto_stats: Dict[str, float] = field(default_factory=dict)

    def to_meta(self) -> Dict[str, Any]:
        return {
            "prompt": self.prompt,
            "threshold": self.threshold,
            "threshold_source": self.threshold_source,
            "threshold_auto_stats": dict(self.threshold_auto_stats),
            "num_samples": self.num_samples,
            "fused_dim": self.fused_dim,
            "has_memory_bank": self.memory_bank is not None,
            "memory_size": self.memory_bank.num_patches() if self.memory_bank else 0,
            "extra": self.extra,
        }


class PrototypeManager:
    """Manages per-category prototype bundles."""

    def __init__(self, storage_cfg: Optional[StorageConfig] = None,
                 proto_cfg: Optional[PrototypeConfig] = None):
        self.storage_cfg = storage_cfg or StorageConfig()
        self.proto_cfg = proto_cfg or PrototypeConfig()
        self.storage_type = self.storage_cfg.type

        if self.storage_type == "memory":
            self._store_map: Dict[str, CategoryPrototype] = {}
        elif self.storage_type == "redis":
            try:
                import redis
                self._redis = redis.Redis(
                    host=self.storage_cfg.redis_host,
                    port=self.storage_cfg.redis_port,
                    db=self.storage_cfg.redis_db,
                    decode_responses=False,
                )
            except ImportError as e:
                raise ImportError("redis is required for storage_type='redis'") from e
        else:
            raise ValueError(f"Unknown storage type: {self.storage_type}")

    # --------------------------------------------------------- register
    @torch.no_grad()
    def register(
        self,
        category_id: str,
        fused_vectors: torch.Tensor,                # [B, D]
        patch_vectors: Optional[torch.Tensor] = None,   # [B, N, D] or None
        prompt: str = "normal",
        threshold: Optional[float] = None,
        normal_scores: Optional[Any] = None,        # [B] float — self-scores of the
                                                    #         training images. If provided
                                                    #         AND threshold is None, auto-
                                                    #         calibrate via max(scores)*k.
        extra: Optional[Dict[str, Any]] = None,
    ) -> CategoryPrototype:
        """Build & store a prototype bundle from encoded normal features."""
        if fused_vectors.ndim == 1:
            fused_vectors = fused_vectors.unsqueeze(0)
        fused = fused_vectors.mean(dim=0).detach().cpu()
        fused = fused / (fused.norm() + self.proto_cfg.eps)

        bank: Optional[PatchMemoryBank] = None
        if patch_vectors is not None and patch_vectors.numel() > 0 \
                and getattr(self.proto_cfg, "use_memory_bank", False):
            bank = PatchMemoryBank(
                embedding_dim=int(patch_vectors.shape[-1]),
                max_size=int(getattr(self.proto_cfg, "memory_bank_size", 0)),
                eps=self.proto_cfg.eps,
            )
            bank.build(patch_vectors)

        # ---- Threshold selection (manual override > auto calibration > default)
        thr: float
        thr_source: str
        thr_stats: Dict[str, float] = {}
        if threshold is not None:
            thr = float(threshold)
            thr_source = "manual"
        elif normal_scores is not None:
            scores = [float(s) for s in normal_scores if s is not None]
            if scores:
                k = float(getattr(self.proto_cfg, "threshold_quantile", 1.05))
                tmin = float(getattr(self.proto_cfg, "threshold_min", 0.05))
                tmax = float(getattr(self.proto_cfg, "threshold_max", 0.5))
                raw = max(scores) * k
                thr = max(tmin, min(tmax, raw))
                thr_source = "auto"
                thr_stats = {
                    "n_scores": float(len(scores)),
                    "max": float(max(scores)),
                    "mean": float(sum(scores) / len(scores)),
                    "min": float(min(scores)),
                    "k": k,
                    "clamped": float(thr),
                    "raw": float(raw),
                }
            else:
                thr = self.proto_cfg.default_threshold
                thr_source = "default"
        else:
            thr = self.proto_cfg.default_threshold
            thr_source = "default"

        bundle = CategoryPrototype(
            fused=fused,
            memory_bank=bank,
            prompt=prompt,
            threshold=thr,
            num_samples=int(fused_vectors.shape[0]),
            fused_dim=int(fused.shape[0]),
            extra=extra or {},
            threshold_source=thr_source,
            threshold_auto_stats=thr_stats,
        )
        self._store(category_id, bundle)
        return bundle

    def _store(self, category_id: str, bundle: CategoryPrototype) -> None:
        if self.storage_type == "memory":
            self._store_map[category_id] = bundle
        else:  # redis
            payload = {
                "fused": bundle.fused.numpy(),
                "memory_bank": (
                    {"memory": bundle.memory_bank.memory.numpy()} if bundle.memory_bank else None
                ),
                "prompt": bundle.prompt,
                "threshold": bundle.threshold,
                "num_samples": bundle.num_samples,
                "fused_dim": bundle.fused_dim,
                "extra": bundle.extra,
                "threshold_source": bundle.threshold_source,
                "threshold_auto_stats": dict(bundle.threshold_auto_stats),
            }
            self._redis.set(f"proto:{category_id}", pickle.dumps(payload))

    # ------------------------------------------------------------- get
    def get(self, category_id: str) -> Tuple[Optional[torch.Tensor], Optional[str], float]:
        """Back-compat getter: returns (fused, prompt, threshold)."""
        b = self.get_bundle(category_id)
        return (b.fused, b.prompt, b.threshold) if b else (None, None, self.proto_cfg.default_threshold)

    def get_bundle(self, category_id: str) -> Optional[CategoryPrototype]:
        if self.storage_type == "memory":
            return self._store_map.get(category_id)
        raw = self._redis.get(f"proto:{category_id}")
        if raw is None:
            return None
        p = pickle.loads(raw)
        bank = None
        mb = p.get("memory_bank")
        if mb and mb.get("memory") is not None:
            bank = PatchMemoryBank(embedding_dim=mb["memory"].shape[1],
                                   eps=self.proto_cfg.eps)
            bank.memory = torch.from_numpy(mb["memory"])
        return CategoryPrototype(
            fused=torch.from_numpy(p["fused"]),
            memory_bank=bank,
            prompt=p.get("prompt", "normal"),
            threshold=float(p.get("threshold", self.proto_cfg.default_threshold)),
            num_samples=int(p.get("num_samples", 1)),
            fused_dim=int(p.get("fused_dim", 256)),
            extra=p.get("extra", {}),
            threshold_source=p.get("threshold_source", "manual"),
            threshold_auto_stats=dict(p.get("threshold_auto_stats", {})),
        )

    def get_metadata(self, category_id: str) -> Optional[Dict[str, Any]]:
        b = self.get_bundle(category_id)
        return b.to_meta() if b else None

    # ---------------------------------------------------------- listing
    def list_categories(self) -> List[str]:
        if self.storage_type == "memory":
            return sorted(self._store_map.keys())
        return sorted(k.decode("utf-8").replace("proto:", "")
                     for k in self._redis.keys("proto:*"))

    def __contains__(self, category_id: str) -> bool:
        return category_id in self.list_categories()

    def __len__(self) -> int:
        return len(self.list_categories())

    def remove(self, category_id: str) -> bool:
        existed = category_id in self.list_categories()
        if self.storage_type == "memory":
            self._store_map.pop(category_id, None)
        else:
            self._redis.delete(f"proto:{category_id}")
        return existed

    # --------------------------------------------------------- disk IO
    def set_threshold(self, category_id: str, threshold: float) -> float:
        """Manually override the threshold for a registered category. Returns the new value."""
        bundle = self.get_bundle(category_id)
        if bundle is None:
            raise KeyError(f"Category {category_id!r} not registered")
        tmin = float(getattr(self.proto_cfg, "threshold_min", 0.0))
        tmax = float(getattr(self.proto_cfg, "threshold_max", 0.5))
        clamped = max(tmin, min(tmax, float(threshold)))
        bundle.threshold = clamped
        bundle.threshold_source = "manual"
        self._store(category_id, bundle)
        return clamped

    def save(self, category_id: str, save_dir: Optional[str] = None) -> Path:
        bundle = self.get_bundle(category_id)
        if bundle is None:
            raise KeyError(f"Category {category_id!r} not registered")
        save_dir = Path(save_dir or self.storage_cfg.prototype_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        pt_path = save_dir / f"{category_id}.pt"
        torch.save({
            "fused": bundle.fused,
            "memory_bank": (bundle.memory_bank.memory if bundle.memory_bank else None),
            "prompt": bundle.prompt,
            "threshold": bundle.threshold,
            "num_samples": bundle.num_samples,
            "fused_dim": bundle.fused_dim,
            "extra": bundle.extra,
            "threshold_source": bundle.threshold_source,
            "threshold_auto_stats": dict(bundle.threshold_auto_stats),
        }, pt_path)
        with open(save_dir / f"{category_id}.json", "w", encoding="utf-8") as f:
            json.dump({"category_id": category_id, **bundle.to_meta()},
                      f, ensure_ascii=False, indent=2)
        return pt_path

    def save_all(self, save_dir: Optional[str] = None) -> List[str]:
        return [self.save(c, save_dir).name for c in self.list_categories()]

    def load_all(self, save_dir: Optional[str] = None) -> int:
        save_dir = Path(save_dir or self.storage_cfg.prototype_dir)
        if not save_dir.exists():
            return 0
        loaded = 0
        for pt_file in sorted(save_dir.glob("*.pt")):
            category_id = pt_file.stem
            obj = torch.load(pt_file, map_location="cpu")
            bank = None
            if isinstance(obj, dict) and "fused" in obj:
                mb = obj.get("memory_bank")
                if mb is not None:
                    bank = PatchMemoryBank(embedding_dim=mb.shape[1],
                                           eps=self.proto_cfg.eps)
                    bank.memory = mb
                self._store(category_id, CategoryPrototype(
                    fused=obj["fused"],
                    memory_bank=bank,
                    prompt=obj.get("prompt", "normal"),
                    threshold=float(obj.get("threshold", self.proto_cfg.default_threshold)),
                    num_samples=int(obj.get("num_samples", 1)),
                    fused_dim=int(obj.get("fused_dim", obj["fused"].shape[0])),
                    extra=obj.get("extra", {}),
                    threshold_source=obj.get("threshold_source", "manual"),
                    threshold_auto_stats=dict(obj.get("threshold_auto_stats", {})),
                ))
            elif isinstance(obj, torch.Tensor):
                # legacy: bare fused tensor
                self._store(category_id, CategoryPrototype(
                    fused=obj, fused_dim=obj.shape[0],
                    prompt="normal", threshold=self.proto_cfg.default_threshold,
                ))
            loaded += 1
        return loaded

    def memory_footprint_bytes(self) -> int:
        """Approximate memory used by all prototypes + banks."""
        n = len(self)
        total = n * self.proto_cfg.fused_dim * 4
        for c in self.list_categories():
            b = self.get_bundle(c)
            if b and b.memory_bank:
                total += b.memory_bank.bytes()
        return total