"""Text encoder: OpenAI CLIP text tower, with a learnable CoOp-style prompt.

Two backends are supported:
    1. `open_clip` / OpenAI `clip` (preferred)  -> real 512-d CLIP text embeddings.
    2. Hash-based fallback text encoder          -> deterministic 512-d vectors,
       so the pipeline still runs end-to-end without the CLIP dependency
       (used in tests / offline demos; produces *visual* features that remain
       meaningful, only the textual branch is synthetic).
"""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn

from ..utils.config import TextEncoderConfig


class _HashTextEncoder(nn.Module):
    """Deterministic fallback: maps text to a fixed-dim vector via hashing.

    Same string -> same vector. Different strings -> roughly orthogonal.
    Useful when CLIP weights can't be downloaded (offline / CI).
    """

    def __init__(self, embed_dim: int = 512):
        super().__init__()
        self.embed_dim = embed_dim
        # A small projection so the output lives in a reasonable manifold
        # and can still be combined by the fusion layer. Frozen.
        self.proj = nn.Linear(1024, embed_dim, bias=False)
        for p in self.proj.parameters():
            p.requires_grad_(False)

    @staticmethod
    def _hash_to_vec(text: str, dim: int) -> torch.Tensor:
        # Hashing-trick embedding (feature hashing)
        v = torch.zeros(dim)
        for tok in text.lower().split():
            h = hash(tok) & 0x7FFFFFFF
            idx = h % dim
            sign = 1.0 if (h >> 1) % 2 == 0 else -1.0
            v[idx] += sign
        return v

    @torch.no_grad()
    def forward(self, texts: List[str]) -> torch.Tensor:
        feats = torch.stack([self._hash_to_vec(t, 1024) for t in texts], dim=0)
        feats = feats / (feats.norm(dim=-1, keepdim=True) + 1e-8)
        out = self.proj(feats)
        return out / (out.norm(dim=-1, keepdim=True) + 1e-8)


class TextEncoder(nn.Module):
    """CLIP text encoder with an optional learnable prompt prefix (CoOp)."""

    def __init__(self, cfg: Optional[TextEncoderConfig] = None,
                 device: Optional[torch.device] = None):
        super().__init__()
        self.cfg = cfg or TextEncoderConfig()
        self.device = device or torch.device("cpu")
        self._backend = "clip"
        self._clip_model = None
        self._tokenize = None
        self._hash_fallback: Optional[_HashTextEncoder] = None

        self._try_load_clip()

        # Learnable prompt context tokens (optional, init from "a photo of a")
        self.prompt_length = self.cfg.prompt_length
        if self.prompt_length > 0:
            # Placeholder initialized lazily once embed_dim is known
            self._prompt_ctx: Optional[torch.Tensor] = None
        else:
            self._prompt_ctx = None

    # ------------------------------------------------------------ loading
    def _try_load_clip(self) -> None:
        if not self.cfg.allow_fallback:
            self._load_clip_strict()
            return
        try:
            self._load_clip_strict()
        except Exception as e:
            print(f"[TextEncoder] CLIP unavailable ({type(e).__name__}: {e}); "
                  f"using hash-based fallback text encoder.")
            self._backend = "hash"
            self._hash_fallback = _HashTextEncoder(self.cfg.embed_dim).to(self.device)

    def _load_clip_strict(self) -> None:
        # Prefer open_clip_torch, then OpenAI clip
        try:
            import open_clip
            name = self._openclip_name(self.cfg.clip_model)
            # Map to a real open_clip pretrained checkpoint tag. The OpenAI
            # original weights are available as the "openai" pretrained variant.
            pretrained_tag = self._openclip_pretrained_tag(name)
            model, _, _ = open_clip.create_model_and_transforms(
                name, pretrained=pretrained_tag, force_quick_gelu=True,
            )
            tokenizer = open_clip.get_tokenizer(name)
            self._clip_model = model
            self._tokenize = lambda texts: tokenizer(texts)
            self._clip_type = "open_clip"
            return
        except Exception:
            pass

        try:
            import clip
            model, _ = clip.load(self.cfg.clip_model, device=str(self.device))
            self._clip_model = model
            self._tokenize = clip.tokenize
            self._clip_type = "openai"
            return
        except Exception as e:
            raise RuntimeError("Neither open_clip_torch nor clip is available") from e

    @staticmethod
    def _openclip_pretrained_tag(name: str) -> str:
        """open_clip pretrained weight tags for common CLIP models."""
        return {
            "ViT-B-32": "openai",        # original OpenAI weights via open_clip
            "ViT-B-16": "openai",
            "ViT-L-14": "openai",
            "RN50": "openai",
        }.get(name, "openai")

    @staticmethod
    def _openclip_name(openai_name: str) -> str:
        mapping = {
            "ViT-B/32": "ViT-B-32",
            "ViT-B/16": "ViT-B-16",
            "ViT-L/14": "ViT-L-14",
            "RN50": "RN50",
        }
        return mapping.get(openai_name, "ViT-B-32")

    # -------------------------------------------------------------- forward
    @torch.no_grad()
    def forward(self, texts: List[str]) -> torch.Tensor:
        """texts: list[str] -> [B, text_embed_dim] (normalized)."""
        if not isinstance(texts, (list, tuple)):
            texts = [texts]

        if self._backend == "hash":
            return self._hash_fallback(texts).to(self.device)

        # CLIP path
        tokens = self._tokenize(texts)
        if not isinstance(tokens, torch.Tensor):
            tokens = torch.tensor(tokens)
        tokens = tokens.to(self.device)
        text_feats = self._clip_model.encode_text(tokens)
        text_feats = text_feats / (text_feats.norm(dim=-1, keepdim=True) + 1e-8)
        return text_feats

    # -------------------------------------------------------- introspection
    def embed_dim(self) -> int:
        if self._backend == "hash":
            return self.cfg.embed_dim
        return self.cfg.embed_dim  # 512 for ViT-B/32


# Tiny helper so TextEncoderConfig can express "use CLIP default pretrained".
def _pretrained_default(self) -> bool:  # pragma: no cover - thin glue
    return True


# Monkeypatch a method onto the dataclass (kept local to avoid polluting config)
TextEncoderConfig.pretrained_default = _pretrained_default  # type: ignore[attr-defined]
