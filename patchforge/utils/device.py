"""Device & reproducibility helpers."""
from __future__ import annotations

import random
from typing import Optional

import numpy as np
import torch


def resolve_device(device: str = "auto", allow_fallback: bool = True) -> torch.device:
    """Resolve a torch device string, with optional CPU fallback.

    - "auto": cuda if available else cpu
    - "cuda": cuda if available, else cpu (when allow_fallback) else raise
    """
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        if allow_fallback:
            return torch.device("cpu")
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return dev


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_tensor(t, device) -> torch.Tensor:
    """Move a tensor to device, leaving CPU tensors on CPU gracefully."""
    if not isinstance(t, torch.Tensor):
        t = torch.as_tensor(t)
    return t.to(device)
