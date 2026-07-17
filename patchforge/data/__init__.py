"""Data loading: MVTec AD layout + synthetic generator for offline testing."""
from .mvtec import MVTecAD, MVTecSample
from .synthetic import SyntheticGenerator

__all__ = ["MVTecAD", "MVTecSample", "SyntheticGenerator"]
