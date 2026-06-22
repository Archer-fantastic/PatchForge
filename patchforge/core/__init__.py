"""Core orchestration: singleton encoder, prototype store, detector, stations."""
from .shared_encoder import SharedEncoder
from .prototype_manager import PrototypeManager
from .multi_category_detector import MultiCategoryDetector, InspectionResult
from .station_binding import StationBinding

__all__ = [
    "SharedEncoder",
    "PrototypeManager",
    "MultiCategoryDetector",
    "InspectionResult",
    "StationBinding",
]
