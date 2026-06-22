"""Light-MLLMAD: Lightweight multimodal prototype-based anomaly detection.

Multi-category industrial inspection: shared encoder (singleton) + per-category
prototype (1KB each) + zero-overhead category switching via pointer replacement.

Public API:
    from light_mllmad import MultiCategoryDetector, StationBinding, SharedEncoder
"""

from .core.shared_encoder import SharedEncoder
from .core.prototype_manager import PrototypeManager
from .core.multi_category_detector import MultiCategoryDetector
from .core.station_binding import StationBinding
from .utils.config import load_config, SystemConfig

__version__ = "0.1.0"
__all__ = [
    "SharedEncoder",
    "PrototypeManager",
    "MultiCategoryDetector",
    "StationBinding",
    "load_config",
    "SystemConfig",
    "__version__",
]
