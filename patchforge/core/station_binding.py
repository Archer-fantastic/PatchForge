"""StationBinding: map production-line stations to categories.

Each station is bound to exactly one category. Switching a station's category
is a dict update; the underlying encoder is shared, so no reload is needed.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Union

import torch

from ..utils.image import ImageLike
from .multi_category_detector import InspectionResult, MultiCategoryDetector


class StationBinding:
    """Station -> category binding manager."""

    def __init__(self, detector: MultiCategoryDetector):
        self.detector = detector
        self.bindings: Dict[str, str] = {}

    def bind(self, station_id: str, category_id: str) -> None:
        if category_id not in self.detector.list_categories():
            raise KeyError(
                f"Cannot bind station {station_id!r}: category {category_id!r} "
                f"is not registered."
            )
        self.bindings[station_id] = category_id

    def unbind(self, station_id: str) -> None:
        self.bindings.pop(station_id, None)

    def category_of(self, station_id: str) -> Optional[str]:
        return self.bindings.get(station_id)

    def inspect_station(self, station_id: str, image: ImageLike) -> InspectionResult:
        cat = self.bindings.get(station_id)
        if cat is None:
            raise KeyError(f"Station {station_id!r} is not bound to any category.")
        return self.detector.inspect(image, category_id=cat)

    def batch_inspect(
        self, station_images: Dict[str, ImageLike]
    ) -> Dict[str, InspectionResult]:
        """Inspect images from multiple stations (sequential; encoder is shared)."""
        return {
            sid: self.inspect_station(sid, img)
            for sid, img in station_images.items()
        }

    def list_stations(self) -> List[str]:
        return sorted(self.bindings.keys())
