"""Pydantic schemas for the HTTP API."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class RegisterRequest(BaseModel):
    category_id: str = Field(..., description="Unique category identifier")
    prompt: str = Field("normal", description="Text prompt describing the normal class")
    threshold: Optional[float] = Field(None, ge=0.0, le=2.0)


class RegisterResponse(BaseModel):
    category_id: str
    status: str
    prompt: str
    threshold: float
    threshold_source: str = Field("manual", description='"auto" | "manual" | "default"')
    threshold_auto_stats: Dict[str, Any] = Field(default_factory=dict)
    num_samples: int


class InspectRequest(BaseModel):
    category_id: str
    return_heatmap: bool = True


class InspectResponse(BaseModel):
    category_id: str
    score: float
    threshold: float
    is_ok: bool
    is_anomaly: bool
    latency_ms: float
    heatmap_png_b64: Optional[str] = Field(
        None, description="Base64-encoded PNG of the heatmap (if requested)"
    )


class CategoryInfo(BaseModel):
    category_id: str
    prompt: str
    threshold: float
    threshold_source: str = "manual"
    num_samples: int


class CategoriesResponse(BaseModel):
    categories: List[CategoryInfo]
    total: int


class CategoryDetailResponse(BaseModel):
    category_id: str
    prompt: str
    threshold: float
    threshold_source: str
    threshold_auto_stats: Dict[str, Any] = Field(default_factory=dict)
    num_samples: int
    has_memory_bank: bool
    memory_size: int


class ThresholdUpdateRequest(BaseModel):
    threshold: float = Field(..., ge=0.0, le=0.5)


class ThresholdUpdateResponse(BaseModel):
    category_id: str
    threshold: float
    threshold_source: str
    threshold_min: float
    threshold_max: float


class StationBindRequest(BaseModel):
    station_id: str
    category_id: str


class HealthResponse(BaseModel):
    status: str
    device: str
    num_categories: int
    num_stations: int
    version: str
    threshold_quantile: float
    threshold_min: float
    threshold_max: float
