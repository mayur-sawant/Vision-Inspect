"""Pydantic request/response schemas for the public API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ExtentLevel = Literal["none", "low", "medium", "high"]
VisualizationKind = Literal["original", "heatmap", "overlay"]


class _Base(BaseModel):
    model_config = ConfigDict(protected_namespaces=())


class BoundingBox(_Base):
    x: float
    y: float
    width: float
    height: float


class AnomalyRegion(_Base):
    id: int
    bbox: BoundingBox = Field(description="Bounding box in original-image pixels")
    bbox_normalized: BoundingBox = Field(description="Bounding box as fractions of image width/height")
    area_px: int
    area_pct: float = Field(description="Region area as % of the image")
    mean_score: float
    max_score: float


class AnomalyExtentOut(_Base):
    level: ExtentLevel
    affected_area_pct: float
    region_count: int
    rationale: str
    note: str = (
        "Visual anomaly extent is a heuristic estimate derived from the calibrated anomaly score and "
        "affected image area. It is not a verified engineering assessment of product damage."
    )


class Decision(_Base):
    threshold: float = Field(description="Calibrated image-level threshold on the raw anomaly score")
    pixel_threshold: float
    method: str
    rule: str = "anomalous if anomaly_score > threshold"


class ProcessingTime(_Base):
    total_ms: float
    decode_ms: float
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float


class ImageInfo(_Base):
    width: int
    height: int
    format: str
    exif_transposed: bool


class ModelInfo(_Base):
    name: str
    version: str
    category: str
    runtime: str
    input_size: list[int]
    calibration_method: str


class VisualizationLinks(_Base):
    original: str
    heatmap: str
    overlay: str
    report: str


class Visualizations(_Base):
    original: str = Field(description="data: URL (JPEG)")
    heatmap: str
    overlay: str


class InspectionResponse(_Base):
    inspection_id: str
    created_at: datetime
    category: str
    prediction: Literal["normal", "anomalous"]
    is_anomalous: bool
    anomaly_score: float = Field(description="Raw EfficientAD score (not a probability)")
    score_ratio: float = Field(description="anomaly_score / threshold; 1.0 is the decision boundary")
    decision: Decision
    anomaly_extent: AnomalyExtentOut
    regions: list[AnomalyRegion]
    processing_time: ProcessingTime
    image: ImageInfo
    model: ModelInfo
    explanation: str
    links: VisualizationLinks
    visualizations: Visualizations | None = None


class CategoryOut(_Base):
    id: str
    name: str
    ready: bool
    model_version: str | None = None
    status: str


class CategoriesResponse(_Base):
    categories: list[CategoryOut]


class HealthResponse(_Base):
    status: Literal["ok", "degraded"]
    model_ready: bool
    ready_categories: list[str]
    artifact_source: str
    version: str
    environment: str
    cached_inspections: int


class ErrorResponse(_Base):
    error: str
    message: str
    details: dict = Field(default_factory=dict)


class MetricsResponse(_Base):
    category: str
    status: Literal["evaluated", "not_evaluated"]
    model_version: str | None = None
    metrics: dict | None = None
    calibration: dict | None = None
    evaluated_at: str | None = None
    dataset: dict | None = None
    score_distribution: dict | None = None
    note: str | None = None
