from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from backend.app.core.config import Settings
from backend.app.schemas.inspection import AnomalyExtentOut, InspectionResponse


def _payload(**overrides):
    base = {
        "inspection_id": "abc",
        "created_at": datetime.now(UTC),
        "category": "capsules",
        "prediction": "normal",
        "is_anomalous": False,
        "anomaly_score": 0.1,
        "score_ratio": 0.5,
        "decision": {"threshold": 0.2, "pixel_threshold": 0.3, "method": "m"},
        "anomaly_extent": {"level": "none", "affected_area_pct": 0, "region_count": 0, "rationale": "x"},
        "regions": [],
        "processing_time": {"total_ms": 1, "decode_ms": 0, "preprocess_ms": 0, "inference_ms": 1,
                            "postprocess_ms": 0},
        "image": {"width": 10, "height": 10, "format": "PNG", "exif_transposed": False},
        "model": {"name": "EfficientAD", "version": "v", "category": "capsules", "runtime": "onnxruntime",
                  "input_size": [256, 256], "calibration_method": "m"},
        "explanation": "e",
        "links": {"original": "a", "heatmap": "b", "overlay": "c", "report": "d"},
    }
    base.update(overrides)
    return base


def test_inspection_response_valid():
    r = InspectionResponse(**_payload())
    assert r.visualizations is None
    assert "not a verified engineering assessment" in r.anomaly_extent.note


def test_prediction_literal_enforced():
    with pytest.raises(ValidationError):
        InspectionResponse(**_payload(prediction="scratch"))


def test_extent_level_literal_enforced():
    with pytest.raises(ValidationError):
        AnomalyExtentOut(level="catastrophic", affected_area_pct=0, region_count=0, rationale="")


def test_settings_parsing():
    s = Settings(allowed_origins="https://a.vercel.app/, http://localhost:5173", model_repo_id="",
                 max_upload_size_mb=5, _env_file=None)
    assert s.cors_origins == ["https://a.vercel.app", "http://localhost:5173"]
    assert s.model_repo_id is None
    assert s.max_upload_bytes == 5 * 1024 * 1024
    with pytest.raises(ValidationError):
        Settings(max_upload_size_mb=0, _env_file=None)
