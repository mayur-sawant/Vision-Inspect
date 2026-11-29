from __future__ import annotations

import json

from fastapi import APIRouter, Depends, Query

from backend.app.api.deps import get_engine, get_settings_dep
from backend.app.core.config import Settings
from backend.app.core.exceptions import UnsupportedCategoryError
from backend.app.schemas.inspection import MetricsResponse
from backend.app.services.inference import InferenceEngine

router = APIRouter(tags=["metrics"])


@router.get("/metrics", response_model=MetricsResponse, summary="Evaluation metrics from the actual report")
def get_metrics(
    category: str = Query("capsules", pattern=r"^[a-z0-9_]+$"),
    engine: InferenceEngine = Depends(get_engine),
    settings: Settings = Depends(get_settings_dep),
) -> MetricsResponse:
    root = settings.model_local_path
    if category not in engine.statuses and not (root / "evaluation" / category).is_dir():
        raise UnsupportedCategoryError(f"Unknown category '{category}'")
    path = root / "evaluation" / category / "evaluation.json"
    if not path.is_file():
        return MetricsResponse(category=category, status="not_evaluated",
                               note="No evaluation report found. Run backend.training.evaluate.")
    report = json.loads(path.read_text(encoding="utf-8"))
    return MetricsResponse(
        category=category,
        status="evaluated",
        model_version=report.get("model_version"),
        metrics=report.get("metrics"),
        calibration=report.get("calibration"),
        evaluated_at=report.get("evaluated_at"),
        dataset=report.get("dataset"),
        score_distribution=report.get("score_distribution"),
        note=report.get("note"),
    )
