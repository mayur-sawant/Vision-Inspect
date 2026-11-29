from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from backend.app.api.deps import get_engine, get_settings_dep, get_store
from backend.app.core.config import Settings
from backend.app.repositories.result_store import ResultStore
from backend.app.schemas.inspection import HealthResponse
from backend.app.services.inference import InferenceEngine

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Service health and model readiness")
def health(
    request: Request,
    engine: InferenceEngine = Depends(get_engine),
    store: ResultStore = Depends(get_store),
    settings: Settings = Depends(get_settings_dep),
) -> HealthResponse:
    # Always HTTP 200 so the container stays up and can report *why* it is not ready.
    return HealthResponse(
        status="ok" if engine.is_ready else "degraded",
        model_ready=engine.is_ready,
        ready_categories=engine.ready_categories,
        artifact_source=request.app.state.artifact_source,
        version=settings.app_version,
        environment=settings.app_env,
        cached_inspections=len(store),
    )
