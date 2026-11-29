from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app.api.deps import get_engine
from backend.app.schemas.inspection import CategoriesResponse, CategoryOut
from backend.app.services.inference import InferenceEngine

router = APIRouter(tags=["categories"])


def _pretty(category: str) -> str:
    return category.replace("_", " ").title()


@router.get("/categories", response_model=CategoriesResponse, summary="Inspection categories and readiness")
def list_categories(engine: InferenceEngine = Depends(get_engine)) -> CategoriesResponse:
    """Only categories with a trained, calibrated, loadable model are reported as ready."""
    out = []
    for category, status in sorted(engine.statuses.items()):
        out.append(CategoryOut(
            id=category,
            name=_pretty(category),
            ready=status.ready,
            model_version=status.model_version,
            status="operational" if status.ready else f"unavailable: {status.error}",
        ))
    return CategoriesResponse(categories=out)
