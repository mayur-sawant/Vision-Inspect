from fastapi import APIRouter

from backend.app.api.routes import categories, inspection, metrics

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(categories.router)
api_router.include_router(inspection.router)
api_router.include_router(metrics.router)
