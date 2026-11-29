"""FastAPI application factory.

Run locally:   uvicorn backend.app.main:app --reload
Cloud Run:     the container runs uvicorn on 0.0.0.0:$PORT (see Dockerfile).
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.formparsers import MultiPartParser

from backend.app.api.router import api_router
from backend.app.api.routes import health
from backend.app.core.config import Settings, get_settings
from backend.app.core.exceptions import VisionInspectError
from backend.app.core.logging import configure_logging, get_logger
from backend.app.core.middleware import BodySizeLimitMiddleware
from backend.app.repositories.result_store import ResultStore
from backend.app.services.artifacts import ensure_artifacts
from backend.app.services.inference import InferenceEngine
from backend.app.services.inspection_service import InspectionService

logger = get_logger(__name__)

# Multipart overhead allowance on top of the image size limit.
_MULTIPART_SLACK = 64 * 1024


def create_app(settings: Settings | None = None, engine: InferenceEngine | None = None) -> FastAPI:
    """Build the app. Tests inject ``settings``/``engine``; production uses env config."""
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if engine is None:
            # Load once per process; never trains.
            app.state.artifact_source = ensure_artifacts(settings)
            eng = InferenceEngine(settings.model_local_path, settings.model_device, settings.model_num_threads)
            eng.load()
        else:
            app.state.artifact_source = "injected"
            eng = engine
        store = ResultStore(settings.inspection_cache_size)
        app.state.settings = settings
        app.state.engine = eng
        app.state.store = store
        app.state.inspection_service = InspectionService(eng, store, settings)
        logger.info("VisionInspect ready=%s categories=%s", eng.is_ready, eng.ready_categories)
        yield

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Industrial visual anomaly inspection powered by EfficientAD (Anomalib) and ONNX Runtime.",
        lifespan=lifespan,
    )

    # Keep multipart uploads in memory (bounded by the body limit) instead of
    # spooling files > 1 MB to a temporary file on disk.
    MultiPartParser.spool_max_size = settings.max_upload_bytes + _MULTIPART_SLACK

    # Order matters: the last middleware added is the outermost. CORS must wrap
    # the body limit so 413 responses still carry CORS headers for the browser.
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_upload_bytes + _MULTIPART_SLACK,
                       limit_mb=settings.max_upload_size_mb)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["Content-Disposition"],
    )

    @app.exception_handler(VisionInspectError)
    async def domain_error(_: Request, exc: VisionInspectError):
        return JSONResponse(status_code=exc.status_code,
                            content={"error": exc.error_code, "message": exc.message, "details": exc.details})

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content={
            "error": "validation_error",
            "message": "Request validation failed.",
            "details": {"errors": [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]},
        })

    @app.exception_handler(Exception)
    async def unexpected_error(_: Request, exc: Exception):
        logger.exception("Unhandled error: %s", exc)
        return JSONResponse(status_code=500, content={
            "error": "internal_error", "message": "An unexpected error occurred.", "details": {},
        })

    @app.get("/", tags=["health"], summary="API name and version")
    def root() -> dict:
        return {"name": settings.app_name, "version": settings.app_version, "docs": "/docs"}

    app.include_router(health.router)
    app.include_router(api_router)
    return app


app = create_app()
