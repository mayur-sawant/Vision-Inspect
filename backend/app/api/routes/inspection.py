from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, Query, Response, UploadFile
from fastapi.concurrency import run_in_threadpool

from backend.app.api.deps import get_inspection_service, get_settings_dep, get_store
from backend.app.core.config import Settings
from backend.app.core.exceptions import InspectionNotFoundError, PayloadTooLargeError
from backend.app.repositories.result_store import InspectionRecord, ResultStore
from backend.app.schemas.inspection import ErrorResponse, InspectionResponse, VisualizationKind
from backend.app.services.inspection_service import InspectionService
from backend.app.services.report_generator import generate_report

router = APIRouter(prefix="/inspections", tags=["inspections"])

_ERRORS = {code: {"model": ErrorResponse} for code in (404, 413, 415, 422, 500, 503)}


@router.post("", response_model=InspectionResponse, status_code=201, responses=_ERRORS,
             summary="Run a visual inspection on an uploaded image")
async def create_inspection(
    image: UploadFile = File(..., description="JPEG, PNG or WebP image"),
    category: str = Form(..., min_length=1, max_length=64, pattern=r"^[a-z0-9_]+$"),
    include_images: bool = Query(True, description="Embed visualizations as data URLs in the response"),
    service: InspectionService = Depends(get_inspection_service),
    settings: Settings = Depends(get_settings_dep),
) -> InspectionResponse:
    # Read at most limit+1 bytes so oversized uploads are rejected without buffering them fully.
    data = await image.read(settings.max_upload_bytes + 1)
    await image.close()
    if len(data) > settings.max_upload_bytes:
        raise PayloadTooLargeError(f"File exceeds the {settings.max_upload_size_mb:g} MB upload limit.")
    # CPU-bound work runs off the event loop.
    return await run_in_threadpool(service.inspect, data, category, include_images)


def _record(inspection_id: str, store: ResultStore) -> InspectionRecord:
    record = store.get(inspection_id)
    if record is None:
        raise InspectionNotFoundError(
            "Inspection not found. Results are kept in memory only and may have expired or been lost "
            "after a server restart.",
        )
    return record


@router.get("/{inspection_id}", response_model=InspectionResponse, responses=_ERRORS,
            summary="Retrieve a recent inspection result")
def get_inspection(inspection_id: str, store: ResultStore = Depends(get_store)) -> InspectionResponse:
    return _record(inspection_id, store).result


@router.get("/{inspection_id}/visualization", responses={**_ERRORS, 200: {"content": {"image/jpeg": {}}}},
            response_class=Response, summary="Original, heatmap or overlay image")
def get_visualization(
    inspection_id: str,
    kind: VisualizationKind = Query("overlay"),
    store: ResultStore = Depends(get_store),
) -> Response:
    data, mime = _record(inspection_id, store).images[kind]
    return Response(content=data, media_type=mime, headers={"Cache-Control": "private, max-age=3600"})


@router.get("/{inspection_id}/report", responses={**_ERRORS, 200: {"content": {"application/pdf": {}}}},
            response_class=Response, summary="Download a PDF inspection report")
async def get_report(inspection_id: str, store: ResultStore = Depends(get_store)) -> Response:
    record = _record(inspection_id, store)
    pdf = await run_in_threadpool(generate_report, record)
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="visioninspect-{inspection_id[:12]}.pdf"'},
    )
