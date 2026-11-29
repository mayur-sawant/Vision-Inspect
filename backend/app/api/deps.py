"""FastAPI dependencies giving routes access to process-wide singletons."""

from __future__ import annotations

from fastapi import Request

from backend.app.core.config import Settings
from backend.app.repositories.result_store import ResultStore
from backend.app.services.inference import InferenceEngine
from backend.app.services.inspection_service import InspectionService


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_engine(request: Request) -> InferenceEngine:
    return request.app.state.engine


def get_store(request: Request) -> ResultStore:
    return request.app.state.store


def get_inspection_service(request: Request) -> InspectionService:
    return request.app.state.inspection_service
