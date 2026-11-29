"""Domain exceptions. Each carries the HTTP status the API layer should use."""

from __future__ import annotations


class VisionInspectError(Exception):
    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ImageValidationError(VisionInspectError):
    status_code = 422
    error_code = "invalid_image"


class UnsupportedMediaError(ImageValidationError):
    status_code = 415
    error_code = "unsupported_media_type"


class PayloadTooLargeError(ImageValidationError):
    status_code = 413
    error_code = "payload_too_large"


class UnsupportedCategoryError(VisionInspectError):
    status_code = 404
    error_code = "unsupported_category"


class ModelNotReadyError(VisionInspectError):
    status_code = 503
    error_code = "model_not_ready"


class ModelConfigError(VisionInspectError):
    status_code = 503
    error_code = "invalid_model_configuration"


class InferenceError(VisionInspectError):
    status_code = 500
    error_code = "inference_failed"


class InspectionNotFoundError(VisionInspectError):
    status_code = 404
    error_code = "inspection_not_found"
