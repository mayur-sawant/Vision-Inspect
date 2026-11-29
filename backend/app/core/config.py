"""Validated application configuration (environment variables / .env)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


class Settings(BaseSettings):
    """All runtime configuration. Every field maps to an upper-case env var."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=("settings_",),
    )

    app_name: str = "VisionInspect API"
    app_version: str = "1.0.0"
    app_env: Literal["development", "production", "test"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # --- Model artifacts --------------------------------------------------
    # Root directory with the layout model/<cat>/, calibration/<cat>/, evaluation/<cat>/
    model_local_path: Path = DEFAULT_ARTIFACTS_DIR
    # Optional Hugging Face Hub repo used to fetch artifacts when not present locally.
    model_repo_id: str | None = None
    # Pin a commit hash / tag for reproducible deployments.
    model_revision: str | None = None
    hf_token: SecretStr | None = None
    # "cpu" or "auto" (uses CUDA execution provider if onnxruntime-gpu is installed).
    model_device: Literal["cpu", "auto", "cuda"] = "cpu"
    # Number of intra-op threads for ONNX Runtime (0 = library default).
    model_num_threads: int = Field(default=0, ge=0, le=64)

    # --- Upload limits ----------------------------------------------------
    max_upload_size_mb: float = Field(default=10.0, gt=0, le=50)
    max_image_pixels: int = Field(default=40_000_000, gt=0)
    min_image_side: int = Field(default=32, gt=0)
    max_image_side: int = Field(default=10_000, gt=0)

    # --- API --------------------------------------------------------------
    # Comma-separated list of allowed CORS origins, e.g. "https://app.vercel.app,http://localhost:5173"
    allowed_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    inspection_cache_size: int = Field(default=50, ge=1, le=1000)
    # Longest side (px) of images returned to the client / embedded in reports.
    display_max_side: int = Field(default=1024, ge=128, le=4096)
    overlay_alpha: float = Field(default=0.45, ge=0.0, le=1.0)

    @field_validator("model_repo_id", "model_revision", mode="before")
    @classmethod
    def _empty_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("hf_token", mode="before")
    @classmethod
    def _empty_token(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip().rstrip("/") for o in self.allowed_origins.split(",") if o.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_size_mb * 1024 * 1024)


@lru_cache
def get_settings() -> Settings:
    return Settings()
