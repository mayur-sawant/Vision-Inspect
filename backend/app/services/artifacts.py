"""Fetch pinned model artifacts from the Hugging Face Hub when not present locally."""

from __future__ import annotations

from pathlib import Path

from backend.app.core.config import Settings
from backend.app.core.logging import get_logger

logger = get_logger(__name__)

# Only serving artifacts are downloaded - never checkpoints or dataset images.
ALLOW_PATTERNS = [
    "model/*/model.onnx",
    "model/*/model_config.json",
    "model/*/training_metadata.json",
    "calibration/*/calibration.json",
    "evaluation/*/evaluation.json",
    "README.md",
]


def local_bundle_present(root: Path) -> bool:
    model_root = root / "model"
    return model_root.is_dir() and any(model_root.glob("*/model.onnx"))


def ensure_artifacts(settings: Settings) -> str:
    """Make sure artifacts exist at settings.model_local_path.

    Returns a short status string. Never raises: a failed download simply
    leaves the engine in the not-ready state, which /health reports.
    """
    root = settings.model_local_path
    if local_bundle_present(root):
        return "local"
    if not settings.model_repo_id:
        logger.warning("No local artifacts at %s and MODEL_REPO_ID is not set", root)
        return "missing"
    try:
        from huggingface_hub import snapshot_download

        logger.info("Downloading artifacts from HF Hub %s@%s", settings.model_repo_id,
                    settings.model_revision or "main")
        root.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=settings.model_repo_id,
            revision=settings.model_revision,
            local_dir=str(root),
            allow_patterns=ALLOW_PATTERNS,
            token=settings.hf_token.get_secret_value() if settings.hf_token else None,
        )
        return "downloaded" if local_bundle_present(root) else "missing"
    except Exception as exc:  # noqa: BLE001
        logger.error("Artifact download failed: %s", exc)
        return "download_failed"
