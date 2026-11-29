from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.core.config import Settings  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from backend.app.services.inference import InferenceEngine  # noqa: E402
from backend.tests.fixtures import build_test_artifacts  # noqa: E402


@pytest.fixture
def artifacts_dir(tmp_path: Path) -> Path:
    return build_test_artifacts(tmp_path / "artifacts", with_evaluation=True)


@pytest.fixture
def settings(artifacts_dir: Path) -> Settings:
    return Settings(app_env="test", model_local_path=artifacts_dir, model_repo_id=None,
                    max_upload_size_mb=2, inspection_cache_size=5, _env_file=None)


@pytest.fixture
def engine(artifacts_dir: Path) -> InferenceEngine:
    eng = InferenceEngine(artifacts_dir)
    eng.load()
    return eng


@pytest.fixture
def client(settings: Settings, engine: InferenceEngine):
    from fastapi.testclient import TestClient

    with TestClient(create_app(settings, engine)) as c:
        yield c


@pytest.fixture
def empty_client(tmp_path: Path):
    """App whose artifact directory is empty -> model not ready."""
    from fastapi.testclient import TestClient

    s = Settings(app_env="test", model_local_path=tmp_path / "none", model_repo_id=None, _env_file=None)
    with TestClient(create_app(s)) as c:
        yield c
