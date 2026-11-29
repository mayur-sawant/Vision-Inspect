from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from backend.app.core.exceptions import (
    InferenceError,
    ModelConfigError,
    ModelNotReadyError,
    UnsupportedCategoryError,
)
from backend.app.services.inference import Calibration, InferenceEngine
from backend.tests.fixtures import TEST_MODEL_VERSION, build_test_artifacts, synthetic_capsule

REAL_ARTIFACTS = Path(os.environ.get("VI_REAL_ARTIFACTS", Path(__file__).resolve().parents[2] / "artifacts"))


def test_model_loading(engine):
    assert engine.is_ready
    assert engine.ready_categories == ["capsules"]
    bundle = engine.get_bundle("capsules")
    assert bundle.model_version == TEST_MODEL_VERSION
    assert "CPUExecutionProvider" in bundle.model.providers


def test_cpu_inference_normal_and_anomalous(engine):
    normal = engine.predict(synthetic_capsule(), "capsules")
    anomalous = engine.predict(synthetic_capsule(defect=True), "capsules")
    assert normal.anomaly_map.shape == (64, 64)
    assert normal.anomaly_map.dtype == np.float32
    assert not normal.is_anomalous
    assert anomalous.is_anomalous
    assert anomalous.anomaly_score > normal.anomaly_score
    assert anomalous.score_ratio == pytest.approx(anomalous.anomaly_score / 0.5)
    assert normal.inference_ms >= 0


def test_missing_model_reports_not_ready(tmp_path):
    eng = InferenceEngine(tmp_path / "nothing")
    eng.load()
    assert not eng.is_ready
    with pytest.raises(ModelNotReadyError):
        eng.predict(synthetic_capsule(), "capsules")


def test_missing_calibration_marks_category_unready(tmp_path):
    root = build_test_artifacts(tmp_path)
    (root / "calibration" / "capsules" / "calibration.json").unlink()
    eng = InferenceEngine(root)
    eng.load()
    assert not eng.statuses["capsules"].ready
    with pytest.raises(ModelNotReadyError):
        eng.get_bundle("capsules")


def test_version_mismatch_is_invalid_configuration(tmp_path):
    root = build_test_artifacts(tmp_path)
    path = root / "calibration" / "capsules" / "calibration.json"
    data = json.loads(path.read_text())
    data["model_version"] = "other"
    path.write_text(json.dumps(data))
    with pytest.raises(ModelConfigError):
        InferenceEngine(root).load_bundle("capsules")


def test_corrupt_config_is_invalid_configuration(tmp_path):
    root = build_test_artifacts(tmp_path)
    (root / "model" / "capsules" / "model_config.json").write_text("{not json")
    with pytest.raises(ModelConfigError):
        InferenceEngine(root).load_bundle("capsules")


def test_unsupported_category(engine):
    with pytest.raises(UnsupportedCategoryError):
        engine.predict(synthetic_capsule(), "pcb1")


def test_inference_failure_is_wrapped(engine):
    class Broken:
        def predict(self, batch):
            raise RuntimeError("boom")

    engine.bundles["capsules"].model = Broken()
    with pytest.raises(InferenceError):
        engine.predict(synthetic_capsule(), "capsules")


def test_non_finite_output_is_rejected(engine):
    class NaNModel:
        def predict(self, batch):
            return np.full((64, 64), np.nan, np.float32), float("nan")

    engine.bundles["capsules"].model = NaNModel()
    with pytest.raises(InferenceError):
        engine.predict(synthetic_capsule(), "capsules")


def test_calibration_validation():
    base = {"category": "c", "model_version": "v", "method": "m", "image_threshold": 1.0,
            "pixel_threshold": 1.0, "display_range": [0.0, 2.0], "preprocessing": {}}
    assert Calibration.from_dict(base).display_high == 2.0
    with pytest.raises(ModelConfigError):
        Calibration.from_dict({k: v for k, v in base.items() if k != "image_threshold"})
    with pytest.raises(ModelConfigError):
        Calibration.from_dict({**base, "display_range": [2.0, 1.0]})


def test_threshold_math():
    from backend.training.metrics import calibrate_thresholds

    rng = np.random.default_rng(0)
    scores = rng.normal(1.0, 0.1, 500)
    maps = rng.normal(0.2, 0.05, (20, 32, 32)).astype(np.float32)
    cal = calibrate_thresholds(scores, maps, image_quantile=0.99, pixel_quantile=0.999)
    assert cal["image_threshold"] == pytest.approx(np.quantile(scores, 0.99))
    assert cal["pixel_threshold"] == pytest.approx(np.quantile(maps, 0.999), rel=1e-5)
    low, high = cal["display_range"]
    assert low < cal["pixel_threshold"] < high
    assert (low + high) / 2 == pytest.approx(cal["pixel_threshold"])


@pytest.mark.skipif(not (REAL_ARTIFACTS / "model" / "capsules" / "model.onnx").is_file(),
                    reason="trained capsules model artifacts not available")
def test_integration_real_trained_model():
    """Uses the actual exported EfficientAD model (no mocks)."""
    eng = InferenceEngine(REAL_ARTIFACTS)
    eng.load()
    assert eng.statuses["capsules"].ready, eng.statuses["capsules"].error
    bundle = eng.get_bundle("capsules")
    result = eng.predict(synthetic_capsule(width=640, height=420), "capsules")
    assert result.anomaly_map.shape == tuple(bundle.preprocess_config.image_size)
    assert np.isfinite(result.anomaly_score)

    manifest = Path(__file__).resolve().parents[2] / "datasets" / "processed" / "visa" / "capsules" / "manifest.json"
    if manifest.is_file():
        from backend.app.services.preprocessing import load_image_file

        records = json.loads(manifest.read_text())["records"]
        test = [r for r in records if r["split"] == "test"]
        normal = next(r for r in test if r["label"] == "normal")
        anomaly = next(r for r in test if r["label"] == "anomaly")
        root = manifest.parents[3] / "raw" / "visa"
        s_norm = eng.predict(load_image_file(root / normal["image"]), "capsules").anomaly_score
        s_anom = eng.predict(load_image_file(root / anomaly["image"]), "capsules").anomaly_score
        assert np.isfinite(s_norm) and np.isfinite(s_anom)
