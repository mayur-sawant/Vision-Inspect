"""ONNX Runtime inference engine for exported EfficientAD models.

Artifact layout (identical locally and in the Hugging Face model repo)::

    <MODEL_LOCAL_PATH>/
        model/<category>/model.onnx
        model/<category>/model_config.json
        calibration/<category>/calibration.json
        evaluation/<category>/evaluation.json      (optional, for /metrics)

The engine is created once per process (see ``main.py`` lifespan) and never
trains. If artifacts are missing or inconsistent the category is reported as
not ready; no placeholder predictions are ever produced.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from backend.app.core.exceptions import (
    InferenceError,
    ModelConfigError,
    ModelNotReadyError,
    UnsupportedCategoryError,
)
from backend.app.core.logging import get_logger
from backend.app.services.preprocessing import PreprocessConfig, preprocess

logger = get_logger(__name__)

REQUIRED_CALIBRATION_KEYS = ("category", "model_version", "method", "image_threshold", "pixel_threshold",
                             "display_range", "preprocessing")


class AnomalyModel(Protocol):
    """Anything that maps a preprocessed NCHW tensor to (map, score)."""

    def predict(self, batch: np.ndarray) -> tuple[np.ndarray, float]: ...


class OnnxAnomalyModel:
    """Thin wrapper around an onnxruntime InferenceSession."""

    def __init__(self, model_path: Path, device: str = "cpu", num_threads: int = 0) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if num_threads:
            options.intra_op_num_threads = num_threads
        available = ort.get_available_providers()
        providers = ["CPUExecutionProvider"]
        if device in ("auto", "cuda") and "CUDAExecutionProvider" in available:
            providers.insert(0, "CUDAExecutionProvider")
        elif device == "cuda":
            logger.warning("CUDA requested but CUDAExecutionProvider unavailable; using CPU")
        self.session = ort.InferenceSession(str(model_path), sess_options=options, providers=providers)
        self.providers = self.session.get_providers()
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        self.output_names = [o.name for o in self.session.get_outputs()]
        if "anomaly_map" not in self.output_names:
            raise ModelConfigError(f"ONNX model has no 'anomaly_map' output (outputs: {self.output_names})")

    def predict(self, batch: np.ndarray) -> tuple[np.ndarray, float]:
        outputs = dict(zip(self.output_names, self.session.run(None, {self.input_name: batch}), strict=True))
        amap = np.asarray(outputs["anomaly_map"], dtype=np.float32).squeeze()
        score = float(np.asarray(outputs["pred_score"]).reshape(-1)[0]) if "pred_score" in outputs \
            else float(amap.max())
        return amap, score


@dataclass(frozen=True)
class Calibration:
    category: str
    model_version: str
    method: str
    image_threshold: float
    pixel_threshold: float
    display_low: float
    display_high: float
    raw: dict

    @classmethod
    def from_dict(cls, data: dict) -> Calibration:
        missing = [k for k in REQUIRED_CALIBRATION_KEYS if k not in data]
        if missing:
            raise ModelConfigError(f"Calibration file missing keys: {missing}")
        low, high = (float(v) for v in data["display_range"])
        image_t, pixel_t = float(data["image_threshold"]), float(data["pixel_threshold"])
        if not all(np.isfinite(v) for v in (low, high, image_t, pixel_t)) or high <= low:
            raise ModelConfigError("Calibration contains non-finite or inconsistent values")
        return cls(data["category"], data["model_version"], data["method"], image_t, pixel_t, low, high, data)


@dataclass
class ModelBundle:
    category: str
    model: AnomalyModel
    model_config: dict
    calibration: Calibration
    preprocess_config: PreprocessConfig
    runtime: str = "onnxruntime"

    @property
    def model_version(self) -> str:
        return self.model_config["model_version"]


@dataclass
class RawPrediction:
    category: str
    anomaly_score: float
    anomaly_map: np.ndarray  # model resolution, raw values
    is_anomalous: bool
    image_threshold: float
    score_ratio: float
    preprocess_ms: float
    inference_ms: float


@dataclass
class CategoryStatus:
    category: str
    ready: bool
    model_version: str | None = None
    error: str | None = None


@dataclass
class InferenceEngine:
    """Loads all available category bundles once and serves predictions."""

    artifacts_dir: Path
    device: str = "cpu"
    num_threads: int = 0
    bundles: dict[str, ModelBundle] = field(default_factory=dict)
    statuses: dict[str, CategoryStatus] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # ---------------------------------------------------------------- loading
    def load(self) -> None:
        model_root = self.artifacts_dir / "model"
        self.bundles.clear()
        self.statuses.clear()
        if not model_root.is_dir():
            logger.warning("No model directory at %s; inference is not ready", model_root)
            return
        for cat_dir in sorted(p for p in model_root.iterdir() if p.is_dir()):
            category = cat_dir.name
            try:
                self.bundles[category] = self.load_bundle(category)
                self.statuses[category] = CategoryStatus(category, True, self.bundles[category].model_version)
                logger.info("Loaded model for category '%s' (%s)", category, self.bundles[category].model_version)
            except Exception as exc:  # noqa: BLE001 - recorded and surfaced via /health
                logger.error("Failed to load model for '%s': %s", category, exc)
                self.statuses[category] = CategoryStatus(category, False, error=str(exc))

    def load_bundle(self, category: str) -> ModelBundle:
        model_dir = self.artifacts_dir / "model" / category
        model_path = model_dir / "model.onnx"
        config_path = model_dir / "model_config.json"
        calib_path = self.artifacts_dir / "calibration" / category / "calibration.json"
        for path in (model_path, config_path, calib_path):
            if not path.is_file():
                raise ModelNotReadyError(f"Missing artifact: {path.relative_to(self.artifacts_dir)}")
        try:
            model_config = json.loads(config_path.read_text(encoding="utf-8"))
            calibration = Calibration.from_dict(json.loads(calib_path.read_text(encoding="utf-8")))
            preprocess_config = PreprocessConfig.from_dict(model_config["preprocessing"])
            model_config["model_version"]  # noqa: B018 - required key
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            raise ModelConfigError(f"Invalid model configuration for '{category}': {exc}") from exc

        if calibration.category != category or model_config.get("category") != category:
            raise ModelConfigError(f"Category mismatch in artifacts for '{category}'")
        if calibration.model_version != model_config["model_version"]:
            raise ModelConfigError(
                f"Calibration was computed for model '{calibration.model_version}' but the model is "
                f"'{model_config['model_version']}'. Re-run calibration."
            )
        if PreprocessConfig.from_dict(calibration.raw["preprocessing"]) != preprocess_config:
            raise ModelConfigError("Calibration preprocessing differs from model preprocessing")

        model = OnnxAnomalyModel(model_path, self.device, self.num_threads)
        expected_chw = [3, *preprocess_config.image_size]
        if list(model.input_shape[1:]) != expected_chw:
            raise ModelConfigError(
                f"Model input shape {model.input_shape} does not match preprocessing config {expected_chw}"
            )
        return ModelBundle(category, model, model_config, calibration, preprocess_config)

    # --------------------------------------------------------------- queries
    @property
    def is_ready(self) -> bool:
        return bool(self.bundles)

    @property
    def ready_categories(self) -> list[str]:
        return sorted(self.bundles)

    def get_bundle(self, category: str) -> ModelBundle:
        if category in self.bundles:
            return self.bundles[category]
        status = self.statuses.get(category)
        if status is not None:
            raise ModelNotReadyError(f"Model for category '{category}' is not ready: {status.error}")
        if not self.bundles:
            raise ModelNotReadyError("No trained model is loaded. Train/export a model or configure MODEL_REPO_ID.")
        raise UnsupportedCategoryError(
            f"Category '{category}' is not supported. Available: {', '.join(self.ready_categories)}",
        )

    # ------------------------------------------------------------- inference
    def predict(self, image, category: str) -> RawPrediction:
        bundle = self.get_bundle(category)
        t0 = time.perf_counter()
        batch = preprocess(image, bundle.preprocess_config)
        t1 = time.perf_counter()
        try:
            # onnxruntime sessions are thread-safe, but serialising keeps peak
            # memory predictable on small (1-2 GiB) Cloud Run instances.
            with self._lock:
                amap, score = bundle.model.predict(batch)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Inference failed for category '%s'", category)
            raise InferenceError("Model inference failed.") from exc
        t2 = time.perf_counter()
        if amap.ndim != 2 or not np.isfinite(score) or not np.all(np.isfinite(amap)):
            raise InferenceError("Model returned an invalid output (non-finite or wrong shape).")
        threshold = bundle.calibration.image_threshold
        return RawPrediction(
            category=category,
            anomaly_score=score,
            anomaly_map=amap,
            is_anomalous=score > threshold,
            image_threshold=threshold,
            score_ratio=score / threshold if threshold > 0 else float("inf"),
            preprocess_ms=(t1 - t0) * 1000,
            inference_ms=(t2 - t1) * 1000,
        )
