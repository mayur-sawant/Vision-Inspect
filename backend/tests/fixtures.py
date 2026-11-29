"""Synthetic test fixtures.

These images and the tiny ONNX "model" exist ONLY to exercise code paths.
They are never used as evidence of model accuracy.

The test model is a 2-node ONNX graph: anomaly_map = mean over RGB channels,
pred_score = max(anomaly_map). Synthetic "normal" images are dark; synthetic
"anomalous" images contain a bright square, so the graph's output is
predictable and the full real ONNX Runtime path is exercised.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

TEST_MODEL_VERSION = "test-fixture-v0"
TEST_SIZE = (64, 64)


def synthetic_capsule(width: int = 320, height: int = 200, defect: bool = False, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = np.full((height, width, 3), 30, dtype=np.uint8)
    arr += rng.integers(0, 8, size=arr.shape, dtype=np.uint8)
    # A capsule-ish ellipse.
    yy, xx = np.mgrid[0:height, 0:width]
    ellipse = ((xx - width / 2) / (width * 0.35)) ** 2 + ((yy - height / 2) / (height * 0.22)) ** 2 <= 1
    arr[ellipse] = (60, 60, 70)
    if defect:
        y0, x0 = height // 3, width // 2
        arr[y0:y0 + height // 6, x0:x0 + width // 8] = 250
    return Image.fromarray(arr, "RGB")


def encode(img: Image.Image, fmt: str = "PNG", **kwargs) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kwargs)
    return buf.getvalue()


def build_test_onnx(path: Path, size: tuple[int, int] = TEST_SIZE) -> None:
    import onnx
    from onnx import TensorProto, helper

    h, w = size
    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, h, w])
    amap = helper.make_tensor_value_info("anomaly_map", TensorProto.FLOAT, [1, 1, h, w])
    score = helper.make_tensor_value_info("pred_score", TensorProto.FLOAT, [1])
    nodes = [
        helper.make_node("ReduceMean", ["input"], ["anomaly_map"], axes=[1], keepdims=1),
        helper.make_node("ReduceMax", ["anomaly_map"], ["max4d"], axes=[1, 2, 3], keepdims=0),
        helper.make_node("Identity", ["max4d"], ["pred_score"]),
    ]
    graph = helper.make_graph(nodes, "visioninspect_test_fixture", [inp], [amap, score])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="tests")
    model.ir_version = 8
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))


def build_test_artifacts(root: Path, category: str = "capsules", *, size: tuple[int, int] = TEST_SIZE,
                         with_evaluation: bool = False) -> Path:
    """Create a complete artifact tree (model, config, calibration) under root."""
    preprocessing = {"image_size": list(size), "interpolation": "area", "scale": 1 / 255,
                     "mean": None, "std": None, "color_space": "RGB", "layout": "NCHW"}
    build_test_onnx(root / "model" / category / "model.onnx", size)
    (root / "model" / category / "model_config.json").write_text(json.dumps({
        "model_name": "TestFixture", "model_version": TEST_MODEL_VERSION, "category": category,
        "preprocessing": preprocessing,
    }), encoding="utf-8")
    calib_dir = root / "calibration" / category
    calib_dir.mkdir(parents=True, exist_ok=True)
    (calib_dir / "calibration.json").write_text(json.dumps({
        "category": category, "model_version": TEST_MODEL_VERSION, "method": "normal_validation_quantile",
        # Dark images have mean ~0.25 at most; a bright square gives ~0.98.
        "image_threshold": 0.5, "pixel_threshold": 0.5, "display_range": [0.1, 0.9],
        "preprocessing": preprocessing,
    }), encoding="utf-8")
    if with_evaluation:
        eval_dir = root / "evaluation" / category
        eval_dir.mkdir(parents=True, exist_ok=True)
        (eval_dir / "evaluation.json").write_text(json.dumps({
            "model_version": TEST_MODEL_VERSION, "evaluated_at": "2026-01-01T00:00:00Z",
            "metrics": {"image_auroc": 0.5}, "note": "fixture",
        }), encoding="utf-8")
    return root
