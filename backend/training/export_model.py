"""Export the trained EfficientAD model to ONNX and verify it against PyTorch.

    python -m backend.training.export_model --category capsules

Checks (written to artifacts/model/<category>/export_report.json):
    * output names and shapes
    * anomaly-map max / mean absolute difference vs PyTorch
    * anomaly-score absolute / relative difference
    * agreement of the calibrated decision (if calibration exists)
    * CPU latency (PyTorch vs ONNX Runtime) and ONNX Runtime peak memory
      (measured in a fresh subprocess, i.e. what the API process would need)

If verification fails, the file is renamed to model.onnx.unverified so the
API can never load it.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import UTC, datetime

import numpy as np

from backend.training.common import (
    PROJECT_ROOT,
    calibration_dir,
    load_torch_model,
    model_dir,
    read_json,
    write_json,
)

MAP_ATOL = 1e-3  # anomaly maps are O(0.1-1); 1e-3 is far below any decision-relevant change
SCORE_RTOL = 1e-3

_MEMORY_PROBE = r"""
import json, sys, time
import numpy as np
import psutil
proc = psutil.Process()
base = proc.memory_info().rss
from backend.app.services.inference import OnnxAnomalyModel
m = OnnxAnomalyModel(sys.argv[1])
x = np.random.default_rng(0).random((1, 3, int(sys.argv[2]), int(sys.argv[3])), dtype=np.float32)
times = []
for _ in range(int(sys.argv[4])):
    t = time.perf_counter(); m.predict(x); times.append((time.perf_counter() - t) * 1000)
info = proc.memory_info()
peak = getattr(info, "peak_wset", None)
if peak is None:
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
print(json.dumps({"rss_before_mb": base / 2**20, "rss_after_mb": info.rss / 2**20,
                  "peak_mb": peak / 2**20, "latency_ms": times}))
"""


def _export(wrapper, dummy, path, opset: int) -> str:
    import torch

    kwargs = dict(input_names=["input"], output_names=["anomaly_map", "pred_score"], opset_version=opset)
    try:
        torch.onnx.export(wrapper, (dummy,), str(path), dynamo=False, **kwargs)
        return "torchscript"
    except Exception as exc:  # noqa: BLE001 - fall back to the dynamo exporter
        print(f"TorchScript exporter failed ({exc!r}); trying dynamo exporter")
        torch.onnx.export(wrapper, (dummy,), str(path), dynamo=True, external_data=False, **kwargs)
        return "dynamo"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--category", default="capsules")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--samples", type=int, default=16, help="Validation/test images used for verification")
    p.add_argument("--latency-runs", type=int, default=20)
    args = p.parse_args(argv)

    import onnx
    import torch

    from backend.app.services.inference import OnnxAnomalyModel
    from backend.app.services.preprocessing import PreprocessConfig
    from backend.training.dataset import VisaDataModule, load_manifest

    model, cfg = load_torch_model(args.category, "cpu")
    pre = PreprocessConfig.from_dict(cfg["preprocessing"])
    h, w = pre.image_size

    class ExportWrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            out = self.inner(x)
            return out.anomaly_map, out.pred_score.reshape(-1)

    wrapper = ExportWrapper(model).eval()
    out_dir = model_dir(args.category)
    onnx_path = out_dir / "model.onnx"
    for stale in (onnx_path, out_dir / "model.onnx.unverified"):
        stale.unlink(missing_ok=True)

    dummy = torch.zeros(1, 3, h, w)
    exporter = _export(wrapper, dummy, onnx_path, args.opset)
    onnx.checker.check_model(str(onnx_path))
    size_mb = onnx_path.stat().st_size / 2**20
    print(f"Exported {onnx_path} ({size_mb:.1f} MB, exporter={exporter})")

    # ---- numerical verification on real images (val normals + some test anomalies)
    dm = VisaDataModule(load_manifest(args.category), pre)
    samples = [dm.val_data[i]["image"] for i in range(min(args.samples // 2, len(dm.val_data)))]
    anomalies = [i for i, r in enumerate(dm.test_data.records) if r["label"] == "anomaly"]
    samples += [dm.test_data[i]["image"] for i in anomalies[: args.samples - len(samples)]]

    ort_model = OnnxAnomalyModel(onnx_path)
    cal_path = calibration_dir(args.category) / "calibration.json"
    threshold = read_json(cal_path)["image_threshold"] if cal_path.is_file() else None

    map_max, map_mean, score_abs, score_rel, decisions_agree, shapes_ok = [], [], [], [], [], True
    torch_ms, ort_ms = [], []
    for img in samples:
        x = img.unsqueeze(0)
        t = time.perf_counter()
        with torch.no_grad():
            t_map, t_score = wrapper(x)
        torch_ms.append((time.perf_counter() - t) * 1000)
        t_map = t_map.numpy().squeeze()
        t_score = float(t_score.numpy()[0])
        t = time.perf_counter()
        o_map, o_score = ort_model.predict(x.numpy())
        ort_ms.append((time.perf_counter() - t) * 1000)
        shapes_ok &= o_map.shape == t_map.shape == (h, w)
        diff = np.abs(o_map - t_map)
        map_max.append(float(diff.max()))
        map_mean.append(float(diff.mean()))
        score_abs.append(abs(o_score - t_score))
        score_rel.append(abs(o_score - t_score) / max(abs(t_score), 1e-8))
        if threshold is not None:
            decisions_agree.append((o_score > threshold) == (t_score > threshold))

    passed = shapes_ok and max(map_max) < MAP_ATOL and max(score_rel) < SCORE_RTOL and all(decisions_agree)

    # ---- memory + latency in a clean process (what the API would see)
    probe = subprocess.run(
        [sys.executable, "-c", _MEMORY_PROBE, str(onnx_path), str(h), str(w), str(args.latency_runs)],
        capture_output=True, text=True, cwd=PROJECT_ROOT, check=False,
    )
    memory = json.loads(probe.stdout.strip().splitlines()[-1]) if probe.returncode == 0 else {
        "error": probe.stderr[-2000:]}
    if "latency_ms" in memory:
        lat = np.asarray(memory.pop("latency_ms")[1:])  # drop warm-up run
        memory["ort_latency_ms"] = {"mean": float(lat.mean()), "p50": float(np.median(lat)),
                                    "p95": float(np.quantile(lat, 0.95))}

    report = {
        "category": args.category,
        "model_version": cfg["model_version"],
        "exported_at": datetime.now(UTC).isoformat(),
        "exporter": exporter,
        "opset": args.opset,
        "onnx_file_mb": round(size_mb, 2),
        "inputs": [{"name": i.name, "shape": i.shape} for i in ort_model.session.get_inputs()],
        "outputs": [{"name": o.name, "shape": o.shape} for o in ort_model.session.get_outputs()],
        "verification": {
            "passed": bool(passed),
            "n_samples": len(samples),
            "shapes_ok": bool(shapes_ok),
            "anomaly_map_max_abs_diff": max(map_max),
            "anomaly_map_mean_abs_diff": float(np.mean(map_mean)),
            "score_max_abs_diff": max(score_abs),
            "score_max_rel_diff": max(score_rel),
            "decision_agreement": (sum(decisions_agree) / len(decisions_agree)) if decisions_agree else None,
            "tolerances": {"map_atol": MAP_ATOL, "score_rtol": SCORE_RTOL},
        },
        "cpu_latency_ms_in_process": {"torch_mean": float(np.mean(torch_ms[1:])),
                                      "onnxruntime_mean": float(np.mean(ort_ms[1:]))},
        "onnxruntime_memory_probe": memory,
    }
    write_json(out_dir / "export_report.json", report)
    print(json.dumps(report["verification"], indent=2))
    print(json.dumps(report["cpu_latency_ms_in_process"], indent=2))
    print(json.dumps(memory, indent=2))
    if not passed:
        onnx_path.rename(out_dir / "model.onnx.unverified")
        print("VERIFICATION FAILED - model renamed to model.onnx.unverified (not loadable by the API)")
        return 1
    print("Verification passed. Next: python -m backend.training.evaluate --category", args.category)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
