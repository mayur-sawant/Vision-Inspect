"""Evaluate a trained model on the held-out official VisA test split.

    python -m backend.training.evaluate --category capsules

Uses the exported ONNX model by default (the artifact that is actually
deployed); ``--backend torch`` evaluates the PyTorch weights instead.

Threshold-free metrics: image AUROC, pixel AUROC, AUPRO@0.3.
Metrics at the calibrated thresholds (from validation data, never tuned on
test): precision, recall, F1, specificity, confusion matrix, pixel F1/IoU.
The oracle best-F1 on test is reported for reference only.

Outputs: artifacts/evaluation/<category>/evaluation.json, evaluation_report.md,
examples/*.png
"""

from __future__ import annotations

import argparse
import time
from datetime import UTC, datetime

import cv2
import numpy as np

from backend.app.services import visualization as viz
from backend.app.services.anomaly_map import scale_for_display
from backend.training.common import (
    calibration_dir,
    evaluation_dir,
    get_scorer,
    read_json,
    score_split,
    write_json,
)
from backend.training.metrics import aupro, auroc, best_f1, binary_metrics


def _example_panel(image_u8: np.ndarray, amap: np.ndarray, gt: np.ndarray, cal: dict, title: str) -> np.ndarray:
    low, high = cal["display_range"]
    scaled = scale_for_display(amap, low, high)
    heat = viz.heatmap_rgb(scaled)
    over = viz.overlay_rgb(image_u8, heat, scaled, 0.5)
    pred = (amap > cal["pixel_threshold"]).astype(np.uint8)
    for mask, color in ((gt.astype(np.uint8), (0, 255, 0)), (pred, (255, 60, 60))):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(over, contours, -1, color, 1)
    panel = np.concatenate([image_u8, heat, over], axis=1)
    bar = np.full((22, panel.shape[1], 3), 15, np.uint8)
    cv2.putText(bar, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
    return np.concatenate([bar, panel], axis=0)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--category", default="capsules")
    p.add_argument("--backend", default="auto", choices=["auto", "onnx", "torch"])
    p.add_argument("--examples", type=int, default=8)
    args = p.parse_args(argv)

    scorer = get_scorer(args.category, args.backend)
    cfg = scorer.config
    t0 = time.perf_counter()
    test = score_split(scorer, args.category, "test")
    elapsed = time.perf_counter() - t0
    labels = test.labels.astype(bool)

    cal_path = calibration_dir(args.category) / "calibration.json"
    cal = read_json(cal_path) if cal_path.is_file() else None
    if cal and cal["model_version"] != cfg["model_version"]:
        raise SystemExit("Calibration belongs to a different model version; re-run calibrate.")

    metrics: dict = {
        "image_auroc": auroc(labels, test.scores),
        "pixel_auroc": auroc(test.masks, test.maps) if test.masks is not None else None,
        "aupro_0.3": aupro(test.masks, test.maps) if test.masks is not None else None,
    }
    if cal:
        img = binary_metrics(labels, test.scores > cal["image_threshold"])
        metrics.update({k: img[k] for k in ("precision", "recall", "f1", "accuracy", "specificity")})
        metrics["confusion_matrix"] = img["confusion_matrix"]
        pix = binary_metrics(test.masks, test.maps > cal["pixel_threshold"])
        inter = pix["confusion_matrix"]["tp"]
        union = inter + pix["confusion_matrix"]["fp"] + pix["confusion_matrix"]["fn"]
        metrics["pixel"] = {"precision": pix["precision"], "recall": pix["recall"], "f1": pix["f1"],
                            "iou": inter / union if union else 0.0}
    metrics["oracle_best_f1_reference_only"] = best_f1(labels, test.scores)

    report = {
        "category": args.category,
        "model_version": cfg["model_version"],
        "model_name": cfg.get("model_name"),
        "runtime": scorer.runtime,
        "evaluated_at": datetime.now(UTC).isoformat(),
        "dataset": {
            "name": "VisA", "split": "official 1cls test (held out)",
            "n_images": int(labels.size), "n_normal": int((~labels).sum()), "n_anomalous": int(labels.sum()),
            "pixel_eval_resolution": cfg["preprocessing"]["image_size"],
        },
        "metrics": metrics,
        "calibration": None if not cal else {
            "method": cal["method"], "image_threshold": cal["image_threshold"],
            "pixel_threshold": cal["pixel_threshold"],
            "normal_validation_scores": cal["normal_validation_scores"],
        },
        "score_distribution": {
            "normal": {"mean": float(test.scores[~labels].mean()), "std": float(test.scores[~labels].std()),
                       "values": test.scores[~labels].round(6).tolist()},
            "anomalous": {"mean": float(test.scores[labels].mean()), "std": float(test.scores[labels].std()),
                          "values": test.scores[labels].round(6).tolist()},
        },
        "throughput": {"seconds_total": round(elapsed, 2),
                       "ms_per_image_incl_loading": round(1000 * elapsed / labels.size, 1)},
        "note": ("Metrics measured on the held-out VisA test split. Thresholds were calibrated on normal "
                 "validation images only. Oracle best-F1 uses test labels and is for reference only."),
    }

    out = evaluation_dir(args.category)
    write_json(out / "evaluation.json", report)

    # ---- visual examples (FN/FP first, then highest-score anomalies, lowest-score normals)
    ex_dir = out / "examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    for old in ex_dir.glob("*.png"):
        old.unlink()
    if cal:
        from backend.training.dataset import VisaDataModule, load_manifest
        from backend.app.services.preprocessing import PreprocessConfig

        dm = VisaDataModule(load_manifest(args.category), PreprocessConfig.from_dict(cfg["preprocessing"]))
        thr = cal["image_threshold"]
        pred = test.scores > thr
        order = list(np.flatnonzero(labels & ~pred)[:2]) + list(np.flatnonzero(~labels & pred)[:2])
        order += [i for i in np.argsort(-test.scores) if labels[i] and i not in order][:3]
        order += [i for i in np.argsort(test.scores) if not labels[i] and i not in order][:2]
        for n, i in enumerate(order[: args.examples]):
            kind = ("TP" if pred[i] else "FN") if labels[i] else ("FP" if pred[i] else "TN")
            title = f"{kind}  score={test.scores[i]:.4f}  thr={thr:.4f}  {test.paths[i].split('/')[-1]}"
            panel = _example_panel(dm.test_data.image_uint8(i), test.maps[i], test.masks[i], cal, title)
            cv2.imwrite(str(ex_dir / f"{n:02d}_{kind}.png"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

    # ---- markdown report
    def f(v):
        return "n/a" if v is None else f"{v:.4f}"

    lines = [
        f"# Evaluation report - {args.category}",
        "",
        f"* Model: `{cfg['model_version']}` ({cfg.get('model_name')}, runtime {scorer.runtime})",
        f"* Evaluated: {report['evaluated_at']}",
        f"* Test split: {report['dataset']['n_images']} images "
        f"({report['dataset']['n_normal']} normal / {report['dataset']['n_anomalous']} anomalous)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Image AUROC | {f(metrics['image_auroc'])} |",
        f"| Pixel AUROC | {f(metrics['pixel_auroc'])} |",
        f"| AUPRO (FPR<=0.3) | {f(metrics['aupro_0.3'])} |",
    ]
    if cal:
        cm = metrics["confusion_matrix"]
        lines += [
            f"| Precision @ calibrated threshold | {f(metrics['precision'])} |",
            f"| Recall @ calibrated threshold | {f(metrics['recall'])} |",
            f"| F1 @ calibrated threshold | {f(metrics['f1'])} |",
            f"| Pixel F1 / IoU @ pixel threshold | {f(metrics['pixel']['f1'])} / {f(metrics['pixel']['iou'])} |",
            f"| Oracle best F1 (reference only) | {f(metrics['oracle_best_f1_reference_only']['f1'])} |",
            "",
            f"Confusion matrix (positive = anomalous): TP={cm['tp']} FP={cm['fp']} TN={cm['tn']} FN={cm['fn']}",
            "",
            f"Calibrated image threshold: {cal['image_threshold']:.6f} ({cal['method']})",
        ]
    lines += ["", report["note"], ""]
    (out / "evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))
    print(f"Wrote {out / 'evaluation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
