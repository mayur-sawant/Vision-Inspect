"""Evaluation metrics and threshold calibration (NumPy/OpenCV only).

Implemented from first principles so the math is transparent and testable:

* AUROC via the Mann-Whitney U statistic with tie-averaged ranks.
* AUPRO (per-region overlap, integrated up to FPR = 0.3), the standard
  localisation metric from the MVTec AD benchmark.
* Precision / recall / F1 / confusion matrix at a fixed (calibrated) threshold.
"""

from __future__ import annotations

import cv2
import numpy as np


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """1-based ranks with ties replaced by their average rank."""
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    # Boundaries of tie groups.
    change = np.concatenate(([True], sorted_vals[1:] != sorted_vals[:-1], [True]))
    idx = np.flatnonzero(change)
    counts = np.diff(idx)
    avg = idx[:-1] + (counts + 1) / 2.0  # average 1-based rank of each tie group
    ranks_sorted = np.repeat(avg, counts)
    ranks = np.empty_like(ranks_sorted)
    ranks[order] = ranks_sorted
    return ranks


def auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    labels = np.asarray(labels).astype(bool).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    n_pos = int(labels.sum())
    n_neg = labels.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _average_ranks(scores)
    u = ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def binary_metrics(labels: np.ndarray, preds: np.ndarray) -> dict:
    labels = np.asarray(labels).astype(bool).ravel()
    preds = np.asarray(preds).astype(bool).ravel()
    tp = int(np.sum(labels & preds))
    tn = int(np.sum(~labels & ~preds))
    fp = int(np.sum(~labels & preds))
    fn = int(np.sum(labels & ~preds))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": (tp + tn) / labels.size if labels.size else 0.0,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def best_f1(labels: np.ndarray, scores: np.ndarray) -> dict:
    """Oracle F1 over all thresholds - for reference only, never used for deployment."""
    labels = np.asarray(labels).astype(bool)
    best = {"f1": 0.0, "threshold": None}
    for t in np.unique(scores):
        m = binary_metrics(labels, scores >= t)
        if m["f1"] > best["f1"]:
            best = {"f1": m["f1"], "threshold": float(t), "precision": m["precision"], "recall": m["recall"]}
    return best


def aupro(masks: np.ndarray, maps: np.ndarray, fpr_limit: float = 0.3, num_thresholds: int = 200) -> float | None:
    """Area under the per-region-overlap curve up to ``fpr_limit``, normalised to [0, 1]."""
    masks = np.asarray(masks).astype(bool)
    maps = np.asarray(maps, dtype=np.float32)
    region_scores: list[np.ndarray] = []
    for m, amap in zip(masks, maps, strict=True):
        if not m.any():
            continue
        n, labels = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)
        for label in range(1, n):
            region_scores.append(amap[labels == label])
    if not region_scores:
        return None
    neg = maps[~masks]
    if neg.size == 0:
        return None
    # Thresholds chosen so the FPR sweeps [0, fpr_limit] evenly.
    thresholds = np.quantile(neg, np.linspace(1.0 - fpr_limit, 1.0, num_thresholds))
    neg_sorted = np.sort(neg)
    fprs, pros = [], []
    for t in thresholds:
        fpr = 1.0 - np.searchsorted(neg_sorted, t, side="right") / neg_sorted.size
        pro = float(np.mean([np.mean(r > t) for r in region_scores]))
        fprs.append(fpr)
        pros.append(pro)
    fprs = np.asarray(fprs)
    pros = np.asarray(pros)
    order = np.argsort(fprs)
    fprs, pros = fprs[order], pros[order]
    # Clip/extend the curve to exactly [0, fpr_limit].
    keep = fprs <= fpr_limit
    fprs, pros = fprs[keep], pros[keep]
    if fprs.size == 0:
        return None
    fprs = np.concatenate(([0.0], fprs, [fpr_limit]))
    pros = np.concatenate(([pros[0]], pros, [pros[-1]]))
    return float(np.trapezoid(pros, fprs) / fpr_limit)


def calibrate_thresholds(normal_scores: np.ndarray, normal_maps: np.ndarray,
                         image_quantile: float = 0.99, pixel_quantile: float = 0.999) -> dict:
    """Thresholds from NORMAL validation data only (no anomalies, no test data).

    * image_threshold = ``image_quantile`` of normal image scores, i.e. the
      expected false-positive rate on normal parts is about 1 - quantile.
    * pixel_threshold = ``pixel_quantile`` of all normal anomaly-map pixels.
    * display_range is centred on pixel_threshold, so the heatmap's colour
      midpoint marks the calibrated pixel decision boundary.
    """
    scores = np.asarray(normal_scores, dtype=np.float64).ravel()
    pixels = np.asarray(normal_maps, dtype=np.float32).ravel()
    if scores.size < 5:
        raise ValueError("Need at least 5 normal validation images to calibrate")
    image_t = float(np.quantile(scores, image_quantile))
    pixel_t = float(np.quantile(pixels, pixel_quantile))
    low = float(np.median(pixels))
    if pixel_t <= low:
        low = pixel_t - 1e-6
    high = 2 * pixel_t - low
    hist, edges = np.histogram(scores, bins=20)
    return {
        "image_threshold": image_t,
        "pixel_threshold": pixel_t,
        "display_range": [low, high],
        "image_quantile": image_quantile,
        "pixel_quantile": pixel_quantile,
        "normal_validation_scores": {
            "n": int(scores.size),
            "min": float(scores.min()),
            "max": float(scores.max()),
            "mean": float(scores.mean()),
            "std": float(scores.std()),
            "p50": float(np.quantile(scores, 0.5)),
            "p95": float(np.quantile(scores, 0.95)),
            "p99": float(np.quantile(scores, 0.99)),
            "histogram": {"counts": hist.tolist(), "bin_edges": edges.tolist()},
        },
        "normal_validation_pixels": {
            "median": low,
            "p99": float(np.quantile(pixels, 0.99)),
            "p999": float(np.quantile(pixels, 0.999)),
            "max": float(pixels.max()),
        },
    }
