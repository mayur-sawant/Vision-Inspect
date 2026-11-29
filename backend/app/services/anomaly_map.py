"""Anomaly-map post-processing: scaling, region extraction, extent estimate.

All thresholds used here come from the calibration file, which is computed
on *normal validation images only* (see backend/training/calibrate.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Region:
    id: int
    x: int
    y: int
    width: int
    height: int
    area_px: int
    area_pct: float  # percentage of the full image area
    mean_score: float
    max_score: float

    def bbox_normalized(self, image_w: int, image_h: int) -> dict[str, float]:
        return {
            "x": self.x / image_w,
            "y": self.y / image_h,
            "width": self.width / image_w,
            "height": self.height / image_h,
        }


@dataclass(frozen=True)
class AnomalyExtent:
    level: str  # "none" | "low" | "medium" | "high"
    affected_area_pct: float
    score_ratio: float
    region_count: int
    rationale: str


def resize_map(anomaly_map: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    """Bilinearly resize a 2-D float map to (width, height)."""
    amap = np.asarray(anomaly_map, dtype=np.float32)
    amap = np.squeeze(amap)
    if amap.ndim != 2:
        raise ValueError(f"Anomaly map must be 2-D after squeezing, got shape {anomaly_map.shape}")
    return cv2.resize(amap, size_wh, interpolation=cv2.INTER_LINEAR)


def scale_for_display(anomaly_map: np.ndarray, low: float, high: float) -> np.ndarray:
    """Map raw anomaly values to [0, 1] using a *fixed, calibrated* range.

    A fixed range (rather than per-image min-max) keeps colours comparable
    across images: a normal image stays cool instead of being stretched to
    full red.
    """
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        raise ValueError(f"Invalid display range ({low}, {high})")
    return np.clip((anomaly_map - low) / (high - low), 0.0, 1.0).astype(np.float32)


def extract_regions(
    anomaly_map: np.ndarray,
    threshold: float,
    *,
    min_area_px: int = 16,
    min_area_fraction: float = 0.0002,
    max_regions: int = 20,
) -> tuple[list[Region], np.ndarray]:
    """Threshold the map and return connected components as regions.

    Returns (regions sorted by max score desc, binary mask uint8 {0,1}).
    """
    h, w = anomaly_map.shape
    mask = (anomaly_map > threshold).astype(np.uint8)
    if not mask.any():
        return [], mask

    # Morphological opening removes isolated 1-2 px noise. A rect kernel keeps
    # region corners intact (OpenCV's 3x3 "ellipse" is a cross and erodes them).
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(min_area_px, int(min_area_fraction * h * w))
    regions: list[Region] = []
    kept = np.zeros_like(mask)
    for label in range(1, n):  # label 0 is background
        x, y, bw, bh, area = (int(v) for v in stats[label])
        if area < min_area:
            continue
        component = labels == label
        kept[component] = 1
        values = anomaly_map[component]
        regions.append(
            Region(
                id=0,
                x=x,
                y=y,
                width=bw,
                height=bh,
                area_px=area,
                area_pct=100.0 * area / (h * w),
                mean_score=float(values.mean()),
                max_score=float(values.max()),
            )
        )
    regions.sort(key=lambda r: r.max_score, reverse=True)
    regions = [
        Region(i + 1, r.x, r.y, r.width, r.height, r.area_px, r.area_pct, r.mean_score, r.max_score)
        for i, r in enumerate(regions[:max_regions])
    ]
    return regions, kept


def scale_region(region: Region, sx: float, sy: float, total_area_pct: float | None = None) -> Region:
    """Rescale a region's pixel geometry (e.g. display size -> original size)."""
    return Region(
        id=region.id,
        x=int(round(region.x * sx)),
        y=int(round(region.y * sy)),
        width=max(1, int(round(region.width * sx))),
        height=max(1, int(round(region.height * sy))),
        area_px=int(round(region.area_px * sx * sy)),
        area_pct=region.area_pct if total_area_pct is None else total_area_pct,
        mean_score=region.mean_score,
        max_score=region.max_score,
    )


# Documented extent rules. These are heuristics on calibrated quantities,
# NOT an engineering assessment of physical damage.
EXTENT_RULES = {
    "high": {"score_ratio": 2.0, "area_pct": 5.0},
    "medium": {"score_ratio": 1.4, "area_pct": 1.0},
}


def estimate_extent(
    is_anomalous: bool, score_ratio: float, affected_area_pct: float, region_count: int
) -> AnomalyExtent:
    """Visual anomaly extent from calibrated score ratio and affected area.

    score_ratio = anomaly_score / image_threshold (1.0 = decision boundary).
    """
    if not is_anomalous:
        return AnomalyExtent("none", affected_area_pct, score_ratio, region_count,
                             "Score is below the calibrated decision threshold.")
    high, med = EXTENT_RULES["high"], EXTENT_RULES["medium"]
    if score_ratio >= high["score_ratio"] or affected_area_pct >= high["area_pct"]:
        level = "high"
    elif score_ratio >= med["score_ratio"] or affected_area_pct >= med["area_pct"]:
        level = "medium"
    else:
        level = "low"
    rationale = (
        f"Score is {score_ratio:.2f}x the calibrated threshold and "
        f"{affected_area_pct:.2f}% of the image exceeds the pixel threshold."
    )
    return AnomalyExtent(level, affected_area_pct, score_ratio, region_count, rationale)
