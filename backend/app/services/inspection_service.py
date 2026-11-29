"""Orchestrates one inspection: validate -> infer -> post-process -> render -> store."""

from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime

import numpy as np

from backend.app.core.config import Settings
from backend.app.repositories.result_store import InspectionRecord, ResultStore
from backend.app.schemas.inspection import (
    AnomalyExtentOut,
    AnomalyRegion,
    BoundingBox,
    Decision,
    ImageInfo,
    InspectionResponse,
    ModelInfo,
    ProcessingTime,
    VisualizationLinks,
    Visualizations,
)
from backend.app.services import visualization as viz
from backend.app.services.anomaly_map import (
    estimate_extent,
    extract_regions,
    resize_map,
    scale_for_display,
    scale_region,
)
from backend.app.services.inference import InferenceEngine
from backend.app.services.preprocessing import ImageLimits, decode_image_bytes

API_PREFIX = "/api/v1"


class InspectionService:
    def __init__(self, engine: InferenceEngine, store: ResultStore, settings: Settings) -> None:
        self.engine = engine
        self.store = store
        self.settings = settings
        self.limits = ImageLimits(
            max_bytes=settings.max_upload_bytes,
            max_pixels=settings.max_image_pixels,
            min_side=settings.min_image_side,
            max_side=settings.max_image_side,
        )

    def inspect(self, data: bytes, category: str, include_images: bool = True) -> InspectionResponse:
        t_start = time.perf_counter()
        # Fail fast on unknown/unready categories before decoding the image.
        bundle = self.engine.get_bundle(category)
        decoded = decode_image_bytes(data, self.limits)
        t_decoded = time.perf_counter()

        raw = self.engine.predict(decoded.image, category)
        t_post = time.perf_counter()

        calib = bundle.calibration
        display = viz.fit_within(decoded.image, self.settings.display_max_side)
        dw, dh = display.size
        ow, oh = decoded.original_size
        amap = resize_map(raw.anomaly_map, (dw, dh))
        scaled = scale_for_display(amap, calib.display_low, calib.display_high)

        if raw.is_anomalous:
            regions_disp, mask = extract_regions(amap, calib.pixel_threshold)
            affected_pct = 100.0 * float(mask.sum()) / mask.size
        else:
            regions_disp, affected_pct = [], 0.0
        extent = estimate_extent(raw.is_anomalous, raw.score_ratio, affected_pct, len(regions_disp))

        original_rgb = np.asarray(display, dtype=np.uint8)
        heat = viz.heatmap_rgb(scaled)
        # Boxes are not baked in: clients toggle them; the PDF report draws them itself.
        overlay = viz.overlay_rgb(original_rgb, heat, scaled, self.settings.overlay_alpha)
        images = {
            "original": (viz.encode_image(original_rgb), "image/jpeg"),
            "heatmap": (viz.encode_image(heat), "image/jpeg"),
            "overlay": (viz.encode_image(overlay), "image/jpeg"),
        }

        sx, sy = ow / dw, oh / dh
        regions = []
        for r in regions_disp:
            ro = scale_region(r, sx, sy)
            regions.append(AnomalyRegion(
                id=r.id,
                bbox=BoundingBox(x=ro.x, y=ro.y, width=ro.width, height=ro.height),
                bbox_normalized=BoundingBox(**r.bbox_normalized(dw, dh)),
                area_px=ro.area_px,
                area_pct=round(r.area_pct, 4),
                mean_score=r.mean_score,
                max_score=r.max_score,
            ))
        t_end = time.perf_counter()

        inspection_id = uuid.uuid4().hex
        base = f"{API_PREFIX}/inspections/{inspection_id}"
        result = InspectionResponse(
            inspection_id=inspection_id,
            created_at=datetime.now(UTC),
            category=category,
            prediction="anomalous" if raw.is_anomalous else "normal",
            is_anomalous=raw.is_anomalous,
            anomaly_score=raw.anomaly_score,
            score_ratio=raw.score_ratio,
            decision=Decision(threshold=calib.image_threshold, pixel_threshold=calib.pixel_threshold,
                              method=calib.method),
            anomaly_extent=AnomalyExtentOut(
                level=extent.level,
                affected_area_pct=round(extent.affected_area_pct, 4),
                region_count=extent.region_count,
                rationale=extent.rationale,
            ),
            regions=regions,
            processing_time=ProcessingTime(
                total_ms=round((t_end - t_start) * 1000, 2),
                decode_ms=round((t_decoded - t_start) * 1000, 2),
                preprocess_ms=round(raw.preprocess_ms, 2),
                inference_ms=round(raw.inference_ms, 2),
                postprocess_ms=round((t_end - t_post) * 1000, 2),
            ),
            image=ImageInfo(width=ow, height=oh, format=decoded.format, exif_transposed=decoded.exif_transposed),
            model=ModelInfo(
                name=bundle.model_config.get("model_name", "EfficientAD"),
                version=bundle.model_version,
                category=category,
                runtime=bundle.runtime,
                input_size=list(bundle.preprocess_config.image_size),
                calibration_method=calib.method,
            ),
            explanation=build_explanation(raw.is_anomalous, raw.anomaly_score, calib.image_threshold,
                                          raw.score_ratio, regions, extent.affected_area_pct, category),
            links=VisualizationLinks(
                original=f"{base}/visualization?kind=original",
                heatmap=f"{base}/visualization?kind=heatmap",
                overlay=f"{base}/visualization?kind=overlay",
                report=f"{base}/report",
            ),
        )
        self.store.put(InspectionRecord(result=result, images=images))
        if include_images:
            result = result.model_copy(update={"visualizations": Visualizations(
                **{k: viz.to_data_url(b, mime) for k, (b, mime) in images.items()}
            )})
        return result


def build_explanation(is_anomalous: bool, score: float, threshold: float, ratio: float,
                      regions: list[AnomalyRegion], area_pct: float, category: str) -> str:
    """Deterministic, factual explanation derived only from the computed result."""
    head = (f"The anomaly score is {score:.4f} against a calibrated threshold of {threshold:.4f} "
            f"({ratio:.2f}x the threshold).")
    if not is_anomalous:
        return (f"{head} The image's appearance is consistent with the normal '{category}' images the model "
                "learned during training, so it is classified as normal. Warm heatmap areas, if any, stay "
                "below the calibrated pixel threshold.")
    if regions:
        top = regions[0]
        where = (f" The strongest region (R{top.id}) spans {top.bbox.width:.0f}x{top.bbox.height:.0f}px at "
                 f"({top.bbox.x:.0f}, {top.bbox.y:.0f}).")
        regs = f"{len(regions)} region(s) covering {area_pct:.2f}% of the image exceed the pixel threshold."
    else:
        where = ""
        regs = "No compact region exceeds the pixel threshold; the deviation is diffuse."
    return (f"{head} The image deviates from the learned normal appearance and is flagged as anomalous. "
            f"{regs}{where} This indicates a visual deviation only; the model does not identify the "
            "specific defect type (e.g. crack or scratch).")
