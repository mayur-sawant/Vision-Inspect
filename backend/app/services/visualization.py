"""Rendering of heatmaps, overlays and region boxes (in memory only)."""

from __future__ import annotations

import base64

import cv2
import numpy as np
from PIL import Image

from backend.app.services.anomaly_map import Region

COLORMAP = cv2.COLORMAP_TURBO


def fit_within(image: Image.Image, max_side: int) -> Image.Image:
    """Downscale (never upscale) so the longest side is <= max_side."""
    w, h = image.size
    scale = min(1.0, max_side / max(w, h))
    if scale >= 1.0:
        return image
    return image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)


def heatmap_rgb(scaled_map: np.ndarray) -> np.ndarray:
    """[0,1] float map -> RGB uint8 colour heatmap of the same size."""
    if scaled_map.ndim != 2:
        raise ValueError("scaled_map must be 2-D")
    u8 = np.clip(scaled_map * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, COLORMAP)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def overlay_rgb(original: np.ndarray, heatmap: np.ndarray, scaled_map: np.ndarray, alpha: float) -> np.ndarray:
    """Blend the heatmap over the original.

    The blend weight is modulated per pixel by anomaly intensity so normal
    areas keep their original appearance and anomalous areas light up.
    """
    if original.shape != heatmap.shape:
        raise ValueError(f"Shape mismatch: original {original.shape} vs heatmap {heatmap.shape}")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    weight = (alpha * (0.25 + 0.75 * np.clip(scaled_map, 0, 1)))[..., None]
    out = original.astype(np.float32) * (1 - weight) + heatmap.astype(np.float32) * weight
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_regions(image: np.ndarray, regions: list[Region], color=(255, 64, 64)) -> np.ndarray:
    """Draw labelled bounding boxes (coordinates in the image's own pixels)."""
    out = image.copy()
    thickness = max(2, round(max(out.shape[:2]) / 400))
    for r in regions:
        cv2.rectangle(out, (r.x, r.y), (r.x + r.width - 1, r.y + r.height - 1), color, thickness)
        label = f"R{r.id}"
        scale = max(0.4, max(out.shape[:2]) / 1400)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        ty = max(r.y - 4, th + 4)
        cv2.rectangle(out, (r.x, ty - th - 4), (r.x + tw + 6, ty + 2), color, -1)
        cv2.putText(out, label, (r.x + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def encode_image(rgb: np.ndarray, fmt: str = "jpeg", quality: int = 88) -> bytes:
    """Encode an RGB uint8 array to JPEG/PNG bytes."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if fmt == "png":
        ok, buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    else:
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"Failed to encode image as {fmt}")
    return buf.tobytes()


def to_data_url(data: bytes, mime: str = "image/jpeg") -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
