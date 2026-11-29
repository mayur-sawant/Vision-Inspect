from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from backend.app.services.anomaly_map import (
    estimate_extent,
    extract_regions,
    resize_map,
    scale_for_display,
    scale_region,
)
from backend.app.services.visualization import (
    draw_regions,
    encode_image,
    fit_within,
    heatmap_rgb,
    overlay_rgb,
    to_data_url,
)


def two_blob_map() -> np.ndarray:
    amap = np.zeros((100, 200), dtype=np.float32)
    amap[10:30, 20:50] = 1.0  # 20x30 = 600 px
    amap[60:90, 150:160] = 0.8  # 30x10 = 300 px
    return amap


def test_heatmap_generation():
    heat = heatmap_rgb(np.linspace(0, 1, 100 * 50, dtype=np.float32).reshape(50, 100))
    assert heat.shape == (50, 100, 3) and heat.dtype == np.uint8
    # TURBO: low values are dark/blue, high values reddish.
    assert heat[0, 0, 2] > heat[0, 0, 0]
    assert heat[-1, -1, 0] > heat[-1, -1, 2]


def test_overlay_generation_and_alpha():
    orig = np.full((40, 60, 3), 100, np.uint8)
    scaled = np.ones((40, 60), np.float32)
    heat = heatmap_rgb(scaled)
    assert np.array_equal(overlay_rgb(orig, heat, scaled, 0.0), orig)
    blended = overlay_rgb(orig, heat, scaled, 1.0)
    assert np.array_equal(blended, heat)
    with pytest.raises(ValueError):
        overlay_rgb(orig, heat, scaled, 1.5)
    with pytest.raises(ValueError):
        overlay_rgb(orig, heat[:10], scaled, 0.5)


def test_connected_components_and_bboxes():
    regions, mask = extract_regions(two_blob_map(), 0.5, min_area_px=10, min_area_fraction=0)
    assert len(regions) == 2
    first, second = regions
    assert (first.id, first.x, first.y, first.width, first.height) == (1, 20, 10, 30, 20)
    assert first.area_px == 600
    assert first.area_pct == pytest.approx(3.0)
    assert (second.x, second.y, second.width, second.height) == (150, 60, 10, 30)
    assert first.max_score >= second.max_score
    assert mask.sum() == 900


def test_no_regions_below_threshold():
    regions, mask = extract_regions(two_blob_map(), 1.5)
    assert regions == [] and mask.sum() == 0


def test_small_regions_are_filtered():
    amap = np.zeros((100, 100), np.float32)
    amap[5:7, 5:7] = 1  # removed by morphology / min area
    amap[50:70, 50:70] = 1
    regions, _ = extract_regions(amap, 0.5, min_area_px=16)
    assert len(regions) == 1


def test_bbox_normalized_and_scaling():
    r = extract_regions(two_blob_map(), 0.5, min_area_fraction=0)[0][0]
    n = r.bbox_normalized(200, 100)
    assert n == {"x": 0.1, "y": 0.1, "width": 0.15, "height": 0.2}
    s = scale_region(r, 2.0, 2.0)
    assert (s.x, s.y, s.width, s.height, s.area_px) == (40, 20, 60, 40, 2400)


def test_resize_and_display_scaling():
    amap = resize_map(np.zeros((1, 1, 16, 16), np.float32), (64, 32))
    assert amap.shape == (32, 64)
    scaled = scale_for_display(np.array([[0.0, 0.5, 2.0]], np.float32), 0.0, 1.0)
    assert scaled.tolist() == [[0.0, 0.5, 1.0]]
    with pytest.raises(ValueError):
        scale_for_display(amap, 1.0, 1.0)


@pytest.mark.parametrize(("anomalous", "ratio", "area", "level"), [
    (False, 0.5, 0.0, "none"),
    (True, 1.1, 0.2, "low"),
    (True, 1.5, 0.2, "medium"),
    (True, 1.1, 2.0, "medium"),
    (True, 2.5, 0.1, "high"),
    (True, 1.1, 6.0, "high"),
])
def test_extent_levels(anomalous, ratio, area, level):
    assert estimate_extent(anomalous, ratio, area, 1).level == level


def test_draw_encode_and_fit():
    img = np.zeros((100, 200, 3), np.uint8)
    regions, _ = extract_regions(two_blob_map(), 0.5, min_area_fraction=0)
    drawn = draw_regions(img, regions)
    assert drawn.shape == img.shape and drawn.sum() > 0 and img.sum() == 0
    jpg, png = encode_image(drawn), encode_image(drawn, "png")
    assert jpg[:3] == b"\xff\xd8\xff" and png[:4] == b"\x89PNG"
    assert to_data_url(jpg).startswith("data:image/jpeg;base64,")
    assert fit_within(Image.new("RGB", (2000, 1000)), 1024).size == (1024, 512)
    assert fit_within(Image.new("RGB", (300, 200)), 1024).size == (300, 200)
