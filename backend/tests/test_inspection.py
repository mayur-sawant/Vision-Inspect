"""API tests. Inference uses the tiny fixture ONNX graph (mocked model), never real accuracy."""

from __future__ import annotations

import base64

from PIL import Image

from backend.tests.fixtures import encode, synthetic_capsule

URL = "/api/v1/inspections"


def _post(client, data: bytes, category: str = "capsules", name: str = "x.png", ctype: str = "image/png"):
    return client.post(URL, files={"image": (name, data, ctype)}, data={"category": category})


def test_categories(client):
    cats = client.get("/api/v1/categories").json()["categories"]
    assert cats == [{"id": "capsules", "name": "Capsules", "ready": True,
                     "model_version": "test-fixture-v0", "status": "operational"}]


def test_inspection_normal(client):
    r = _post(client, encode(synthetic_capsule(), "PNG"))
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["prediction"] == "normal"
    assert body["is_anomalous"] is False
    assert body["regions"] == []
    assert body["anomaly_extent"]["level"] == "none"
    assert body["image"] == {"width": 320, "height": 200, "format": "PNG", "exif_transposed": False}
    for kind in ("original", "heatmap", "overlay"):
        url = body["visualizations"][kind]
        assert url.startswith("data:image/jpeg;base64,")
        assert base64.b64decode(url.split(",", 1)[1])[:3] == b"\xff\xd8\xff"


def test_inspection_anomalous_with_regions(client):
    r = _post(client, encode(synthetic_capsule(defect=True), "JPEG", quality=95), name="a.jpg",
              ctype="image/jpeg")
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["prediction"] == "anomalous"
    assert body["score_ratio"] > 1
    assert body["anomaly_extent"]["level"] in {"low", "medium", "high"}
    assert len(body["regions"]) >= 1
    box = body["regions"][0]["bbox"]
    # Defect square is at x=160..200, y=66..99 in the 320x200 original.
    assert 140 <= box["x"] <= 175 and 50 <= box["y"] <= 80
    assert "does not identify the specific defect type" in body["explanation"]


def test_content_type_is_not_trusted(client):
    # PNG bytes labelled as JPEG with a misleading filename still decode correctly.
    r = _post(client, encode(synthetic_capsule(), "PNG"), name="evil.exe", ctype="image/jpeg")
    assert r.status_code == 201
    r = _post(client, b"MZ\x90\x00 not an image", name="photo.jpg", ctype="image/jpeg")
    assert r.status_code == 415
    assert r.json()["error"] == "unsupported_media_type"


def test_invalid_upload_corrupt(client):
    data = encode(synthetic_capsule(), "JPEG")
    assert _post(client, data[:200], ctype="image/jpeg").status_code == 422


def test_missing_file_field(client):
    r = client.post(URL, data={"category": "capsules"})
    assert r.status_code == 422
    assert r.json()["error"] == "validation_error"


def test_unsupported_category(client):
    r = _post(client, encode(synthetic_capsule(), "PNG"), category="pcb1")
    assert r.status_code == 404
    assert r.json()["error"] == "unsupported_category"


def test_malformed_category_rejected(client):
    assert _post(client, encode(synthetic_capsule(), "PNG"), category="../etc").status_code == 422


def test_oversized_upload(client):
    big = Image.effect_noise((1600, 1600), 100).convert("RGB")  # incompressible -> >2 MB PNG
    r = _post(client, encode(big, "PNG"))
    assert r.status_code == 413


def test_oversized_chunked_upload_without_content_length(client):
    """A streamed body with no Content-Length must still be cut off at the limit."""
    chunks = (b"x" * (512 * 1024) for _ in range(8))  # 4 MB > 2 MB test limit
    r = client.post(URL, content=chunks, headers={"Content-Type": "multipart/form-data; boundary=zzz"})
    assert r.status_code == 413
    assert r.json()["error"] == "payload_too_large"


def test_payload_too_large_keeps_cors_headers(client):
    big = Image.effect_noise((1600, 1600), 100).convert("RGB")
    r = client.post(URL, files={"image": ("x.png", encode(big, "PNG"), "image/png")},
                    data={"category": "capsules"}, headers={"Origin": "http://localhost:5173"})
    assert r.status_code == 413
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_model_not_ready(empty_client):
    r = _post(empty_client, encode(synthetic_capsule(), "PNG"))
    assert r.status_code == 503
    assert r.json()["error"] == "model_not_ready"


def test_result_retrieval_visualization_and_report(client):
    created = _post(client, encode(synthetic_capsule(defect=True), "PNG")).json()
    iid = created["inspection_id"]

    got = client.get(f"{URL}/{iid}")
    assert got.status_code == 200
    assert got.json()["anomaly_score"] == created["anomaly_score"]
    assert got.json()["visualizations"] is None  # images served via dedicated endpoint

    for kind in ("original", "heatmap", "overlay"):
        img = client.get(f"{URL}/{iid}/visualization", params={"kind": kind})
        assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    assert client.get(f"{URL}/{iid}/visualization", params={"kind": "xray"}).status_code == 422

    pdf = client.get(f"{URL}/{iid}/report")
    assert pdf.status_code == 200
    assert pdf.headers["content-type"] == "application/pdf"
    assert pdf.content[:5] == b"%PDF-"
    assert "attachment" in pdf.headers["content-disposition"]


def test_missing_inspection_id(client):
    for suffix in ("", "/report", "/visualization"):
        r = client.get(f"{URL}/doesnotexist{suffix}")
        assert r.status_code == 404
        assert r.json()["error"] == "inspection_not_found"


def test_cache_is_bounded(client):
    ids = [_post(client, encode(synthetic_capsule(seed=i), "PNG")).json()["inspection_id"] for i in range(7)]
    assert client.get(f"{URL}/{ids[0]}").status_code == 404  # evicted (cache size 5)
    assert client.get(f"{URL}/{ids[-1]}").status_code == 200


def test_cors_headers(client):
    r = client.options(URL, headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"
    r = client.options(URL, headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in r.headers


def test_metrics_evaluated(client):
    body = client.get("/api/v1/metrics", params={"category": "capsules"}).json()
    assert body["status"] == "evaluated"
    assert body["metrics"] == {"image_auroc": 0.5}


def test_metrics_not_evaluated(tmp_path):
    from fastapi.testclient import TestClient

    from backend.app.core.config import Settings
    from backend.app.main import create_app
    from backend.tests.fixtures import build_test_artifacts

    root = build_test_artifacts(tmp_path / "a")
    with TestClient(create_app(Settings(model_local_path=root, _env_file=None))) as c:
        assert c.get("/api/v1/metrics").json()["status"] == "not_evaluated"
        assert c.get("/api/v1/metrics", params={"category": "zzz"}).status_code == 404
