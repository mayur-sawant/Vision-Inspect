from __future__ import annotations


def test_root(client):
    body = client.get("/").json()
    assert body["name"] == "VisionInspect API"
    assert "version" in body


def test_health_ready(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_ready"] is True
    assert body["ready_categories"] == ["capsules"]


def test_health_not_ready_without_artifacts(empty_client):
    r = empty_client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "degraded"
    assert body["model_ready"] is False
    assert body["artifact_source"] == "missing"


def test_openapi_docs_available(client):
    assert client.get("/docs").status_code == 200
    assert "/api/v1/inspections" in client.get("/openapi.json").json()["paths"]
