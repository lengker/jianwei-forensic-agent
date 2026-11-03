"""Tests for the HTTP API."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from apps.api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["models"], "no model adapters registered"


def test_models_endpoint(client):
    response = client.get("/models")
    assert response.status_code == 200
    models = response.json()["models"]
    for expected in ("trufor", "fft", "deepfakebench", "rppg", "aasist"):
        assert expected in models


def test_root(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "endpoints" in response.json()


def test_upload_rejects_unknown_type(client):
    response = client.post(
        "/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code in (400, 415)


def test_upload_and_analyse(client, sample_image: Path):
    with sample_image.open("rb") as fh:
        response = client.post(
            "/upload",
            files={"file": (sample_image.name, fh, "image/jpeg")},
        )
    assert response.status_code == 200
    upload = response.json()
    assert upload["modality"] == "image"
    job_id = upload["job_id"]

    result = None
    for _ in range(120):
        time.sleep(0.4)
        attempt = client.get(f"/analysis/{job_id}")
        if attempt.status_code == 200:
            result = attempt.json()
            break
    assert result is not None, "analysis did not finish in time"
    assert result["status"] == "completed"
    assert result["evidence"], "no evidence produced"
    assert result["fusion"]["authenticity_score"] is not None
    assert 0.0 <= result["fusion"]["authenticity_score"] <= 1.0


def test_report_endpoints(client, sample_image: Path):
    with sample_image.open("rb") as fh:
        upload = client.post(
            "/upload", files={"file": (sample_image.name, fh, "image/jpeg")}
        ).json()
    job_id = upload["job_id"]

    for _ in range(120):
        time.sleep(0.4)
        if client.get(f"/analysis/{job_id}").status_code == 200:
            break

    report = client.get(f"/report/{job_id}")
    assert report.status_code == 200
    assert report.json()["job_id"] == job_id

    html = client.get(f"/report/{job_id}/html")
    assert html.status_code == 200
    assert "<html" in html.text.lower()


def test_unknown_job_returns_404(client):
    assert client.get("/analysis/job-doesnotexist").status_code == 404
    assert client.get("/report/job-doesnotexist").status_code == 404
