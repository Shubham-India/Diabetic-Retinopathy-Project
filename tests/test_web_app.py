"""
tests/test_web_app.py — End-to-End Tests for the NETRA-DR Web Prototype

Tests:
1. GET /: renders upload interface and demo quick-actions.
2. POST / (demo good sample): runs the full pipeline, GOOD quality passes the gate.
3. POST / (demo reject sample): runs Phase 1 only; REJECT halts downstream phases.
4. POST / (invalid file): input validation rejects non-image or corrupted files.
5. POST /api/grade: programmatic JSON API runs the full pipeline.
6. GET /api/status: returns per-model readiness and operational status.

Phase 2–4 model artifacts may not be delivered yet (see models/*/metadata.json);
these tests only assert on Phase 1 (which has a working rule-based baseline) and
on graceful "unavailable" behaviour for the not-yet-trained phases — never a crash.
"""

from __future__ import annotations

import io
from pathlib import Path
import pytest

from app.app import app

ROOT = Path(__file__).resolve().parent.parent
GOOD_SAMPLE = ROOT / "data" / "demo" / "idrid_test_090_grade0.jpg"  # the only GOOD-quality IDRiD test image
REJECT_SAMPLE = ROOT / "data" / "demo" / "idrid_test_001_grade4_lowfocus.jpg"


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_get_upload_page(client):
    """GET / renders the upload page with the bundled demo buttons."""
    res = client.get("/")
    assert res.status_code == 200
    html = res.data.decode("utf-8")
    assert "NETRA-DR" in html
    assert "Image Intake" in html
    assert "label grade 0" in html
    assert "Not a fundus image" in html


def test_post_demo_good_image(client):
    """The GOOD-quality demo image passes the gate and gets a grade and referral output."""
    res = client.post("/", data={"demo_image": "grade0"})
    assert res.status_code == 200
    html = res.data.decode("utf-8")
    assert "Quality gate passed" in html
    assert "DR Severity Grading" in html
    assert "Referral Output (quality-aware rule)" in html
    assert "Downstream Analysis Halted" not in html


def test_post_demo_reject_image(client):
    """The low-focus demo image is rejected, with focus-specific retake guidance and no grade."""
    res = client.post("/", data={"demo_image": "reject"})
    assert res.status_code == 200
    html = res.data.decode("utf-8")
    assert "Retake required" in html
    assert "out of focus" in html            # focus-specific guidance, not a generic paragraph
    assert "Downstream Analysis Halted" in html
    assert "DR Severity Grading" not in html


def test_post_demo_not_fundus_image(client):
    """The synthetic document image is rejected as not a fundus photograph."""
    res = client.post("/", data={"demo_image": "not_fundus"})
    html = res.data.decode("utf-8")
    assert "not recognised as a colour fundus photograph" in html
    assert "Downstream Analysis Halted" in html
    assert "DR Severity Grading" not in html


def test_post_file_upload_good(client):
    """Uploading the GOOD-quality fundus image as a file runs the whole pipeline."""
    with open(GOOD_SAMPLE, "rb") as f:
        file_bytes = io.BytesIO(f.read())
    res = client.post("/", data={"image": (file_bytes, "test_good.jpg")}, content_type="multipart/form-data")
    assert res.status_code == 200
    html = res.data.decode("utf-8")
    assert "Quality gate passed" in html
    assert "Uploaded image" in html


def test_post_invalid_file_rejected(client):
    """POST / with text file instead of image should fail validation."""
    fake_file = io.BytesIO(b"This is not a real image file.")
    res = client.post(
        "/",
        data={"image": (fake_file, "fake.jpg")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    html = res.data.decode("utf-8")
    assert "Invalid image file" in html


def test_api_grade_upload_runs_pipeline(client):
    """POST /api/grade with an uploaded fundus image returns grading output."""
    with open(GOOD_SAMPLE, "rb") as f:
        res = client.post("/api/grade", data={"image": (io.BytesIO(f.read()), "x.jpg")},
                          content_type="multipart/form-data")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "success"
    assert data["quality"]["label"] == "GOOD"
    assert data["grading"]["severity_class"] in range(5)
    assert data["grading"]["referral_rule"] == "quality_aware_referral_rule"
    assert data["explainability"]["cam_mode"] == "cam_fc_weighted"


def test_api_grade_upload_reject(client):
    """A rejected upload halts at Phase 1 and receives no grade or referral output."""
    with open(REJECT_SAMPLE, "rb") as f:
        res = client.post("/api/grade", data={"image": (io.BytesIO(f.read()), "x.jpg")},
                          content_type="multipart/form-data")
    data = res.get_json()
    assert res.status_code == 200
    assert data["quality"]["label"] == "REJECT"
    assert data["stopped_at_phase1"] is True
    assert data["grading"]["severity_class"] is None
    assert data["grading"]["referable_decision"] is None
    assert data["quality"]["retake_guidance"]


@pytest.mark.parametrize("payload", [
    {"image_path": str(GOOD_SAMPLE)},              # a real image on the server
    {"image_path": "/etc/passwd"},                 # an arbitrary server file
    {"image_path": "C:\\Windows\\win.ini"},
])
def test_api_grade_rejects_server_paths(client, payload):
    """v1.0 security fix: the API must never open a file path supplied by the client."""
    res = client.post("/api/grade", json=payload)
    assert res.status_code == 400
    data = res.get_json()
    assert data["status"] == "error"
    assert "not accepted" in data["error"]
    assert "passwd" not in data["error"] and "win.ini" not in data["error"]


def test_api_grade_corrupted_upload_does_not_leak_paths(client):
    res = client.post("/api/grade", data={"image": (io.BytesIO(b"not an image"), "bad.png")},
                      content_type="multipart/form-data")
    assert res.status_code == 400
    err = res.get_json()["error"]
    assert "/tmp" not in err and "Temp" not in err and "tmp" not in err.lower()


def test_api_grade_missing_file_field(client):
    res = client.post("/api/grade", data={}, content_type="multipart/form-data")
    assert res.status_code == 400


def test_api_status_endpoint(client):
    """GET /api/status returns operational status and per-model readiness."""
    res = client.get("/api/status")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "operational"
    assert "startup_report" in data
    assert "items" in data["startup_report"]
