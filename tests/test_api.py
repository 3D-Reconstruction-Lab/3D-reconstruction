"""Integration tests for the FastAPI reconstruction endpoint and auto-framing."""
import io
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app.main import app
from backend.app.services.reconstruction_service import reconstruction_service

client = TestClient(app)


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def with_framing():
    """Ensure calibrated framing stats are loaded from ml/assets/framing.json."""
    assert reconstruction_service.framing is not None
    yield


def test_upload_normalize_true_and_false(with_framing):
    img = Image.new("RGB", (260, 260), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle([30, 30, 100, 110], fill=(40, 40, 40))
    payload = _png_bytes(img)

    # normalize=true
    r_true = client.post(
        "/api/v1/reconstructions",
        files={"file": ("chair.png", payload, "image/png")},
        data={"object_category": "chair", "normalize": "true"},
    )
    assert r_true.status_code == 201
    d_true = r_true.json()
    assert d_true["normalization"]["available"] is True
    assert d_true["normalization"]["applied"] is True
    assert d_true["normalization"]["bbox"] is not None
    assert d_true["quality_report"]["chamfer_distance"] is None
    assert d_true["inference_time_sec"] > 0
    assert d_true["total_processing_time_sec"] >= d_true["inference_time_sec"]
    assert d_true["model_input_url"].endswith("/model_input.png")
    assert client.get(d_true["model_input_url"]).status_code == 200
    assert client.get(d_true["mesh"]["glb_url"]).status_code == 200

    # normalize=false
    r_false = client.post(
        "/api/v1/reconstructions",
        files={"file": ("chair.png", payload, "image/png")},
        data={"object_category": "chair", "normalize": "false"},
    )
    assert r_false.status_code == 201
    d_false = r_false.json()
    assert d_false["normalization"]["available"] is True
    assert d_false["normalization"]["applied"] is False
    assert d_false["normalization"]["reason"] == "disabled by user"
    assert d_false["model_input_url"].endswith("/model_input.png")
    assert client.get(d_false["mesh"]["glb_url"]).status_code == 200


def test_empty_background_returns_422(with_framing):
    empty_img = Image.new("RGB", (224, 224), (200, 200, 200))
    r = client.post(
        "/api/v1/reconstructions",
        files={"file": ("empty.png", _png_bytes(empty_img), "image/png")},
        data={"object_category": "chair", "normalize": "true"},
    )
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert "No object found" in detail


def test_gallery_preset_skips_normalization(with_framing):
    r = client.post(
        "/api/v1/reconstructions",
        data={"preset_id": "chair-modern", "object_category": "chair", "normalize": "true"},
    )
    assert r.status_code == 201
    data = r.json()
    assert data["normalization"]["applied"] is False
    assert data["normalization"]["reason"] == "in-distribution render"
    assert data["model_input_url"].endswith("/model_input.png")


def test_missing_framing_reports_unavailable():
    original = reconstruction_service.framing
    reconstruction_service.framing = None
    try:
        img = Image.new("RGB", (224, 224), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([60, 60, 160, 160], fill=(30, 30, 30))
        r = client.post(
            "/api/v1/reconstructions",
            files={"file": ("obj.png", _png_bytes(img), "image/png")},
            data={"object_category": "chair", "normalize": "true"},
        )
        assert r.status_code == 201
        data = r.json()
        assert data["normalization"]["available"] is False
        assert data["normalization"]["applied"] is False
    finally:
        reconstruction_service.framing = original
