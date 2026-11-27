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
    assert data["quality_report"]["confidence_level"] is None
    assert data["quality_report"]["benchmark_val_cd"] is None
    assert data["model_input_url"].endswith("/model_input.png")


def test_preset_with_dat_computes_exact_chamfer(tmp_path, monkeypatch):
    import pickle
    import shutil
    import numpy as np
    from backend.app.core.config import settings
    from ml.datasets.shapenet_dataset import load_dat
    from ml.evaluate_samples import train_py_chamfer_distance
    from ml.inference import MESH_POS

    presets_dir = tmp_path / "presets"
    presets_dir.mkdir()
    shutil.copy2("backend/static/presets/airplane-jet.png", presets_dir / "airplane-jet.png")

    rng = np.random.default_rng(0)
    xyz = rng.uniform(-0.2, 0.2, size=(1000, 3)).astype(np.float32)
    xyz[:, 2] -= 0.8
    nrm = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (1000, 1))
    with (presets_dir / "airplane-jet.dat").open("wb") as f:
        pickle.dump(np.concatenate([xyz, nrm], axis=1), f, protocol=4)

    monkeypatch.setattr(settings, "PRESETS_DIR", presets_dir)
    r = client.post(
        "/api/v1/reconstructions",
        data={"preset_id": "airplane-jet", "object_category": "airplane", "normalize": "true"},
    )
    assert r.status_code == 201
    data = r.json()
    api_cd = data["quality_report"]["chamfer_distance"]
    assert api_cd is not None

    # Compare directly against evaluate_samples.train_py_chamfer_distance
    from PIL import Image
    from backend.app.services.reconstruction_service import reconstruction_service
    raw_verts, _ = reconstruction_service.predictor.predict(Image.open(presets_dir / "airplane-jet.png"))
    gt_points = load_dat(presets_dir / "airplane-jet.dat")[:, :3] - np.asarray(MESH_POS, dtype=np.float32)
    expected_cd = round(train_py_chamfer_distance(raw_verts, gt_points), 6)
    assert api_cd == pytest.approx(expected_cd, abs=1e-6)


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


def test_predict_stages_topology_and_consistency(with_framing):
    import numpy as np

    img = Image.open("backend/static/presets/airplane-jet.png").convert("RGB")
    stages = reconstruction_service.predictor.predict_stages(img)
    assert len(stages) == 3

    expected = [(156, 308), (618, 1232), (2466, 4928)]
    for (verts, faces), (exp_v, exp_f) in zip(stages, expected):
        assert verts.shape == (exp_v, 3)
        assert faces.shape == (exp_f, 3)
        assert np.all(np.isfinite(verts))
        assert faces.min() >= 0
        assert faces.max() < exp_v

    v3_compat, f3_compat = reconstruction_service.predictor.predict(img)
    assert np.allclose(v3_compat, stages[2][0])
    assert np.array_equal(f3_compat, stages[2][1])


def test_api_progressive_stage_meshes_and_stage3_compat(with_framing):
    r = client.post(
        "/api/v1/reconstructions",
        data={"preset_id": "airplane-jet", "object_category": "airplane", "normalize": "true"},
    )
    assert r.status_code == 201
    data = r.json()

    stage_meshes = data["stage_meshes"]
    assert stage_meshes is not None
    assert len(stage_meshes) == 3

    expected = [(1, 156, 308), (2, 618, 1232), (3, 2466, 4928)]
    for item, (exp_stage, exp_v, exp_f) in zip(stage_meshes, expected):
        assert item["stage"] == exp_stage
        assert item["vertex_count"] == exp_v
        assert item["face_count"] == exp_f
        assert item["obj_url"].endswith(f"/mesh_stage{exp_stage}.obj")
        assert item["glb_url"].endswith(f"/mesh_stage{exp_stage}.glb")
        assert client.get(item["obj_url"]).status_code == 200
        assert client.get(item["glb_url"]).status_code == 200

    # Existing Stage 3 mesh URLs remain functional
    assert data["mesh"]["obj_url"].endswith("/mesh.obj")
    assert data["mesh"]["glb_url"].endswith("/mesh.glb")
    assert data["mesh"]["vertex_count"] == 2466
    assert data["mesh"]["face_count"] == 4928
    assert client.get(data["mesh"]["obj_url"]).status_code == 200
    assert client.get(data["mesh"]["glb_url"]).status_code == 200
