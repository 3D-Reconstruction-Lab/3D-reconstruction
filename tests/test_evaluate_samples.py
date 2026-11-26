"""Tests for ml/evaluate_samples.py using a synthetic ShapeNetP2M layout."""
import csv
import pickle
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from ml.evaluate_samples import evaluate, train_py_chamfer_distance


def _create_synthetic_shapenet(root: Path) -> Path:
    rng = np.random.default_rng(123)
    lines = []
    samples = [
        ("02691156", "plane_model_0001", "00"),
        ("02958343", "car_model_0001", "05"),
        ("03001627", "chair_model_0001", "12"),
    ]
    for cat, model_id, view in samples:
        ren_dir = root / "ShapeNetP2M" / cat / model_id / "rendering"
        ren_dir.mkdir(parents=True, exist_ok=True)

        # 137x137 RGBA render
        img = Image.new("RGBA", (137, 137), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.rectangle([40, 40, 96, 96], fill=(90, 100, 120, 255))
        img.save(ren_dir / f"{view}.png")

        # (4500, 6) camera-space xyz + normals pickled with protocol 2 (latin1 compatible)
        xyz = rng.uniform(-0.25, 0.25, size=(4500, 3)).astype(np.float32)
        xyz[:, 2] -= 0.8
        nrm = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float32), (4500, 1))
        dat = np.concatenate([xyz, nrm], axis=1)
        with (ren_dir / f"{view}.dat").open("wb") as f:
            pickle.dump(dat, f, protocol=4)

        lines.append(f"Data/ShapeNetP2M/{cat}/{model_id}/rendering/{view}.dat\n")

    (root / "test_subset.txt").write_text("".join(lines), encoding="utf-8")
    return root


def test_chamfer_formula_exact():
    a = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    b = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32)
    assert train_py_chamfer_distance(a, a) == pytest.approx(0.0, abs=1e-7)
    # a->b: (0 + 1)/2 = 0.5; b->a: (0 + 1)/2 = 0.5; sum = 1.0
    assert train_py_chamfer_distance(a, b) == pytest.approx(1.0, abs=1e-6)


def test_evaluate_samples_end_to_end(tmp_path):
    data_root = _create_synthetic_shapenet(tmp_path / "data")
    out_dir = tmp_path / "eval_out"

    rows = evaluate(
        data_root=data_root,
        list_file="test_subset.txt",
        weights_path=Path("ml/weights/p2m_best_model_only.pt"),
        ellipsoid_dir=Path("ml/assets/ellipsoid"),
        out_dir=out_dir,
        num_samples=3,
        seed=42,
    )

    assert len(rows) == 3
    assert {r["category_id"] for r in rows} == {"02691156", "02958343", "03001627"}

    csv_path = out_dir / "metrics.csv"
    assert csv_path.exists()
    with csv_path.open("r", encoding="utf-8") as f:
        parsed = list(csv.DictReader(f))
    assert len(parsed) == 3

    for r in rows:
        tag = r["sample_tag"]
        assert r["prep_max_diff"] == 0.0
        assert r["raw_cd_4096"] > 0.0
        assert r["latency_sec"] > 0.0
        assert (out_dir / f"{tag}_raw.obj").exists()
        assert (out_dir / f"{tag}_raw.glb").exists()
        assert (out_dir / f"{tag}_smoothed.obj").exists()
        assert (out_dir / f"{tag}_smoothed.glb").exists()
        assert (out_dir / f"{tag}_gt.xyz").exists()
