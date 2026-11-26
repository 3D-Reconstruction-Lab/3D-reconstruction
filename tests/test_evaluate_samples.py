"""Tests for ml/evaluate_samples.py using a synthetic ShapeNetP2M layout."""
import csv
import json
import pickle
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from ml.evaluate_samples import evaluate, train_py_chamfer_distance


def _create_synthetic_shapenet(root: Path, count_per_cat: int = 3) -> Path:
    rng = np.random.default_rng(123)
    lines = []
    cats = ["02691156", "02958343", "03001627"]
    for cat in cats:
        for i in range(count_per_cat):
            model_id = "e1e7f3843b1fb876f5156bb441883fa" if (cat == "02691156" and i == 0) else f"model_{cat}_{i:03d}"
            view = "02" if (cat == "02691156" and i == 0) else f"{i:02d}"
            ren_dir = root / "ShapeNetP2M" / cat / model_id / "rendering"
            ren_dir.mkdir(parents=True, exist_ok=True)

            img = Image.new("RGBA", (137, 137), (0, 0, 0, 0))
            draw = ImageDraw.Draw(img)
            draw.rectangle([40, 40, 96, 96], fill=(90, 100, 120, 255))
            img.save(ren_dir / f"{view}.png")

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
    assert train_py_chamfer_distance(a, b) == pytest.approx(1.0, abs=1e-6)


def test_evaluate_samples_end_to_end(tmp_path):
    data_root = _create_synthetic_shapenet(tmp_path / "data", count_per_cat=3)
    out_dir = tmp_path / "eval_out"

    rows = evaluate(
        data_root=data_root,
        list_file="test_subset.txt",
        weights_path=Path("ml/weights/p2m_best_model_only.pt"),
        ellipsoid_dir=Path("ml/assets/ellipsoid"),
        out_dir=out_dir,
        num_samples=3,
        seed=42,
        exclude_val=True,
        val_samples=3,
        inspect_model="e1e7f384",
        inspect_view="02",
    )

    assert len(rows) == 3
    assert {r["category_id"] for r in rows} == {"02691156", "02958343", "03001627"}

    assert (out_dir / "val_240_ids.csv").exists()
    overlap = json.loads((out_dir / "eval_overlap_check.json").read_text(encoding="utf-8"))
    assert overlap["exact_sample_overlap_count"] == 0

    assert (out_dir / "outlier_e1e7f384_02.png").exists()
    assert (out_dir / "outlier_e1e7f384_02.json").exists()
    assert (out_dir / "summary_by_category.csv").exists()

    with (out_dir / "metrics.csv").open("r", encoding="utf-8") as f:
        parsed = list(csv.DictReader(f))
    assert len(parsed) == 3

    for r in rows:
        tag = r["sample_tag"]
        assert r["prep_max_diff"] == 0.0
        assert r["raw_cd_4096"] > 0.0
        assert 0.0 <= r["raw_f_score_0.01_pct"] <= 100.0
        assert (out_dir / f"{tag}_raw.obj").exists()
        assert (out_dir / f"{tag}_raw.glb").exists()
        assert (out_dir / f"{tag}_smoothed.obj").exists()
        assert (out_dir / f"{tag}_smoothed.glb").exists()
        assert (out_dir / f"{tag}_gt.xyz").exists()
