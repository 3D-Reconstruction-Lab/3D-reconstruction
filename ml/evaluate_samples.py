"""Evaluate trained Pixel2Mesh model on held-out ShapeNetP2M test samples.

Usage:
    PYTHONPATH=. python ml/evaluate_samples.py \
        --data-root /path/to/data \
        --list test_subset.txt \
        --num-samples 5 \
        --out-dir ml/eval_outputs
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image

from ml.datasets.shapenet_dataset import ShapeNetP2MDataset, load_dat
from ml.inference import MESH_POS, P2MPredictor

STORED_BEST_VAL_CD = 0.0005317914
CAT_NAMES = {"02691156": "airplane", "02958343": "car", "03001627": "chair"}


def train_py_chamfer_distance(pred_verts: np.ndarray, gt_points: np.ndarray) -> float:
    """
    Exact Chamfer Distance formula from ml/train.py (lines 41-43):
    bidirectional sum of mean squared Euclidean distances between
    the 2,466 predicted vertices and 4,096 GT points.
    """
    p = torch.from_numpy(np.asarray(pred_verts, dtype=np.float32))[None]
    g = torch.from_numpy(np.asarray(gt_points, dtype=np.float32))[None]
    d = torch.cdist(p, g, compute_mode="donot_use_mm_for_euclid_dist").square()
    cd = (d.min(2).values.mean(1) + d.min(1).values.mean(1)).item()
    return float(cd)


def select_balanced_samples(
    dataset: ShapeNetP2MDataset,
    num_samples: int,
    seed: int,
) -> list[int]:
    """Deterministically pick indices balanced across available categories."""
    rng = np.random.RandomState(seed)
    by_cat: dict[str, list[int]] = {}
    for idx, (cat, _model, _view) in enumerate(dataset.samples):
        by_cat.setdefault(cat, []).append(idx)

    for cat in by_cat:
        rng.shuffle(by_cat[cat])

    selected: list[int] = []
    cats = sorted(by_cat.keys())
    pos = {c: 0 for c in cats}
    while len(selected) < num_samples:
        added = False
        for c in cats:
            if pos[c] < len(by_cat[c]) and len(selected) < num_samples:
                selected.append(by_cat[c][pos[c]])
                pos[c] += 1
                added = True
        if not added:
            break
    return selected


def export_mesh_pair(vertices: np.ndarray, faces: np.ndarray, out_dir: Path, stem: str) -> None:
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.export(str(out_dir / f"{stem}.obj"))
    mesh.export(str(out_dir / f"{stem}.glb"), file_type="glb")


def evaluate(
    data_root: Path,
    list_file: str,
    weights_path: Path,
    ellipsoid_dir: Path,
    out_dir: Path,
    num_samples: int = 5,
    seed: int = 42,
    categories: list[str] | None = None,
) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = ShapeNetP2MDataset(
        root=data_root,
        list_file=list_file,
        mesh_pos=MESH_POS,
        num_points=4096,
        image_size=224,
        normalize=True,
        categories=categories,
        train=False,
    )

    indices = select_balanced_samples(ds, num_samples=num_samples, seed=seed)
    if not indices:
        raise RuntimeError("No samples selected from test split.")

    predictor = P2MPredictor(weights_path=weights_path, ellipsoid_dir=ellipsoid_dir)
    assert predictor.model.training is False, "Predictor must be in eval() mode."

    rows: list[dict] = []
    for idx in indices:
        cat, model_id, view = ds.samples[idx]
        base = data_root / "ShapeNetP2M" / cat / model_id / "rendering" / view
        png_path = base.with_suffix(".png")
        dat_path = base.with_suffix(".dat")

        # Strict pairing assertions: exact same object & view stem
        assert png_path.exists(), f"Missing PNG for sample {idx}: {png_path}"
        assert dat_path.exists(), f"Missing GT .dat for sample {idx}: {dat_path}"
        assert png_path.parent == dat_path.parent and png_path.stem == dat_path.stem, (
            f"PNG/DAT mismatch: {png_path} vs {dat_path}"
        )

        # Load dataset item (exact training preprocessing + deterministic 4096 GT points)
        ds_item = ds[idx]
        assert ds_item["category"] == cat and ds_item["model"] == model_id and ds_item["view"] == view

        # Load raw PNG via PIL and run P2MPredictor WITHOUT auto-framing normalization
        img_pil = Image.open(png_path)
        prep_tensor = predictor.preprocess(img_pil)
        max_prep_diff = float((prep_tensor - ds_item["image"]).abs().max().item())
        assert max_prep_diff < 1e-5, (
            f"Preprocessing mismatch between P2MPredictor and ShapeNetP2MDataset: {max_prep_diff}"
        )

        t0 = time.perf_counter()
        raw_verts, faces = predictor.predict(img_pil)
        latency_sec = time.perf_counter() - t0

        assert raw_verts.shape == (2466, 3) and np.all(np.isfinite(raw_verts))

        gt_points_4096 = ds_item["points"].numpy()
        raw_dat = load_dat(dat_path)
        gt_points_all = raw_dat[:, :3] - np.asarray(MESH_POS, dtype=np.float32)

        # Taubin-smoothed mesh (matches backend visual export: lamb=0.5, nu=-0.53, iterations=3)
        smoothed_mesh = trimesh.Trimesh(raw_verts.copy(), faces, process=False)
        trimesh.smoothing.filter_taubin(smoothed_mesh, lamb=0.5, nu=-0.53, iterations=3)
        smoothed_verts = np.asarray(smoothed_mesh.vertices, dtype=np.float32)

        raw_cd = train_py_chamfer_distance(raw_verts, gt_points_4096)
        smoothed_cd = train_py_chamfer_distance(smoothed_verts, gt_points_4096)
        raw_cd_all_gt = train_py_chamfer_distance(raw_verts, gt_points_all)

        disp = np.linalg.norm(smoothed_verts - raw_verts, axis=1)
        rms_disp = float(np.sqrt(np.mean(disp ** 2)))
        max_disp = float(np.max(disp))

        sample_tag = f"{CAT_NAMES.get(cat, cat)}_{cat}_{model_id[:8]}_{view}"
        export_mesh_pair(raw_verts, faces, out_dir, f"{sample_tag}_raw")
        export_mesh_pair(smoothed_verts, faces, out_dir, f"{sample_tag}_smoothed")
        np.savetxt(out_dir / f"{sample_tag}_gt.xyz", gt_points_4096, fmt="%.6f")

        row = {
            "sample_tag": sample_tag,
            "category_id": cat,
            "category_name": CAT_NAMES.get(cat, cat),
            "model_id": model_id,
            "view": view,
            "raw_cd_4096": round(raw_cd, 6),
            "smoothed_cd_4096": round(smoothed_cd, 6),
            "raw_cd_all_gt": round(raw_cd_all_gt, 6),
            "taubin_rms_disp": round(rms_disp, 6),
            "taubin_max_disp": round(max_disp, 6),
            "latency_sec": round(latency_sec, 4),
            "prep_max_diff": round(max_prep_diff, 8),
        }
        rows.append(row)

    csv_path = out_dir / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    mean_raw_cd = float(np.mean([r["raw_cd_4096"] for r in rows]))
    mean_smooth_cd = float(np.mean([r["smoothed_cd_4096"] for r in rows]))
    mean_latency = float(np.mean([r["latency_sec"] for r in rows]))

    print(f"\nEvaluated {len(rows)} held-out test samples from {list_file} (seed={seed}):")
    for r in rows:
        print(
            f"  {r['sample_tag']}: raw_cd={r['raw_cd_4096']:.6f}, "
            f"smoothed_cd={r['smoothed_cd_4096']:.6f}, "
            f"taubin_rms={r['taubin_rms_disp']:.5f}, "
            f"latency={r['latency_sec']:.3f}s"
        )
    print(f"\nMean Test Raw CD (4096 GT):      {mean_raw_cd:.6f}")
    print(f"Mean Test Smoothed CD (4096 GT): {mean_smooth_cd:.6f}")
    print(f"Stored Best Val CD (240 val):    {STORED_BEST_VAL_CD:.6f}  [different split/subset]")
    print(f"Mean Inference Latency:          {mean_latency:.3f}s")
    print(f"Saved CSV and meshes to:         {out_dir}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="Folder containing ShapeNetP2M/ and list file")
    ap.add_argument("--list", default="test_subset.txt", help="Held-out test split list file")
    ap.add_argument("--weights", default="ml/weights/p2m_best_model_only.pt")
    ap.add_argument("--ellipsoid-dir", default="ml/assets/ellipsoid")
    ap.add_argument("--out-dir", default="ml/eval_outputs")
    ap.add_argument("--num-samples", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--categories", default="02691156,02958343,03001627")
    args = ap.parse_args()

    cats = [c.strip() for c in args.categories.split(",") if c.strip()] or None
    evaluate(
        data_root=Path(args.data_root),
        list_file=args.list,
        weights_path=Path(args.weights),
        ellipsoid_dir=Path(args.ellipsoid_dir),
        out_dir=Path(args.out_dir),
        num_samples=args.num_samples,
        seed=args.seed,
        categories=cats,
    )


if __name__ == "__main__":
    main()
