"""Evaluate trained Pixel2Mesh model on held-out ShapeNetP2M test samples.

Supports:
- Exact reproduction of the 240 validation IDs from ml/train.py (RandomState(0))
- Overlap check against any evaluated subset
- Deep inspection & 4-panel visualization of a specific outlier (e.g. e1e7f384, view 02)
- 100-sample (or N-sample) evaluation excluding the 240 validation samples
- Per-category (airplane, car, chair) and overall mean, median, std, and F-score@0.01

Usage on dataset machine:
    PYTHONPATH=. python ml/evaluate_samples.py \
        --data-root /content/data \
        --list test_subset.txt \
        --num-samples 100 \
        --exclude-val \
        --inspect-model e1e7f384 \
        --inspect-view 02 \
        --out-dir ml/eval_outputs_100
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw

from ml.datasets.shapenet_dataset import ShapeNetP2MDataset, load_dat
from ml.inference import MESH_POS, P2MPredictor

STORED_BEST_VAL_CD = 0.0005317914
F_SCORE_THRESHOLD = 0.01  # Euclidean distance < 0.01 in origin-centered camera coordinates
CAM_F, CAM_C = 248.0, 111.5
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


def chamfer_and_fscore(
    pred_verts: np.ndarray,
    gt_points: np.ndarray,
    threshold: float = F_SCORE_THRESHOLD,
) -> dict:
    """Compute directional/total squared Chamfer (train.py convention) and F-score@threshold."""
    p = torch.from_numpy(np.asarray(pred_verts, dtype=np.float32))[None]
    g = torch.from_numpy(np.asarray(gt_points, dtype=np.float32))[None]
    dists = torch.cdist(p, g, compute_mode="donot_use_mm_for_euclid_dist")
    d_p2g = dists.min(dim=2).values[0]
    d_g2p = dists.min(dim=1).values[0]

    cd_p2g = float(d_p2g.square().mean().item())
    cd_g2p = float(d_g2p.square().mean().item())
    cd_total = cd_p2g + cd_g2p

    precision = float((d_p2g < threshold).float().mean().item())
    recall = float((d_g2p < threshold).float().mean().item())
    f_score = 2.0 * precision * recall / (precision + recall + 1e-8)

    return {
        "cd_total": cd_total,
        "cd_pred_to_gt": cd_p2g,
        "cd_gt_to_pred": cd_g2p,
        "precision_pct": precision * 100.0,
        "recall_pct": recall * 100.0,
        "f_score_pct": f_score * 100.0,
    }


def get_original_val_indices(dataset: ShapeNetP2MDataset, val_samples: int = 240) -> list[int]:
    """Reproduce exact validation indices from ml/train.py line 75."""
    n = min(val_samples, len(dataset))
    return np.random.RandomState(0).permutation(len(dataset))[:n].tolist()


def save_val_240_ids(dataset: ShapeNetP2MDataset, val_indices: list[int], out_dir: Path) -> Path:
    path = out_dir / "val_240_ids.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["dataset_idx", "category_id", "category_name", "model_id", "view"]
        )
        writer.writeheader()
        for idx in val_indices:
            cat, model_id, view = dataset.samples[idx]
            writer.writerow({
                "dataset_idx": idx,
                "category_id": cat,
                "category_name": CAT_NAMES.get(cat, cat),
                "model_id": model_id,
                "view": view,
            })
    return path


def check_overlap(
    dataset: ShapeNetP2MDataset,
    val_indices: list[int],
    eval_indices: list[int],
) -> dict:
    val_set = {dataset.samples[i] for i in val_indices}
    val_models = {(dataset.samples[i][0], dataset.samples[i][1]) for i in val_indices}

    exact_overlaps = []
    model_overlaps = []
    for i in eval_indices:
        cat, model_id, view = dataset.samples[i]
        if (cat, model_id, view) in val_set:
            exact_overlaps.append({"idx": i, "sample": f"{cat}/{model_id}/{view}"})
        if (cat, model_id) in val_models:
            model_overlaps.append({"idx": i, "model": f"{cat}/{model_id}", "view": view})

    return {
        "val_count": len(val_indices),
        "eval_count": len(eval_indices),
        "exact_sample_overlap_count": len(exact_overlaps),
        "exact_sample_overlaps": exact_overlaps,
        "model_id_overlap_count": len(model_overlaps),
        "model_id_overlaps": model_overlaps,
    }


def select_balanced_samples(
    dataset: ShapeNetP2MDataset,
    num_samples: int,
    seed: int,
    exclude_indices: Optional[set[int]] = None,
) -> list[int]:
    """Deterministically pick indices balanced across available categories."""
    rng = np.random.RandomState(seed)
    excluded = exclude_indices or set()
    by_cat: dict[str, list[int]] = {}
    for idx, (cat, _model, _view) in enumerate(dataset.samples):
        if idx in excluded:
            continue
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


def _project_cam_to_224(points_origin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project origin-centered points using GProjection camera params (mesh_pos=(0,0,-0.8))."""
    pts_cam = points_origin + np.asarray(MESH_POS, dtype=np.float32)
    x, y, z = pts_cam[:, 0], pts_cam[:, 1], pts_cam[:, 2]
    z_safe = np.where(z >= 0, np.maximum(z, 0.1), np.minimum(z, -0.1))
    u = -CAM_F * (x / z_safe) + CAM_C
    v = CAM_F * (y / z_safe) + CAM_C
    return u, v


def _save_outlier_visualization(
    img_224: Image.Image,
    raw_verts: np.ndarray,
    gt_points: np.ndarray,
    out_path: Path,
    title: str,
) -> None:
    """Save 4-panel diagnostic figure (2D overlay + XY, XZ, ZY projections)."""
    try:
        import matplotlib  # noqa: PLC0415

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415

        u, v = _project_cam_to_224(raw_verts)
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        axes[0].imshow(img_224)
        axes[0].scatter(u, v, s=1.5, c="cyan", alpha=0.6)
        axes[0].set_title("Input + Projected Pred")
        axes[0].set_xlim(0, 224)
        axes[0].set_ylim(224, 0)
        axes[0].axis("off")

        views = [
            (0, 1, "Front (X, Y)"),
            (0, 2, "Top (X, Z)"),
            (2, 1, "Side (Z, Y)"),
        ]
        for ax, (ix, iy, lbl) in zip(axes[1:], views):
            ax.scatter(gt_points[:, ix], gt_points[:, iy], s=0.8, c="red", alpha=0.35, label="GT")
            ax.scatter(raw_verts[:, ix], raw_verts[:, iy], s=1.2, c="blue", alpha=0.55, label="Pred")
            ax.set_title(lbl)
            ax.set_aspect("equal")
            ax.legend(loc="upper right", fontsize=7)

        fig.suptitle(title, fontsize=11)
        fig.tight_layout()
        fig.savefig(out_path, dpi=130)
        plt.close(fig)
        return
    except ImportError:
        pass

    # Pillow fallback when matplotlib is unavailable
    panel = 256
    canvas = Image.new("RGB", (panel * 4, panel), (250, 250, 250))
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    canvas.paste(img_224.convert("RGB").resize((panel, panel), resampling), (0, 0))
    draw = ImageDraw.Draw(canvas)

    u, v = _project_cam_to_224(raw_verts)
    scale_uv = panel / 224.0
    for px, py in zip(u * scale_uv, v * scale_uv):
        if 0 <= px < panel and 0 <= py < panel:
            draw.ellipse([px - 1, py - 1, px + 1, py + 1], fill=(0, 180, 255))

    all_pts = np.concatenate([gt_points, raw_verts], axis=0)
    span = max(float(np.max(all_pts.max(0) - all_pts.min(0))), 1e-4)
    center = (all_pts.max(0) + all_pts.min(0)) / 2.0
    draw_scale = (panel * 0.78) / span

    for p_idx, (ix, iy) in enumerate([(0, 1), (0, 2), (2, 1)], start=1):
        ox = p_idx * panel + panel / 2.0
        oy = panel / 2.0
        for pt in gt_points[::4]:
            px = ox + (pt[ix] - center[ix]) * draw_scale
            py = oy - (pt[iy] - center[iy]) * draw_scale
            draw.point((px, py), fill=(220, 40, 40))
        for pt in raw_verts:
            px = ox + (pt[ix] - center[ix]) * draw_scale
            py = oy - (pt[iy] - center[iy]) * draw_scale
            draw.point((px, py), fill=(30, 80, 220))

    canvas.save(out_path)


def inspect_outlier(
    dataset: ShapeNetP2MDataset,
    predictor: P2MPredictor,
    data_root: Path,
    out_dir: Path,
    model_prefix: str = "e1e7f384",
    view: str = "02",
) -> Optional[dict]:
    """Find and inspect a specific model_id prefix + view in dataset."""
    target_view = view.replace(".dat", "")
    matches = [
        i for i, (c, m, v) in enumerate(dataset.samples)
        if m.startswith(model_prefix) and v.replace(".dat", "") == target_view
    ]
    if not matches:
        print(f"[Outlier] Sample {model_prefix} view {view} not found in {dataset.root}.")
        return None

    idx = matches[0]
    cat, model_id, vw = dataset.samples[idx]
    base = data_root / "ShapeNetP2M" / cat / model_id / "rendering" / vw
    png_path = base.with_suffix(".png")
    dat_path = base.with_suffix(".dat")
    assert png_path.exists() and dat_path.exists(), f"Missing files for outlier {base}"

    ds_item = dataset[idx]
    img_pil = Image.open(png_path)
    raw_verts, faces = predictor.predict(img_pil)
    gt_points = ds_item["points"].numpy()
    raw_dat = load_dat(dat_path)

    metrics = chamfer_and_fscore(raw_verts, gt_points)
    gt_min, gt_max = gt_points.min(0), gt_points.max(0)
    pred_min, pred_max = raw_verts.min(0), raw_verts.max(0)
    gt_cent, pred_cent = gt_points.mean(0), raw_verts.mean(0)
    centroid_dist = float(np.linalg.norm(gt_cent - pred_cent))
    gt_span = float(np.linalg.norm(gt_max - gt_min))
    pred_span = float(np.linalg.norm(pred_max - pred_min))
    scale_ratio = pred_span / max(gt_span, 1e-6)

    # Composite on white at 224x224 for visualization
    rgba = np.asarray(img_pil.convert("RGBA"), dtype=np.float32) / 255.0
    rgb = rgba[..., :3] * rgba[..., 3:4] + (1.0 - rgba[..., 3:4])
    vis_img = Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8)).resize((224, 224))

    vw_stem = vw.replace(".dat", "")
    vis_path = out_dir / f"outlier_{model_prefix}_{vw_stem}.png"
    _save_outlier_visualization(
        vis_img,
        raw_verts,
        gt_points,
        vis_path,
        title=f"{cat}/{model_id[:8]}/{vw_stem} | CD={metrics['cd_total']:.6f} | F@0.01={metrics['f_score_pct']:.1f}%",
    )
    export_mesh_pair(raw_verts, faces, out_dir, f"outlier_{model_prefix}_{vw_stem}_raw")
    np.savetxt(out_dir / f"outlier_{model_prefix}_{vw_stem}_gt.xyz", gt_points, fmt="%.6f")

    report = {
        "dataset_idx": idx,
        "category_id": cat,
        "model_id": model_id,
        "view": vw_stem,
        "png_path": str(png_path),
        "dat_path": str(dat_path),
        "pairing_verified": png_path.parent == dat_path.parent and png_path.stem == dat_path.stem,
        "dat_raw_points": int(len(raw_dat)),
        "dat_z_mean_camera": float(raw_dat[:, 2].mean()),
        "metrics": metrics,
        "gt_centroid": gt_cent.tolist(),
        "pred_centroid": pred_cent.tolist(),
        "centroid_l2_distance": centroid_dist,
        "gt_diag_span": gt_span,
        "pred_diag_span": pred_span,
        "scale_ratio_pred_over_gt": scale_ratio,
        "visualization_path": str(vis_path),
    }
    (out_dir / f"outlier_{model_prefix}_{vw_stem}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _summarize_group(rows: list[dict], label: str) -> dict:
    raw_cds = [r["raw_cd_4096"] for r in rows]
    smooth_cds = [r["smoothed_cd_4096"] for r in rows]
    raw_fs = [r["raw_f_score_0.01_pct"] for r in rows]
    smooth_fs = [r["smoothed_f_score_0.01_pct"] for r in rows]
    return {
        "group": label,
        "n": len(rows),
        "raw_cd_mean": round(float(np.mean(raw_cds)), 6),
        "raw_cd_median": round(float(np.median(raw_cds)), 6),
        "raw_cd_std": round(float(np.std(raw_cds)), 6),
        "smoothed_cd_mean": round(float(np.mean(smooth_cds)), 6),
        "smoothed_cd_median": round(float(np.median(smooth_cds)), 6),
        "smoothed_cd_std": round(float(np.std(smooth_cds)), 6),
        "raw_f001_mean_pct": round(float(np.mean(raw_fs)), 2),
        "raw_f001_median_pct": round(float(np.median(raw_fs)), 2),
        "raw_f001_std_pct": round(float(np.std(raw_fs)), 2),
        "smoothed_f001_mean_pct": round(float(np.mean(smooth_fs)), 2),
        "smoothed_f001_median_pct": round(float(np.median(smooth_fs)), 2),
        "smoothed_f001_std_pct": round(float(np.std(smooth_fs)), 2),
    }


def evaluate(
    data_root: Path,
    list_file: str,
    weights_path: Path,
    ellipsoid_dir: Path,
    out_dir: Path,
    num_samples: int = 5,
    seed: int = 42,
    categories: list[str] | None = None,
    exclude_val: bool = False,
    val_samples: int = 240,
    inspect_model: Optional[str] = None,
    inspect_view: str = "02",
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

    val_indices = get_original_val_indices(ds, val_samples=val_samples)
    save_val_240_ids(ds, val_indices, out_dir)

    # Record overlap of the initial 5-sample seed=42 run against the 240 val IDs
    initial_5 = select_balanced_samples(ds, num_samples=5, seed=42)
    initial_overlap = check_overlap(ds, val_indices, initial_5)
    (out_dir / "initial_5_overlap_check.json").write_text(
        json.dumps(initial_overlap, indent=2), encoding="utf-8"
    )

    exclude_set = set(val_indices) if exclude_val else set()
    indices = select_balanced_samples(ds, num_samples=num_samples, seed=seed, exclude_indices=exclude_set)
    if not indices:
        raise RuntimeError("No samples selected from test split.")

    eval_overlap = check_overlap(ds, val_indices, indices)
    (out_dir / "eval_overlap_check.json").write_text(
        json.dumps(eval_overlap, indent=2), encoding="utf-8"
    )
    if exclude_val:
        assert eval_overlap["exact_sample_overlap_count"] == 0, "Validation sample leaked into eval set!"

    predictor = P2MPredictor(weights_path=weights_path, ellipsoid_dir=ellipsoid_dir)
    assert predictor.model.training is False, "Predictor must be in eval() mode."

    if inspect_model:
        inspect_outlier(ds, predictor, data_root, out_dir, model_prefix=inspect_model, view=inspect_view)

    rows: list[dict] = []
    for idx in indices:
        cat, model_id, view = ds.samples[idx]
        base = data_root / "ShapeNetP2M" / cat / model_id / "rendering" / view
        png_path = base.with_suffix(".png")
        dat_path = base.with_suffix(".dat")

        assert png_path.exists(), f"Missing PNG for sample {idx}: {png_path}"
        assert dat_path.exists(), f"Missing GT .dat for sample {idx}: {dat_path}"
        assert png_path.parent == dat_path.parent and png_path.stem == dat_path.stem, (
            f"PNG/DAT mismatch: {png_path} vs {dat_path}"
        )

        ds_item = ds[idx]
        assert ds_item["category"] == cat and ds_item["model"] == model_id and ds_item["view"] == view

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

        smoothed_mesh = trimesh.Trimesh(raw_verts.copy(), faces, process=False)
        trimesh.smoothing.filter_taubin(smoothed_mesh, lamb=0.5, nu=-0.53, iterations=3)
        smoothed_verts = np.asarray(smoothed_mesh.vertices, dtype=np.float32)

        raw_m = chamfer_and_fscore(raw_verts, gt_points_4096, threshold=F_SCORE_THRESHOLD)
        smooth_m = chamfer_and_fscore(smoothed_verts, gt_points_4096, threshold=F_SCORE_THRESHOLD)
        raw_cd_all_gt = train_py_chamfer_distance(raw_verts, gt_points_all)

        disp = np.linalg.norm(smoothed_verts - raw_verts, axis=1)
        rms_disp = float(np.sqrt(np.mean(disp ** 2)))
        max_disp = float(np.max(disp))

        sample_tag = f"{CAT_NAMES.get(cat, cat)}_{cat}_{model_id[:8]}_{view}"
        export_mesh_pair(raw_verts, faces, out_dir, f"{sample_tag}_raw")
        export_mesh_pair(smoothed_verts, faces, out_dir, f"{sample_tag}_smoothed")
        np.savetxt(out_dir / f"{sample_tag}_gt.xyz", gt_points_4096, fmt="%.6f")

        rows.append({
            "sample_tag": sample_tag,
            "category_id": cat,
            "category_name": CAT_NAMES.get(cat, cat),
            "model_id": model_id,
            "view": view,
            "raw_cd_4096": round(raw_m["cd_total"], 6),
            "smoothed_cd_4096": round(smooth_m["cd_total"], 6),
            "raw_cd_pred_to_gt": round(raw_m["cd_pred_to_gt"], 6),
            "raw_cd_gt_to_pred": round(raw_m["cd_gt_to_pred"], 6),
            "raw_f_score_0.01_pct": round(raw_m["f_score_pct"], 2),
            "smoothed_f_score_0.01_pct": round(smooth_m["f_score_pct"], 2),
            "raw_cd_all_gt": round(raw_cd_all_gt, 6),
            "taubin_rms_disp": round(rms_disp, 6),
            "taubin_max_disp": round(max_disp, 6),
            "latency_sec": round(latency_sec, 4),
            "prep_max_diff": round(max_prep_diff, 8),
        })

    csv_path = out_dir / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary_rows = []
    for cat_id in sorted({r["category_id"] for r in rows}):
        cat_rows = [r for r in rows if r["category_id"] == cat_id]
        summary_rows.append(_summarize_group(cat_rows, CAT_NAMES.get(cat_id, cat_id)))
    summary_rows.append(_summarize_group(rows, "overall"))

    summary_path = out_dir / "summary_by_category.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nEvaluated {len(rows)} samples from {list_file} (seed={seed}, exclude_val={exclude_val}):")
    for s in summary_rows:
        print(
            f"  [{s['group']:8s}] n={s['n']:3d} | "
            f"raw_cd: mean={s['raw_cd_mean']:.6f} med={s['raw_cd_median']:.6f} std={s['raw_cd_std']:.6f} | "
            f"smooth_cd: mean={s['smoothed_cd_mean']:.6f} | "
            f"F@0.01: raw={s['raw_f001_mean_pct']:.1f}% smooth={s['smoothed_f001_mean_pct']:.1f}%"
        )
    print(f"Stored Best Val CD (240 val): {STORED_BEST_VAL_CD:.6f}  [different split/subset]")
    print(f"Artifacts saved to: {out_dir}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="Folder containing ShapeNetP2M/ and list file")
    ap.add_argument("--list", default="test_subset.txt", help="Held-out test split list file")
    ap.add_argument("--weights", default="ml/weights/p2m_best_model_only.pt")
    ap.add_argument("--ellipsoid-dir", default="ml/assets/ellipsoid")
    ap.add_argument("--out-dir", default="ml/eval_outputs")
    ap.add_argument("--num-samples", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--categories", default="02691156,02958343,03001627")
    ap.add_argument("--exclude-val", action="store_true", help="Exclude the 240 validation samples from train.py")
    ap.add_argument("--val-samples", type=int, default=240)
    ap.add_argument("--inspect-model", default=None, help="Optional model_id prefix to inspect (e.g. e1e7f384)")
    ap.add_argument("--inspect-view", default="02", help="View index for outlier inspection")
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
        exclude_val=args.exclude_val,
        val_samples=args.val_samples,
        inspect_model=args.inspect_model,
        inspect_view=args.inspect_view,
    )


if __name__ == "__main__":
    main()
