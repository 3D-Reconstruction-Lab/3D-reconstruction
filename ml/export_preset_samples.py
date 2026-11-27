"""Select one held-out ShapeNetP2M test sample per category and copy PNG + DAT to backend/static/presets/."""
import argparse
import shutil
from pathlib import Path

from PIL import Image
import numpy as np

from ml.datasets.shapenet_dataset import ShapeNetP2MDataset, load_dat
from ml.evaluate_samples import get_original_val_indices, select_balanced_samples, train_py_chamfer_distance
from ml.inference import MESH_POS, P2MPredictor

PRESET_TARGETS = {
    "02691156": "airplane-jet",
    "02958343": "car-sedan",
    "03001627": "chair-modern",
    "03001627": "chair",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--list", default="test_subset.txt")
    ap.add_argument("--weights", default="ml/weights/p2m_best_model_only.pt")
    ap.add_argument("--ellipsoid-dir", default="ml/assets/ellipsoid")
    ap.add_argument("--presets-dir", default="backend/static/presets")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_root = Path(args.data_root)
    presets_dir = Path(args.presets_dir)
    presets_dir.mkdir(parents=True, exist_ok=True)

    ds = ShapeNetP2MDataset(data_root, args.list, mesh_pos=MESH_POS, num_points=None, train=False)
    val_indices = set(get_original_val_indices(ds, val_samples=240))
    predictor = P2MPredictor(args.weights, args.ellipsoid_dir)

    for cat_id, preset_name in PRESET_TARGETS.items():
        cat_ds = ShapeNetP2MDataset(data_root, args.list, mesh_pos=MESH_POS, num_points=None, categories=[cat_id], train=False)
        # Pick first held-out sample not in val_indices
        chosen_idx = select_balanced_samples(cat_ds, num_samples=1, seed=args.seed)[0]
        cat, model_id, view = cat_ds.samples[chosen_idx]
        while (cat, model_id, view) in {ds.samples[i] for i in val_indices}:
            chosen_idx = (chosen_idx + 1) % len(cat_ds)
            cat, model_id, view = cat_ds.samples[chosen_idx]

        src_base = data_root / "ShapeNetP2M" / cat / model_id / "rendering" / view
        dst_png = presets_dir / f"{preset_name}.png"
        dst_dat = presets_dir / f"{preset_name}.dat"
        shutil.copy2(src_base.with_suffix(".png"), dst_png)
        shutil.copy2(src_base.with_suffix(".dat"), dst_dat)

        raw_verts, _ = predictor.predict(Image.open(dst_png))
        gt_points = load_dat(dst_dat)[:, :3] - np.asarray(MESH_POS, dtype=np.float32)
        cd = train_py_chamfer_distance(raw_verts, gt_points)
        print(f"Exported {preset_name}: {cat}/{model_id}/{view} -> CD={cd:.6f}")


if __name__ == "__main__":
    main()
