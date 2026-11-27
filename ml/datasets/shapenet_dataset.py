"""Dataset for the Pixel2Mesh ShapeNet renderings (ShapeNetP2M).

Data: Wang et al., "Pixel2Mesh: Generating 3D Mesh Models from Single RGB Images"
(ECCV 2018); distributed via github.com/nywang16/Pixel2Mesh. Images are 3D-R2N2
style renderings; point clouds (xyz + normals) are in camera coordinates.
"""
import hashlib
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from skimage import io, transform
from torch.utils.data import Dataset

from ml.datasets.ellipsoid_topology import RestrictedUnpickler

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_dat(path):
    """Load one (N, 6) array: xyz + normals. Uses the restricted unpickler."""
    with open(path, "rb") as f:
        data = RestrictedUnpickler(f, encoding="latin1").load()
    data = np.asarray(data, dtype=np.float32)
    if data.ndim != 2 or data.shape[1] != 6:
        raise ValueError(f"Unexpected .dat shape {data.shape} in {path}")
    return data


class ShapeNetP2MDataset(Dataset):
    def __init__(self, root, list_file, mesh_pos=(0.0, 0.0, -0.8),
                 num_points=4096, image_size=224, normalize=True,
                 categories=None, train=True,
                 allowed_models: Optional[set[tuple[str, str]]] = None):
        """
        root:           folder containing ShapeNetP2M/
        list_file:      text file, one 'ShapeNetP2M/<cat>/<model>/rendering/NN.dat' per line
                        (a leading 'Data/' is accepted too); relative to root or absolute
        mesh_pos:       must equal the model's mesh_pos; GT points are shifted by it
        num_points:     fixed GT size per sample (None = keep all, then use batch_size=1)
        allowed_models: optional set of (category_id, model_id) pairs to include
        """
        self.root = Path(root)
        self.mesh_pos = np.asarray(mesh_pos, dtype=np.float32)
        self.num_points = num_points
        self.image_size = image_size
        self.normalize = normalize
        self.train = train

        self.samples = []
        with open(self.root / list_file) as f:
            for line in f:
                parts = line.strip().split("/")
                if parts and parts[0] == "Data":
                    parts = parts[1:]
                if len(parts) != 5 or parts[0] != "ShapeNetP2M":
                    continue
                _, cat, model, _, view = parts
                if categories is not None and cat not in categories:
                    continue
                if allowed_models is not None and (cat, model) not in allowed_models:
                    continue
                self.samples.append((cat, model, view))
        if not self.samples:
            raise ValueError("No samples found. Check root and list_file.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        cat, model, view = self.samples[idx]
        base = self.root / "ShapeNetP2M" / cat / model / "rendering" / view

        # image: RGBA -> composite on white -> resize -> (3, S, S)
        img = io.imread(base.with_suffix(".png")).astype(np.float32) / 255.0
        if img.ndim != 3 or img.shape[2] != 4:
            raise ValueError(f"Expected RGBA image, got {img.shape} for {base}")
        alpha = img[..., 3:4]
        img = img[..., :3] * alpha + (1.0 - alpha)
        s = self.image_size
        img = transform.resize(img, (s, s), anti_aliasing=True).astype(np.float32)
        if self.normalize:
            img = (img - IMAGENET_MEAN) / IMAGENET_STD
        image = torch.from_numpy(img.transpose(2, 0, 1).copy())

        # points: shift into the template's (origin-centered) frame
        data = load_dat(base)
        points, normals = data[:, :3] - self.mesh_pos, data[:, 3:]
        if self.num_points is not None:
            rng = np.random if self.train else np.random.RandomState(idx)
            pick = rng.choice(len(points), self.num_points,
                              replace=len(points) < self.num_points)
            points, normals = points[pick], normals[pick]

        return {
            "image": image,
            "points": torch.from_numpy(np.ascontiguousarray(points)),
            "normals": torch.from_numpy(np.ascontiguousarray(normals)),
            "category": cat, "model": model, "view": view,
        }


def split_models_by_id(
    train_samples: list[tuple[str, str, str]],
    test_samples: list[tuple[str, str, str]],
    val_fraction: float = 0.1,
    seed: int = 0,
):
    """
    Partition train_samples into model-ID-disjoint train/val sets stratified by category,
    excluding any (category_id, model_id) present in test_samples.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")

    test_models = {(cat, model) for cat, model, _ in test_samples}
    all_train_models = {(cat, model) for cat, model, _ in train_samples}
    excluded_overlap = sorted(all_train_models & test_models)
    clean_train_models = all_train_models - test_models

    by_cat: dict[str, list[str]] = {}
    for cat, model in sorted(clean_train_models):
        by_cat.setdefault(cat, []).append(model)

    rng = np.random.RandomState(seed)
    train_models: set[tuple[str, str]] = set()
    val_models: set[tuple[str, str]] = set()
    per_cat_counts = {}

    for cat in sorted(by_cat.keys()):
        models = list(by_cat[cat])
        rng.shuffle(models)
        n_val = max(1, int(round(len(models) * val_fraction))) if len(models) >= 2 else 0
        if len(models) >= 2 and n_val >= len(models):
            n_val = len(models) - 1
        cat_val = models[:n_val]
        cat_tr = models[n_val:]
        for m in cat_val:
            val_models.add((cat, m))
        for m in cat_tr:
            train_models.add((cat, m))
        per_cat_counts[cat] = {
            "train_models": len(cat_tr),
            "val_models": len(cat_val),
            "test_models": len({m for c, m in test_models if c == cat}),
        }

    assert len(train_models & val_models) == 0, "Train and val CAD model IDs overlap!"
    assert len(train_models & test_models) == 0, "Train and test CAD model IDs overlap!"
    assert len(val_models & test_models) == 0, "Val and test CAD model IDs overlap!"

    canonical = {
        "train_models": [f"{c}/{m}" for c, m in sorted(train_models)],
        "val_models": [f"{c}/{m}" for c, m in sorted(val_models)],
        "test_models": [f"{c}/{m}" for c, m in sorted(test_models)],
    }
    manifest_hash = hashlib.sha256(
        json.dumps(canonical, sort_keys=True).encode("utf-8")
    ).hexdigest()

    manifest = {
        "seed": seed,
        "val_fraction": val_fraction,
        "manifest_hash": manifest_hash,
        "excluded_train_test_overlap_models": [f"{c}/{m}" for c, m in excluded_overlap],
        "counts": {
            "train_models": len(train_models),
            "val_models": len(val_models),
            "test_models": len(test_models),
            "train_views": sum(1 for c, m, _ in train_samples if (c, m) in train_models),
            "val_views": sum(1 for c, m, _ in train_samples if (c, m) in val_models),
            "test_views": len(test_samples),
            "per_category": per_cat_counts,
        },
        **canonical,
    }
    return train_models, val_models, test_models, manifest