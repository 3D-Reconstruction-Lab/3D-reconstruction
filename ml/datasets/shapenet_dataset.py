"""Dataset for the Pixel2Mesh ShapeNet renderings (ShapeNetP2M).

Data: Wang et al., "Pixel2Mesh: Generating 3D Mesh Models from Single RGB Images"
(ECCV 2018); distributed via github.com/nywang16/Pixel2Mesh. Images are 3D-R2N2
style renderings; point clouds (xyz + normals) are in camera coordinates.
"""
from pathlib import Path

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
                 categories=None, train=True):
        """
        root:       folder containing ShapeNetP2M/
        list_file:  text file, one 'ShapeNetP2M/<cat>/<model>/rendering/NN.dat' per line
                    (a leading 'Data/' is accepted too); relative to root or absolute
        mesh_pos:   must equal the model's mesh_pos; GT points are shifted by it
        num_points: fixed GT size per sample (None = keep all, then use batch_size=1)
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
                if categories is None or cat in categories:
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