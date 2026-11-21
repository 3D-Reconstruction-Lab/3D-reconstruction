"""Inference wrapper for the trained Pixel2Mesh model."""
import numpy as np
import torch
from PIL import Image
from skimage import transform

from ml.datasets.ellipsoid_topology import load_ellipsoid_topology
from ml.datasets.shapenet_dataset import IMAGENET_MEAN, IMAGENET_STD
from ml.models.p2m_model import P2MModel

MESH_POS = (0.0, 0.0, -0.8)


class P2MPredictor:
    def __init__(self, weights_path, ellipsoid_dir, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        topo = load_ellipsoid_topology(ellipsoid_dir)
        self.faces = topo["stages"][2]["faces"].astype(np.int64)          # (4928, 3)
        self.model = P2MModel(topo, mesh_pos=MESH_POS).to(self.device)

        state = torch.load(weights_path, map_location=self.device, weights_only=True)
        if "model" in state:                                               # best.pt / last.pt
            state = state["model"]
        res = self.model.load_state_dict(state, strict=False)
        # adjacency buffers are rebuilt from the topology, so they are expected to be "missing"
        bad = [k for k in res.missing_keys if "adjacency" not in k]
        if bad or res.unexpected_keys:
            raise RuntimeError(f"Weights don't match model. missing={bad}, unexpected={res.unexpected_keys}")
        self.model.eval()

    @staticmethod
    def preprocess(image: Image.Image, size: int = 224) -> torch.Tensor:
        img = np.asarray(image.convert("RGBA"), dtype=np.float32) / 255.0
        alpha = img[..., 3:4]
        rgb = img[..., :3] * alpha + (1.0 - alpha)                         # composite on white
        h, w = rgb.shape[:2]
        s = max(h, w)                                                      # pad to square, no stretching
        canvas = np.ones((s, s, 3), dtype=np.float32)
        y0, x0 = (s - h) // 2, (s - w) // 2
        canvas[y0:y0 + h, x0:x0 + w] = rgb
        out = transform.resize(canvas, (size, size), anti_aliasing=True).astype(np.float32)
        out = (out - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(out.transpose(2, 0, 1).copy())

    @torch.no_grad()
    def predict(self, image: Image.Image):
        """Returns (vertices (2466, 3) float32, faces (4928, 3) int64), y-up, centered on the origin."""
        x = self.preprocess(image)[None].to(self.device)
        verts = self.model(x)["pred_coord"][2][0].cpu().numpy()
        return verts, self.faces