"""Inference wrapper for the trained Pixel2Mesh model."""
import numpy as np
import torch
import trimesh
from PIL import Image
from skimage import transform

from ml.datasets.ellipsoid_topology import load_ellipsoid_topology
from ml.datasets.shapenet_dataset import IMAGENET_MEAN, IMAGENET_STD
from ml.models.p2m_model import P2MModel

MESH_POS = (0.0, 0.0, -0.8)


def consistent_faces(vertices, faces):
    """Enforces consistent outward-facing face winding on the convex template once."""
    m = trimesh.Trimesh(vertices, faces, process=False)
    trimesh.repair.fix_winding(m)  # topological: neighbours agree
    c = m.vertices.mean(0)
    outward = lambda: float(((m.face_normals * (m.triangles_center - c)).sum(1) > 0).mean())
    if outward() < 0.5:
        m.faces = m.faces[:, ::-1]  # global orientation decided on the convex template
    assert outward() > 0.99, f"winding fix failed: outward fraction = {outward():.3f}"
    return np.asarray(m.faces, dtype=np.int64)


class P2MPredictor:
    def __init__(self, weights_path, ellipsoid_dir, device=None, encoder_type=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        topo = load_ellipsoid_topology(ellipsoid_dir)

        ckpt = torch.load(weights_path, map_location=self.device, weights_only=True)
        if isinstance(ckpt, dict) and "model" in ckpt:  # best.pt / last.pt / best_inference.pt
            ckpt_encoder_type = ckpt.get("encoder_type", "custom")
            state = ckpt["model"]
        else:
            ckpt_encoder_type = "custom"
            state = ckpt

        self.encoder_type = encoder_type or ckpt_encoder_type
        self.model = P2MModel(
            topo,
            mesh_pos=MESH_POS,
            encoder_type=self.encoder_type,
            pretrained_encoder=False,
        ).to(self.device)

        # Decide consistent face orientation ONCE per stage on the true convex template meshes
        t1 = self.model.init_vertices[None]
        t2 = self.model.unpooling[0](t1)
        t3 = self.model.unpooling[1](t2)
        self.stage_faces = [
            consistent_faces(t[0].cpu().numpy(), topo["stages"][i]["faces"])
            for i, t in enumerate((t1, t2, t3))
        ]
        self.faces = self.stage_faces[2]

        res = self.model.load_state_dict(state, strict=False)
        bad = [k for k in res.missing_keys if "adjacency" not in k]
        if bad or res.unexpected_keys:
            raise RuntimeError(f"Weights don't match model. missing={bad}, unexpected={res.unexpected_keys}")
        self.model.eval()

    @staticmethod
    def preprocess(image: Image.Image, size: int = 224) -> torch.Tensor:
        img = np.asarray(image.convert("RGBA"), dtype=np.float32) / 255.0
        alpha = img[..., 3:4]
        rgb = img[..., :3] * alpha + (1.0 - alpha)  # composite on white
        h, w = rgb.shape[:2]
        s = max(h, w)  # pad to square, no stretching
        canvas = np.ones((s, s, 3), dtype=np.float32)
        y0, x0 = (s - h) // 2, (s - w) // 2
        canvas[y0:y0 + h, x0:x0 + w] = rgb
        out = transform.resize(canvas, (size, size), anti_aliasing=True).astype(np.float32)
        out = (out - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(out.transpose(2, 0, 1).copy())

    @torch.no_grad()
    def predict_stages(self, image: Image.Image):
        """Returns [(verts_1, faces_1), (verts_2, faces_2), (verts_3, faces_3)] from one forward pass."""
        x = self.preprocess(image)[None].to(self.device)
        coords = self.model(x)["pred_coord"]
        return [
            (coords[i][0].cpu().numpy(), self.stage_faces[i])
            for i in range(3)
        ]

    @torch.no_grad()
    def predict(self, image: Image.Image):
        """Returns (vertices (2466, 3) float32, faces (4928, 3) int64)."""
        return self.predict_stages(image)[2]
