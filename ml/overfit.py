"""overfit.py - can the full model + loss fit ONE training sample?

A sanity gate, not training. Run from the repo root:
    PYTHONPATH=. python ml/overfit.py --data-root /content/data \
        --ellipsoid-dir /content/ellipsoid --category 02958343 --steps 400

Architecture and losses follow Wang et al., "Pixel2Mesh" (ECCV 2018).
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ml.datasets.ellipsoid_topology import load_ellipsoid_topology
from ml.datasets.shapenet_dataset import IMAGENET_MEAN, IMAGENET_STD, ShapeNetP2MDataset
from ml.losses.p2m_loss import P2MLoss
from ml.models.p2m_model import P2MModel

MESH_POS = (0.0, 0.0, -0.8)
CAM_F, CAM_C = 248.0, 111.5


def project(points_cam):
    """Camera-space (N, 3) -> pixel coords in the 224x224 image (same formula as GProjection)."""
    x, y, z = points_cam[:, 0], points_cam[:, 1], points_cam[:, 2]
    return -CAM_F * x / z + CAM_C, CAM_F * y / z + CAM_C


def write_obj(path, vertices, faces):
    with open(path, "w") as f:
        for v in vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for tri in faces:
            f.write(f"f {tri[0] + 1} {tri[1] + 1} {tri[2] + 1}\n")


def squared_chamfer(pred, gt):
    """Bidirectional squared Chamfer for two (N, 3) / (M, 3) tensors."""
    d = torch.cdist(pred, gt, compute_mode="donot_use_mm_for_euclid_dist").square()
    return (d.min(dim=1).values.mean() + d.min(dim=0).values.mean()).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--list", default="train_subset.txt")
    ap.add_argument("--ellipsoid-dir", required=True)
    ap.add_argument("--category", default="02958343")
    ap.add_argument("--view", default="00.dat")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--hidden-dim", type=int, default=192)
    ap.add_argument("--num-blocks", type=int, default=6)
    ap.add_argument("--out", default="/content/overfit_out")
    args = ap.parse_args()

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    topology = load_ellipsoid_topology(args.ellipsoid_dir)
    ds = ShapeNetP2MDataset(args.data_root, args.list, mesh_pos=MESH_POS, num_points=4096,
                            categories=[args.category], train=False)
    idx = next((i for i, s in enumerate(ds.samples) if s[2] == args.view), 0)
    sample = ds[idx]
    print("sample:", ds.samples[idx])

    image = sample["image"][None].to(device)
    gt_points = sample["points"][None].to(device)
    gt_normals = sample["normals"][None].to(device)

    model = P2MModel(topology, hidden_dim=args.hidden_dim, num_blocks=args.num_blocks,
                     mesh_pos=MESH_POS).to(device)
    loss_fn = P2MLoss(topology).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable parameters: {sum(p.numel() for p in params):,}")
    optimizer = torch.optim.Adam(params, lr=args.lr)

    mesh_pos = np.array(MESH_POS, dtype=np.float32)
    init_cam = model.init_vertices.detach().cpu().numpy() + mesh_pos

    history = []
    t0 = time.time()
    for step in range(args.steps + 1):
        out = model(image)
        losses = loss_fn(out, gt_points, gt_normals)
        optimizer.zero_grad()
        losses["total"].backward()
        gnorm = torch.nn.utils.clip_grad_norm_(params, max_norm=float("inf")).item()  # measures, never clips
        row = {"step": step, **{k: v.item() for k, v in losses.items()}, "grad_norm": gnorm}
        history.append(row)
        if not np.isfinite(row["total"]) or not np.isfinite(gnorm):
            print("NON-FINITE loss or gradient at step", step, row)
            break
        if step % 20 == 0:
            print("  ".join([f"step={step}"] + [f"{k}={v:.4g}" for k, v in row.items() if k != "step"]))
        if step < args.steps:
            optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
        print(f"{(time.time() - t0) / len(history):.3f} s/step, "
              f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    pred = out["pred_coord"][2][0].detach()                      # last forward = final weights
    pred_cam = pred.cpu().numpy() + mesh_pos
    gt_cam = sample["points"].numpy() + mesh_pos
    print(f"stage-3 squared Chamfer at the end: {squared_chamfer(pred, sample['points'].to(device)):.6f}")
    print(f"summed Chamfer loss, step 0 -> last: {history[0]['chamfer']:.5f} -> {history[-1]['chamfer']:.5f}")

    # plots and files
    steps = [h["step"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].semilogy(steps, [h["total"] for h in history], label="total")
    ax[0].semilogy(steps, [h["chamfer"] for h in history], label="chamfer (3 stages)")
    ax[0].set_xlabel("step"); ax[0].set_title("loss"); ax[0].legend()
    ax[1].semilogy(steps, [h["grad_norm"] for h in history])
    ax[1].set_xlabel("step"); ax[1].set_title("gradient norm")
    fig.savefig(out_dir / "loss_curve.png", dpi=120, bbox_inches="tight")

    img = np.clip(sample["image"].numpy().transpose(1, 2, 0) * IMAGENET_STD + IMAGENET_MEAN, 0, 1)
    fig, ax = plt.subplots(1, 4, figsize=(20, 5))
    for a, (title, verts, color) in zip(ax[:2], [("start: template (green)", init_cam, "g"),
                                                 ("end: prediction (blue)", pred_cam, "b")]):
        a.imshow(img)
        a.scatter(*project(gt_cam), s=0.5, c="r", alpha=0.3)
        a.scatter(*project(verts), s=4, c=color)
        a.set_title(title + ", GT red")
        a.set_xlim(0, 224); a.set_ylim(224, 0); a.axis("off")
    ax[2].scatter(gt_cam[:, 0], gt_cam[:, 1], s=0.5, c="r", alpha=0.3)
    ax[2].scatter(pred_cam[:, 0], pred_cam[:, 1], s=2, c="b")
    ax[2].set_title("front view (x, y)"); ax[2].set_aspect("equal")
    ax[3].scatter(gt_cam[:, 0], gt_cam[:, 2], s=0.5, c="r", alpha=0.3)
    ax[3].scatter(pred_cam[:, 0], pred_cam[:, 2], s=2, c="b")
    ax[3].set_title("top view (x, z)"); ax[3].set_aspect("equal")
    fig.savefig(out_dir / "overfit_result.png", dpi=110, bbox_inches="tight")

    from ml.inference import consistent_faces
    template_v3 = model.unpooling[1](model.unpooling[0](model.init_vertices[None]))[0].cpu().numpy()
    clean_faces = consistent_faces(template_v3, topology["stages"][2]["faces"])
    write_obj(out_dir / "pred.obj", pred_cam, clean_faces)
    np.savetxt(out_dir / "gt_points.xyz", gt_cam)
    (out_dir / "history.json").write_text(json.dumps(history))
    print("saved to", out_dir)


if __name__ == "__main__":
    main()