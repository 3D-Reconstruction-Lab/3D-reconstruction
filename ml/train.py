"""train.py - train Pixel2Mesh on the ShapeNetP2M subset, with checkpoints and resume.

Run from the repo root:
    PYTHONPATH=. python ml/train.py --data-root /content/data \
        --ellipsoid-dir /content/ellipsoid/ellipsoid \
        --ckpt-dir /content/drive/MyDrive/p2m_runs/run1 \
        --epochs 8 --batch-size 8 --max-minutes 190 --resume

Architecture and losses follow Wang et al., "Pixel2Mesh" (ECCV 2018).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ml.datasets.ellipsoid_topology import load_ellipsoid_topology
from ml.datasets.shapenet_dataset import ShapeNetP2MDataset
from ml.losses.p2m_loss import P2MLoss
from ml.models.p2m_model import P2MModel

MESH_POS = (0.0, 0.0, -0.8)


def dense_state(model):
    """State dict without sparse adjacency buffers (rebuilt from the topology)."""
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if not v.is_sparse}


@torch.no_grad()
def validate(model, loss_fn, loader, device):
    model.eval()
    total, cd, n = 0.0, 0.0, 0
    for b in loader:
        img = b["image"].to(device)
        pts, nrm = b["points"].to(device), b["normals"].to(device)
        out = model(img)
        total += loss_fn(out, pts, nrm)["total"].item() * len(img)
        d = torch.cdist(out["pred_coord"][2], pts,
                        compute_mode="donot_use_mm_for_euclid_dist").square()
        cd += (d.min(2).values.mean(1) + d.min(1).values.mean(1)).sum().item()
        n += len(img)
    model.train()
    return total / n, cd / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--ellipsoid-dir", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--num-points", type=int, default=4096)
    ap.add_argument("--val-samples", type=int, default=240)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=None)   # for timing runs
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    topology = load_ellipsoid_topology(args.ellipsoid_dir)

    train_ds = ShapeNetP2MDataset(args.data_root, "train_subset.txt", mesh_pos=MESH_POS,
                                  num_points=args.num_points, train=True)
    val_ds = ShapeNetP2MDataset(args.data_root, "test_subset.txt", mesh_pos=MESH_POS,
                                num_points=args.num_points, train=False)
    # fixed random validation subset (the list is sorted by category, so don't take the first N)
    val_idx = np.random.RandomState(0).permutation(len(val_ds))[: args.val_samples].tolist()
    val_ds = Subset(val_ds, val_idx)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, drop_last=True, pin_memory=True,
                              persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers)
    print(f"{len(train_ds)} train samples, {len(val_ds)} val samples, "
          f"{len(train_loader)} steps/epoch", flush=True)

    model = P2MModel(topology, mesh_pos=MESH_POS).to(device)
    loss_fn = P2MLoss(topology).to(device)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    epoch, step, best = 0, 0, float("inf")
    last = ckpt_dir / "last.pt"
    if args.resume and last.exists():
        state = torch.load(last, map_location=device, weights_only=True)
        res = model.load_state_dict(state["model"], strict=False)
        print("unexpected keys (should be empty):", res.unexpected_keys)  # missing 'adjacency' is expected
        optimizer.load_state_dict(state["optimizer"])
        epoch, step, best = state["epoch"], state["step"], state["best"]
        print(f"resumed: epoch {epoch}, step {step}, best val_cd {best:.6f}", flush=True)

    def save(name):
        tmp = ckpt_dir / (name + ".tmp")
        torch.save({"model": dense_state(model), "optimizer": optimizer.state_dict(),
                    "epoch": epoch, "step": step, "best": best}, tmp)
        tmp.replace(ckpt_dir / name)   # atomic: a cut-off write can't corrupt the old file

    log = ckpt_dir / "log.csv"
    if not log.exists():
        log.write_text("epoch,step,train_loss,val_loss,val_cd,lr,minutes\n")

    milestone = int(0.8 * args.epochs)   # decay lr by 3x for the last 20% of epochs
    t0 = time.time()
    deadline = t0 + args.max_minutes * 60 if args.max_minutes else None
    stop = False
    model.train()
    while epoch < args.epochs and not stop:
        lr = args.lr * (1 / 3 if epoch >= milestone else 1.0)
        for g in optimizer.param_groups:
            g["lr"] = lr
        run_loss, run_n, tick = 0.0, 0, time.time()
        for b in train_loader:
            img = b["image"].to(device, non_blocking=True)
            pts = b["points"].to(device, non_blocking=True)
            nrm = b["normals"].to(device, non_blocking=True)
            losses = loss_fn(model(img), pts, nrm)
            if not torch.isfinite(losses["total"]):
                raise RuntimeError(f"non-finite loss at step {step}; last.pt is still safe")
            optimizer.zero_grad(set_to_none=True)
            losses["total"].backward()
            optimizer.step()
            step += 1
            run_loss += losses["total"].item()
            run_n += 1
            if step % 50 == 0:
                print(f"epoch {epoch} step {step} loss {run_loss / run_n:.5f} "
                      f"chamfer {losses['chamfer'].item():.5f} "
                      f"{(time.time() - tick) / 50:.3f}s/step", flush=True)
                tick = time.time()
            if step % args.save_every == 0:
                save("last.pt")
            if (args.max_steps and step >= args.max_steps) or (deadline and time.time() > deadline):
                stop = True
                break
        if stop:
            break
        val_loss, val_cd = validate(model, loss_fn, val_loader, device)
        epoch += 1
        if val_cd < best:
            best = val_cd
            save("best.pt")
        save("last.pt")
        mins = (time.time() - t0) / 60
        with open(log, "a") as f:
            f.write(f"{epoch},{step},{run_loss / max(run_n, 1):.6f},{val_loss:.6f},"
                    f"{val_cd:.6f},{lr},{mins:.1f}\n")
        print(f"== epoch {epoch} done: val_loss {val_loss:.5f} val_cd {val_cd:.6f} "
              f"({mins:.1f} min)", flush=True)

    if stop:
        save("last.pt")
        print("stopped early (time or step limit). Continue later with --resume.", flush=True)


if __name__ == "__main__":
    main()