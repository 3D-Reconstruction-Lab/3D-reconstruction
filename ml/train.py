"""train.py - train Pixel2Mesh on the ShapeNetP2M subset, with checkpoints and resume.

V1 baseline command (unchanged defaults):
    PYTHONPATH=. python ml/train.py --data-root /content/data \
        --ellipsoid-dir /content/ellipsoid/ellipsoid \
        --ckpt-dir /content/drive/MyDrive/p2m_runs/run1 \
        --epochs 8 --batch-size 8 --max-minutes 190 --resume

V2 pretrained command:
    PYTHONPATH=. python ml/train.py --data-root /content/data \
        --ellipsoid-dir ml/assets/ellipsoid \
        --ckpt-dir /content/drive/MyDrive/p2m_runs/v2_vgg16_pretrained \
        --encoder vgg16_pretrained \
        --backbone-lr 3e-5 --adapter-lr 1e-4 --head-lr 1e-4 \
        --freeze-encoder-epochs 2 --scheduler cosine \
        --early-stopping-patience 5 --val-split-by-model \
        --epochs 30 --batch-size 8 --resume

Architecture and losses follow Wang et al., "Pixel2Mesh" (ECCV 2018).
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ml.datasets.ellipsoid_topology import load_ellipsoid_topology
from ml.datasets.shapenet_dataset import ShapeNetP2MDataset, split_models_by_id
from ml.losses.p2m_loss import P2MLoss
from ml.models.p2m_model import P2MModel

MESH_POS = (0.0, 0.0, -0.8)


def dense_state(model):
    """State dict without sparse adjacency buffers (rebuilt from the topology)."""
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if not v.is_sparse}


def capture_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(rng_state):
    if not rng_state:
        return
    if rng_state.get("python") is not None:
        random.setstate(rng_state["python"])
    if rng_state.get("numpy") is not None:
        np.random.set_state(rng_state["numpy"])
    if rng_state.get("torch") is not None:
        torch.set_rng_state(rng_state["torch"])
    if rng_state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng_state["cuda"])


def build_optimizer(
    model: P2MModel,
    encoder_type: str,
    lr: float = 1e-4,
    backbone_lr: float = None,
    adapter_lr: float = None,
    head_lr: float = None,
):
    """Build Adam optimizer with optional discriminative learning rates."""
    if encoder_type == "vgg16_pretrained":
        backbone_params = list(model.encoder.backbone_parameters())
        adapter_params = list(model.encoder.adapter_parameters())
        head_params = [
            p for name, p in model.named_parameters()
            if not name.startswith("encoder.") and p.requires_grad
        ]
        # Keep all decoder params in head_params regardless of current requires_grad
        head_params = [
            p for name, p in model.named_parameters()
            if not name.startswith("encoder.")
        ]
        param_groups = [
            {"name": "backbone", "params": backbone_params, "lr": backbone_lr if backbone_lr is not None else lr},
            {"name": "adapters", "params": adapter_params, "lr": adapter_lr if adapter_lr is not None else lr},
            {"name": "graph_decoder", "params": head_params, "lr": head_lr if head_lr is not None else lr},
        ]
        return torch.optim.Adam(param_groups)

    if backbone_lr is not None or head_lr is not None:
        enc_params = [p for name, p in model.named_parameters() if name.startswith("encoder.")]
        head_params = [p for name, p in model.named_parameters() if not name.startswith("encoder.")]
        param_groups = [
            {"name": "encoder", "params": enc_params, "lr": backbone_lr if backbone_lr is not None else lr},
            {"name": "graph_decoder", "params": head_params, "lr": head_lr if head_lr is not None else lr},
        ]
        return torch.optim.Adam(param_groups)

    return torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)


def save_resumable_checkpoint(
    path: Path,
    model: P2MModel,
    optimizer,
    scheduler,
    epoch: int,
    step: int,
    best: float,
    epochs_no_improve: int,
    encoder_type: str,
    pretrained_encoder: bool,
    config: dict,
    split_manifest_hash: str,
    scaler=None,
):
    tmp = path.parent / (path.name + ".tmp")
    torch.save(
        {
            "model": dense_state(model),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler.state_dict() if scaler is not None else None,
            "epoch": epoch,
            "step": step,
            "best": best,
            "epochs_no_improve": epochs_no_improve,
            "encoder_type": encoder_type,
            "pretrained_encoder": pretrained_encoder,
            "config": config,
            "split_manifest_hash": split_manifest_hash,
            "rng_state": capture_rng_state(),
        },
        tmp,
    )
    tmp.replace(path)


def save_inference_checkpoint(path: Path, model: P2MModel, encoder_type: str):
    """Save a weights_only=True-compatible inference checkpoint."""
    tmp = path.parent / (path.name + ".tmp")
    torch.save(
        {
            "model": dense_state(model),
            "encoder_type": encoder_type,
            "mesh_pos": MESH_POS,
        },
        tmp,
    )
    tmp.replace(path)


def forward_with_amp(model: P2MModel, img: torch.Tensor, device: torch.device, use_amp: bool = False) -> dict:
    """Run VGG encoder under autocast when AMP is enabled, keeping graph ops and outputs in FP32."""
    if not use_amp:
        return model(img)

    if img.ndim != 4 or img.shape[1] != 3:
        raise ValueError("Expected image input with shape (B, 3, H, W)")
    if img.shape[-2:] != (224, 224):
        raise ValueError("Pixel2Mesh encoder currently expects 224x224 images")

    amp_dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=True):
        img_feats = model.encoder(img)
    img_feats = [f.float() for f in img_feats]

    batch_size = img.shape[0]
    resolution = img.shape[-2:]
    init_pts = model.init_vertices.unsqueeze(0).expand(batch_size, -1, -1)

    x = model.projection(resolution, img_feats, init_pts)
    x1, x_hidden = model.gcns[0](x)
    x1_up = model.unpooling[0](x1)

    x = model.projection(resolution, img_feats, x1)
    x = torch.cat([x, x_hidden], dim=2)
    x = model.unpooling[0](x)
    x2, x_hidden = model.gcns[1](x)
    x2_up = model.unpooling[1](x2)

    x = model.projection(resolution, img_feats, x2)
    x = torch.cat([x, x_hidden], dim=2)
    x = model.unpooling[1](x)
    x3, _ = model.gcns[2](x)
    if model.gconv_activation:
        x3 = torch.nn.functional.relu(x3)
    x3 = model.final_gconv(x3)

    return {
        "pred_coord": [x1, x2, x3],
        "pred_coord_before_deform": [init_pts, x1_up, x2_up],
    }


@torch.no_grad()
def validate(model, loss_fn, loader, device, use_amp: bool = False):
    model.eval()
    total, cd, n = 0.0, 0.0, 0
    for b in loader:
        img = b["image"].to(device, non_blocking=(device.type == "cuda"))
        pts = b["points"].to(device, non_blocking=(device.type == "cuda")).float()
        nrm = b["normals"].to(device, non_blocking=(device.type == "cuda")).float()
        out = forward_with_amp(model, img, device, use_amp=use_amp)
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

    # V2 opt-in options (defaults preserve V1 baseline exactly)
    ap.add_argument("--encoder", choices=["custom", "vgg16_pretrained"], default="custom")
    ap.add_argument("--no-pretrained-weights", action="store_true",
                    help="Disable ImageNet weights when using vgg16_pretrained (for offline tests only)")
    ap.add_argument("--backbone-lr", type=float, default=None)
    ap.add_argument("--adapter-lr", type=float, default=None)
    ap.add_argument("--head-lr", type=float, default=None)
    ap.add_argument("--freeze-encoder-epochs", type=int, default=0)
    ap.add_argument("--scheduler", choices=["milestone", "cosine"], default="milestone")
    ap.add_argument("--early-stopping-patience", type=int, default=0)
    ap.add_argument("--val-split-by-model", action="store_true",
                    help="Split train_subset.txt by CAD model ID (keeps test_subset.txt untouched)")
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--amp", action="store_true", help="Enable FP16 mixed precision on CUDA (FP32 loss/Chamfer)")
    ap.add_argument("--grad-clip", type=float, default=0.0, help="Max gradient norm (0 = disabled)")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    topology = load_ellipsoid_topology(args.ellipsoid_dir)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    split_manifest_hash = None
    if args.val_split_by_model:
        raw_train = ShapeNetP2MDataset(args.data_root, "train_subset.txt", mesh_pos=MESH_POS,
                                       num_points=args.num_points, train=True)
        raw_test = ShapeNetP2MDataset(args.data_root, "test_subset.txt", mesh_pos=MESH_POS,
                                      num_points=args.num_points, train=False)
        train_models, val_models, _test_models, manifest = split_models_by_id(
            raw_train.samples, raw_test.samples, val_fraction=args.val_fraction, seed=args.seed
        )
        split_manifest_hash = manifest["manifest_hash"]
        (ckpt_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        train_ds = ShapeNetP2MDataset(args.data_root, "train_subset.txt", mesh_pos=MESH_POS,
                                      num_points=args.num_points, train=True, allowed_models=train_models)
        val_ds = ShapeNetP2MDataset(args.data_root, "train_subset.txt", mesh_pos=MESH_POS,
                                    num_points=args.num_points, train=False, allowed_models=val_models)
        print(f"Model-disjoint split (hash={split_manifest_hash[:12]}): "
              f"{manifest['counts']['train_models']} train models ({len(train_ds)} views), "
              f"{manifest['counts']['val_models']} val models ({len(val_ds)} views), "
              f"excluded train/test overlaps={len(manifest['excluded_train_test_overlap_models'])}", flush=True)
    else:
        train_ds = ShapeNetP2MDataset(args.data_root, "train_subset.txt", mesh_pos=MESH_POS,
                                      num_points=args.num_points, train=True)
        val_ds = ShapeNetP2MDataset(args.data_root, "test_subset.txt", mesh_pos=MESH_POS,
                                    num_points=args.num_points, train=False)
        val_idx = np.random.RandomState(0).permutation(len(val_ds))[: args.val_samples].tolist()
        val_ds = Subset(val_ds, val_idx)

    use_cuda = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, drop_last=True, pin_memory=use_cuda,
                              persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=use_cuda,
                            persistent_workers=args.workers > 0)
    print(f"{len(train_ds)} train samples, {len(val_ds)} val samples, "
          f"{len(train_loader)} steps/epoch", flush=True)

    pretrained_encoder = (args.encoder == "vgg16_pretrained") and (not args.no_pretrained_weights)
    model = P2MModel(
        topology,
        mesh_pos=MESH_POS,
        encoder_type=args.encoder,
        pretrained_encoder=pretrained_encoder,
    ).to(device)
    loss_fn = P2MLoss(topology).to(device)
    optimizer = build_optimizer(
        model,
        encoder_type=args.encoder,
        lr=args.lr,
        backbone_lr=args.backbone_lr,
        adapter_lr=args.adapter_lr,
        head_lr=args.head_lr,
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=1e-6)
        if args.scheduler == "cosine"
        else None
    )
    use_amp = bool(args.amp)
    scaler = torch.amp.GradScaler(device.type, enabled=(use_amp and device.type == "cuda"))

    epoch, step, best, epochs_no_improve = 0, 0, float("inf"), 0
    last = ckpt_dir / "last.pt"
    if args.resume and last.exists():
        state = torch.load(last, map_location=device, weights_only=False)
        res = model.load_state_dict(state["model"], strict=False)
        print("unexpected keys (should be empty):", res.unexpected_keys)
        optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None and state.get("scheduler") is not None:
            scheduler.load_state_dict(state["scheduler"])
        if state.get("scaler") is not None:
            scaler.load_state_dict(state["scaler"])
        epoch = state["epoch"]
        step = state["step"]
        best = state["best"]
        epochs_no_improve = state.get("epochs_no_improve", 0)
        restore_rng_state(state.get("rng_state"))
        print(f"resumed: epoch {epoch}, step {step}, best val_cd {best:.6f}", flush=True)

    config_dict = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}

    log = ckpt_dir / "log.csv"
    if not log.exists():
        log.write_text("epoch,step,train_loss,val_loss,val_cd,lr,minutes\n")

    milestone = int(0.8 * args.epochs)   # V1 decay lr by 3x for the last 20% of epochs
    t0 = time.time()
    deadline = t0 + args.max_minutes * 60 if args.max_minutes else None
    stop = False

    while epoch < args.epochs and not stop:
        # Freeze/unfreeze backbone according to epoch schedule
        if args.freeze_encoder_epochs > 0 and hasattr(model.encoder, "freeze_backbone"):
            if epoch < args.freeze_encoder_epochs:
                model.encoder.freeze_backbone()
            else:
                model.encoder.unfreeze_backbone()

        if scheduler is None:
            lr_mult = 1 / 3 if epoch >= milestone else 1.0
            for g in optimizer.param_groups:
                base_lr = g.get("initial_lr", g["lr"])
                g.setdefault("initial_lr", base_lr)
                g["lr"] = base_lr * lr_mult

        model.train()
        run_loss, run_n, tick = 0.0, 0, time.time()
        for b in train_loader:
            img = b["image"].to(device, non_blocking=use_cuda)
            pts = b["points"].to(device, non_blocking=use_cuda).float()
            nrm = b["normals"].to(device, non_blocking=use_cuda).float()
            out = forward_with_amp(model, img, device, use_amp=use_amp)
            losses = loss_fn(out, pts, nrm)
            if not torch.isfinite(losses["total"]):
                raise RuntimeError(f"non-finite loss at step {step}; last.pt is still safe")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(losses["total"]).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            step += 1
            run_loss += losses["total"].item()
            run_n += 1
            if step % 50 == 0:
                print(f"epoch {epoch} step {step} loss {run_loss / run_n:.5f} "
                      f"chamfer {losses['chamfer'].item():.5f} "
                      f"{(time.time() - tick) / 50:.3f}s/step", flush=True)
                tick = time.time()
            if (args.max_steps and step >= args.max_steps) or (deadline and time.time() > deadline):
                stop = True
                break
        if stop:
            print(f"Stopped mid-epoch before epoch {epoch + 1} completed; "
                  f"preserving last epoch-boundary checkpoint at epoch {epoch}.", flush=True)
            break

        val_loss, val_cd = validate(model, loss_fn, val_loader, device, use_amp=use_amp)
        epoch += 1
        if scheduler is not None:
            scheduler.step()

        if val_cd < best:
            best = val_cd
            epochs_no_improve = 0
            save_resumable_checkpoint(
                ckpt_dir / "best.pt", model, optimizer, scheduler,
                epoch, step, best, epochs_no_improve,
                args.encoder, pretrained_encoder, config_dict, split_manifest_hash,
                scaler=scaler,
            )
            save_inference_checkpoint(ckpt_dir / "best_inference.pt", model, args.encoder)
        else:
            epochs_no_improve += 1

        save_resumable_checkpoint(
            ckpt_dir / "last.pt", model, optimizer, scheduler,
            epoch, step, best, epochs_no_improve,
            args.encoder, pretrained_encoder, config_dict, split_manifest_hash,
            scaler=scaler,
        )

        cur_lr = optimizer.param_groups[-1]["lr"]
        mins = (time.time() - t0) / 60
        with open(log, "a") as f:
            f.write(f"{epoch},{step},{run_loss / max(run_n, 1):.6f},{val_loss:.6f},"
                    f"{val_cd:.6f},{cur_lr},{mins:.1f}\n")
        print(f"== epoch {epoch} done: val_loss {val_loss:.5f} val_cd {val_cd:.6f} "
              f"best {best:.6f} ({mins:.1f} min)", flush=True)

        if args.early_stopping_patience > 0 and epochs_no_improve >= args.early_stopping_patience:
            print(f"Early stopping triggered after {epochs_no_improve} epochs without val_cd improvement.", flush=True)
            break


if __name__ == "__main__":
    main()
