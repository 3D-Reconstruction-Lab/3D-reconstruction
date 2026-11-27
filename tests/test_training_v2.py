"""Offline unit & integration tests for Pixel2Mesh V2 training and inference upgrades."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ml.datasets.ellipsoid_topology import load_ellipsoid_topology
from ml.datasets.shapenet_dataset import split_models_by_id
from ml.inference import P2MPredictor
from ml.losses.p2m_loss import P2MLoss
from ml.models.p2m_model import P2MModel
from ml.models.vgg_encoder import VGG16P2M, VGG16PretrainedP2M
from ml.train import (
    build_optimizer,
    restore_rng_state,
    save_inference_checkpoint,
    save_resumable_checkpoint,
)

ELLIPSOID_DIR = Path("ml/assets/ellipsoid")


def test_1_and_2_both_encoders_feature_shapes_and_960_channels():
    x = torch.randn(2, 3, 224, 224)
    expected = [(2, 64, 56, 56), (2, 128, 28, 28), (2, 256, 14, 14), (2, 512, 7, 7)]

    custom = VGG16P2M()
    feats_custom = custom(x)
    assert [tuple(f.shape) for f in feats_custom] == expected
    assert custom.features_dim == 960
    assert sum(f.shape[1] for f in feats_custom) == 960

    pretrained = VGG16PretrainedP2M(pretrained=False)
    feats_pre = pretrained(x)
    assert [tuple(f.shape) for f in feats_pre] == expected
    assert pretrained.features_dim == 960
    assert sum(f.shape[1] for f in feats_pre) == 960


def test_3_model_outputs_156_618_2466_vertices():
    topo = load_ellipsoid_topology(ELLIPSOID_DIR)
    x = torch.randn(1, 3, 224, 224)

    for enc in ("custom", "vgg16_pretrained"):
        model = P2MModel(topo, encoder_type=enc, pretrained_encoder=False)
        model.eval()
        with torch.no_grad():
            out = model(x)
        assert [tuple(c.shape) for c in out["pred_coord"]] == [
            (1, 156, 3),
            (1, 618, 3),
            (1, 2466, 3),
        ]


def test_4_5_6_gradients_freeze_unfreeze_and_optimizer_groups():
    topo = load_ellipsoid_topology(ELLIPSOID_DIR)
    model = P2MModel(topo, encoder_type="vgg16_pretrained", pretrained_encoder=False)
    loss_fn = P2MLoss(topo)

    opt = build_optimizer(
        model,
        encoder_type="vgg16_pretrained",
        backbone_lr=3e-5,
        adapter_lr=1e-4,
        head_lr=2e-4,
    )
    assert len(opt.param_groups) == 3
    assert [g["name"] for g in opt.param_groups] == ["backbone", "adapters", "graph_decoder"]
    assert [g["lr"] for g in opt.param_groups] == [3e-5, 1e-4, 2e-4]

    backbone_set = {id(p) for p in model.encoder.backbone_parameters()}
    adapter_set = {id(p) for p in model.encoder.adapter_parameters()}
    head_set = {id(p) for n, p in model.named_parameters() if not n.startswith("encoder.")}
    assert {id(p) for p in opt.param_groups[0]["params"]} == backbone_set
    assert {id(p) for p in opt.param_groups[1]["params"]} == adapter_set
    assert {id(p) for p in opt.param_groups[2]["params"]} == head_set
    assert backbone_set.isdisjoint(adapter_set)
    assert backbone_set.isdisjoint(head_set)
    assert adapter_set.isdisjoint(head_set)

    x = torch.randn(1, 3, 224, 224)
    gt_pts = torch.randn(1, 128, 3)
    gt_nrm = torch.randn(1, 128, 3)

    # Phase 1: frozen backbone
    model.encoder.freeze_backbone()
    assert all(not p.requires_grad for p in model.encoder.backbone_parameters())
    assert all(p.requires_grad for p in model.encoder.adapter_parameters())

    opt.zero_grad()
    losses = loss_fn(model(x), gt_pts, gt_nrm)
    losses["total"].backward()

    assert all(p.grad is None for p in model.encoder.backbone_parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.adapter_parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in opt.param_groups[2]["params"])

    # Phase 2: unfrozen backbone
    model.encoder.unfreeze_backbone()
    assert all(p.requires_grad for p in model.encoder.backbone_parameters())
    opt.zero_grad()
    losses2 = loss_fn(model(x), gt_pts, gt_nrm)
    losses2["total"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.backbone_parameters())


def test_7_train_val_test_cad_model_overlap_is_zero():
    train_samples = []
    test_samples = []
    for cat in ("02691156", "02958343", "03001627"):
        for m in range(20):
            for v in ("00.dat", "01.dat"):
                train_samples.append((cat, f"m_{m:02d}", v))
        # Model m_00 intentionally overlaps with train_samples to verify exclusion
        for m in (0, 100, 101, 102):
            for v in ("00.dat", "02.dat"):
                test_samples.append((cat, f"m_{m:02d}", v))

    tr_models, va_models, te_models, manifest = split_models_by_id(
        train_samples, test_samples, val_fraction=0.1, seed=42
    )
    assert len(tr_models & va_models) == 0
    assert len(tr_models & te_models) == 0
    assert len(va_models & te_models) == 0
    assert len(manifest["excluded_train_test_overlap_models"]) == 3
    assert len(manifest["manifest_hash"]) == 64


def test_8_and_9_v2_checkpoint_save_reload_and_inference(tmp_path):
    topo = load_ellipsoid_topology(ELLIPSOID_DIR)
    model = P2MModel(topo, encoder_type="vgg16_pretrained", pretrained_encoder=False)
    opt = build_optimizer(model, "vgg16_pretrained", backbone_lr=3e-5, adapter_lr=1e-4, head_lr=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
    sched.step()

    resumable_path = tmp_path / "last.pt"
    inf_path = tmp_path / "best_inference.pt"

    save_resumable_checkpoint(
        resumable_path,
        model=model,
        optimizer=opt,
        scheduler=sched,
        epoch=2,
        step=50,
        best=0.00045,
        epochs_no_improve=1,
        encoder_type="vgg16_pretrained",
        pretrained_encoder=False,
        config={"epochs": 10, "encoder": "vgg16_pretrained"},
        split_manifest_hash="abc123",
    )
    save_inference_checkpoint(inf_path, model=model, encoder_type="vgg16_pretrained")

    # Verify resumable checkpoint fields & restore
    ckpt = torch.load(resumable_path, map_location="cpu", weights_only=False)
    assert ckpt["epoch"] == 2
    assert ckpt["step"] == 50
    assert ckpt["best"] == 0.00045
    assert ckpt["encoder_type"] == "vgg16_pretrained"
    assert ckpt["split_manifest_hash"] == "abc123"
    assert "rng_state" in ckpt and "torch" in ckpt["rng_state"]

    model2 = P2MModel(topo, encoder_type=ckpt["encoder_type"], pretrained_encoder=False)
    res = model2.load_state_dict(ckpt["model"], strict=False)
    assert [k for k in res.missing_keys if "adjacency" not in k] == []
    assert res.unexpected_keys == []
    opt2 = build_optimizer(model2, "vgg16_pretrained", backbone_lr=3e-5, adapter_lr=1e-4, head_lr=1e-4)
    opt2.load_state_dict(ckpt["optimizer"])
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=10)
    sched2.load_state_dict(ckpt["scheduler"])
    restore_rng_state(ckpt["rng_state"])

    # Verify weights_only=True inference checkpoint & P2MPredictor equivalence
    predictor = P2MPredictor(inf_path, ELLIPSOID_DIR, device="cpu")
    assert predictor.encoder_type == "vgg16_pretrained"

    img = Image.open("backend/static/presets/chair-modern.png")
    verts_pred, faces_pred = predictor.predict(img)
    assert verts_pred.shape == (2466, 3)
    assert faces_pred.shape == (4928, 3)
    assert np.all(np.isfinite(verts_pred))

    model.eval()
    with torch.no_grad():
        verts_ref = model(predictor.preprocess(img)[None])["pred_coord"][2][0].cpu().numpy()
    assert np.allclose(verts_pred, verts_ref, atol=1e-6)


def test_10_v1_checkpoint_still_loads_and_predicts():
    img = Image.open("backend/static/presets/chair-modern.png")
    for v1_path in ("ml/weights/p2m_best_model_only.pt", "ml/weights/best.pt"):
        if Path(v1_path).exists():
            pred = P2MPredictor(v1_path, ELLIPSOID_DIR, device="cpu")
            assert pred.encoder_type == "custom"
            verts, faces = pred.predict(img)
            assert verts.shape == (2466, 3)
            assert faces.shape == (4928, 3)
            assert np.all(np.isfinite(verts))
