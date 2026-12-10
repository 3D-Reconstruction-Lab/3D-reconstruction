import logging
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import trimesh
from PIL import Image
from skimage import transform as sk_transform
from starlette.concurrency import run_in_threadpool

from backend.app.core.config import settings
from backend.app.services.mesh_export import export_mesh_files
from ml.datasets.shapenet_dataset import load_dat
from ml.evaluate_samples import train_py_chamfer_distance
from ml.framing import FramingError, load_framing, normalize_photo
from ml.inference import MESH_POS, P2MPredictor

logger = logging.getLogger(__name__)


def _compute_actual_chamfer_if_gt_exists(raw_verts: np.ndarray, preset_id: Optional[str]) -> Optional[float]:
    """Compute actual Chamfer Distance (train.py convention) only if a GT point cloud file exists on disk."""
    if not preset_id:
        return None
    dat_path = settings.PRESETS_DIR / f"{preset_id}.dat"
    xyz_path = settings.PRESETS_DIR / f"{preset_id}.xyz"

    if dat_path.exists():
        gt_points = load_dat(dat_path)[:, :3] - np.asarray(MESH_POS, dtype=np.float32)
    elif xyz_path.exists():
        gt_points = np.loadtxt(xyz_path, dtype=np.float32)
        if gt_points.ndim == 1:
            gt_points = gt_points[None, :]
    else:
        return None

    return train_py_chamfer_distance(raw_verts, gt_points)


def _render_unnormalized_224(image: Image.Image, size: int = 224) -> Image.Image:
    """Replicate P2MPredictor.preprocess visual steps (composite on white, pad square, resize 224x224)."""
    img = np.asarray(image.convert("RGBA"), dtype=np.float32) / 255.0
    alpha = img[..., 3:4]
    rgb = img[..., :3] * alpha + (1.0 - alpha)
    h, w = rgb.shape[:2]
    s = max(h, w)
    canvas = np.ones((s, s, 3), dtype=np.float32)
    y0, x0 = (s - h) // 2, (s - w) // 2
    canvas[y0 : y0 + h, x0 : x0 + w] = rgb
    out = sk_transform.resize(canvas, (size, size), anti_aliasing=True)
    return Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8), mode="RGB")


class ReconstructionService:
    def __init__(self):
        self.predictor: Optional[P2MPredictor] = None
        self.framing: Optional[dict] = None
        self.jobs_db: Dict[str, Dict[str, Any]] = {}
        self._init_predictor()
        self._init_framing()

    def _init_predictor(self):
        weights_path = settings.DEFAULT_WEIGHTS_PATH
        ellipsoid_dir = settings.ELLIPSOID_DIR

        if not weights_path.exists():
            raise RuntimeError(
                f"[P2M Service] Model weights file not found at: {weights_path}. "
                f"Please ensure ml/weights/p2m_best_model_only.pt or best.pt is present "
                f"or set the P2M_WEIGHTS_PATH environment variable."
            )

        if not ellipsoid_dir.exists():
            raise RuntimeError(
                f"[P2M Service] Ellipsoid assets directory not found at: {ellipsoid_dir}. "
                f"Please ensure ml/assets/ellipsoid exists with info_ellipsoid.dat and face*.obj "
                f"or set the P2M_ELLIPSOID_DIR environment variable."
            )

        print(f"[P2M Service] Loading P2MPredictor with weights from {weights_path} and ellipsoid from {ellipsoid_dir}...")
        self.predictor = P2MPredictor(
            weights_path=str(weights_path),
            ellipsoid_dir=str(ellipsoid_dir),
        )
        print(f"[P2M Service] P2MPredictor initialized successfully on device: {self.predictor.device}")

    def _init_framing(self):
        self.framing = load_framing(settings.FRAMING_PATH)
        if self.framing is None:
            msg = (
                f"[P2M Service] WARNING: Framing calibration file not found at {settings.FRAMING_PATH}. "
                "Input auto-framing normalization is disabled (normalization.available = false). "
                "Run ml/calibrate_framing.py to generate it."
            )
            logger.warning(msg)
            print(msg)
        else:
            print(f"[P2M Service] Framing calibration loaded from {settings.FRAMING_PATH} (fraction={self.framing.get('fraction'):.3f})")

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self.jobs_db.get(job_id)

    def update_job_status(self, job_id: str, approval_status: str, remarks: Optional[str] = None):
        if job_id in self.jobs_db:
            self.jobs_db[job_id]["approval_status"] = approval_status
            if remarks:
                self.jobs_db[job_id]["remarks"] = remarks
            return self.jobs_db[job_id]
        return None

    def _process_and_predict_sync(
        self,
        image_path: Path,
        preset_id: Optional[str],
        normalize: bool,
        category: Optional[str] = None,
    ):
        """Run optional auto-framing normalization and Pixel2Mesh prediction in a worker thread."""
        img_pil = Image.open(image_path)
        framing_available = self.framing is not None

        if preset_id:
            norm_info = {
                "available": framing_available,
                "applied": False,
                "reason": "in-distribution render",
                "warnings": [],
                "bbox": None,
                "scale": None,
            }
            model_input_img = _render_unnormalized_224(img_pil, size=224)
            predict_input = img_pil
        elif not framing_available:
            norm_info = {
                "available": False,
                "applied": False,
                "reason": "framing calibration not available",
                "warnings": [],
                "bbox": None,
                "scale": None,
            }
            model_input_img = _render_unnormalized_224(img_pil, size=224)
            predict_input = img_pil
        elif not normalize or not settings.NORMALIZE_UPLOADS:
            norm_info = {
                "available": True,
                "applied": False,
                "reason": "disabled by user" if not normalize else "disabled by server config",
                "warnings": [],
                "bbox": None,
                "scale": None,
            }
            model_input_img = _render_unnormalized_224(img_pil, size=224)
            predict_input = img_pil
        else:
            norm_img, info = normalize_photo(
                img_pil,
                self.framing,
                size=224,
                bg_threshold=settings.FRAMING_BG_THRESHOLD,
                use_rembg=settings.USE_REMBG,
                category=category,
            )
            norm_info = {
                "available": True,
                "applied": True,
                "reason": None,
                "warnings": info["warnings"],
                "bbox": info["bbox"],
                "scale": info["scale"],
            }
            model_input_img = norm_img
            predict_input = norm_img

        t_infer_start = time.perf_counter()
        stage_outputs = self.predictor.predict_stages(predict_input)
        inference_latency_sec = round(time.perf_counter() - t_infer_start, 3)
        return stage_outputs, model_input_img, norm_info, inference_latency_sec

    async def run_reconstruction(
        self,
        image_path: Path,
        category: str = "chair",
        preset_id: Optional[str] = None,
        job_id: Optional[str] = None,
        source_image_url: Optional[str] = None,
        normalize: bool = True,
    ) -> Dict[str, Any]:
        if self.predictor is None:
            raise RuntimeError("P2MPredictor is not initialized.")

        job_id = job_id or str(uuid.uuid4())
        job_dir = settings.MEDIA_DIR / "meshes" / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        t_total_start = time.perf_counter()

        # Run normalization + model inference in threadpool so event loop isn't blocked
        stage_outputs, model_input_img, norm_info, inference_latency = await run_in_threadpool(
            self._process_and_predict_sync,
            image_path,
            preset_id,
            normalize,
            category,
        )

        for verts, _ in stage_outputs:
            if not np.all(np.isfinite(verts)):
                raise ValueError("Model generated non-finite vertex coordinates.")

        raw_verts, faces = stage_outputs[2]

        # Save the exact 224x224 image fed to the model
        model_input_path = job_dir / "model_input.png"
        model_input_img.save(str(model_input_path))
        model_input_url = f"/media/meshes/{job_id}/model_input.png"

        # Export all three raw stage meshes without Taubin smoothing or geometry modifications
        stage_names = [
            "Stage 1 · Coarse Deformation",
            "Stage 2 · Mesh Unpooling & Refinement",
            "Stage 3 · Fine Surface Reconstruction",
        ]
        stage_meshes = []
        for idx, (stage_verts, stage_faces) in enumerate(stage_outputs):
            stage_num = idx + 1
            base_name = f"mesh_stage{stage_num}"
            stage_exported = export_mesh_files(stage_verts.copy(), stage_faces.copy(), job_dir, base_name=base_name)
            stage_meshes.append({
                "stage": stage_num,
                "name": stage_names[idx],
                "obj_url": f"/media/meshes/{job_id}/{base_name}.obj",
                "glb_url": f"/media/meshes/{job_id}/{base_name}.glb" if stage_exported["glb_path"] else None,
                "vertex_count": stage_exported["vertex_count"],
                "face_count": stage_exported["face_count"],
            })

        # Keep existing Stage 3 mesh.{obj,glb} URLs functional for backward compatibility
        exported = export_mesh_files(raw_verts.copy(), faces.copy(), job_dir, base_name="mesh")

        # Compute Chamfer Distance ONLY when an actual 3D ground-truth point cloud exists
        actual_cd = _compute_actual_chamfer_if_gt_exists(raw_verts, preset_id)
        total_processing_time = round(time.perf_counter() - t_total_start, 3)

        quality_note = (
            f"Computed against actual 3D ground-truth point cloud (CD: {actual_cd:.6f})."
            if actual_cd is not None
            else "No 3D ground-truth point cloud available for this image; Chamfer Distance is not computed."
        )

        job_data = {
            "job_id": job_id,
            "status": "READY",
            "object_category": category,
            "source_image_url": source_image_url or f"/media/uploads/{image_path.name}",
            "model_input_url": model_input_url,
            "normalization": norm_info,
            "mesh": {
                "obj_url": f"/media/meshes/{job_id}/mesh.obj",
                "glb_url": f"/media/meshes/{job_id}/mesh.glb" if exported["glb_path"] else None,
                "vertex_count": exported["vertex_count"],
                "face_count": exported["face_count"],
            },
            "stage_meshes": stage_meshes,
            "quality_report": {
                "chamfer_distance": round(actual_cd, 6) if actual_cd is not None else None,
                "f_score_1pct": None,
                "confidence_level": None,
                "benchmark_val_cd": None,
                "sample_gt_cd": round(actual_cd, 6) if actual_cd is not None else None,
                "note": quality_note,
            },
            "pipeline_stages": [
                {"stage": 1, "name": "Coarse Deformation", "vertices": 156, "description": "Initial ellipsoid deformation from 2D perceptual features"},
                {"stage": 2, "name": "Mesh Unpooling & Refinement", "vertices": 618, "description": "156 -> 618 vertices graph convolution with multi-scale pooling"},
                {"stage": 3, "name": "Fine Surface Reconstruction", "vertices": 2466, "description": "618 -> 2466 vertices with consistent outward topology"},
            ],
            "is_demo_mode": False,
            "inference_time_sec": inference_latency,
            "total_processing_time_sec": total_processing_time,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "approval_status": "PENDING_REVIEW",
        }

        self.jobs_db[job_id] = job_data
        return job_data


reconstruction_service = ReconstructionService()
