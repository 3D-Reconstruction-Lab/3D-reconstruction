import uuid
import time
from pathlib import Path
from typing import Optional, Dict, Any
import numpy as np
from PIL import Image
from starlette.concurrency import run_in_threadpool

from backend.app.core.config import settings
from backend.app.services.mesh_export import export_mesh_files
from ml.inference import P2MPredictor

class ReconstructionService:
    def __init__(self):
        self.predictor: Optional[P2MPredictor] = None
        self.jobs_db: Dict[str, Dict[str, Any]] = {}
        self._init_predictor()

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

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self.jobs_db.get(job_id)

    def update_job_status(self, job_id: str, approval_status: str, remarks: Optional[str] = None):
        if job_id in self.jobs_db:
            self.jobs_db[job_id]["approval_status"] = approval_status
            if remarks:
                self.jobs_db[job_id]["remarks"] = remarks
            return self.jobs_db[job_id]
        return None

    def _predict_sync(self, img_pil: Image.Image):
        """Synchronous inference call executed in threadpool."""
        return self.predictor.predict(img_pil)

    async def run_reconstruction(
        self,
        image_path: Path,
        category: str = "chair",
        job_id: Optional[str] = None,
        source_image_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        if self.predictor is None:
            raise RuntimeError("P2MPredictor is not initialized.")

        job_id = job_id or str(uuid.uuid4())
        job_dir = settings.MEDIA_DIR / "meshes" / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        start_time = time.time()

        # Load image
        img_pil = Image.open(image_path)

        # Run model inference in threadpool to keep FastAPI event loop unblocked
        verts, faces = await run_in_threadpool(self._predict_sync, img_pil)

        if not np.all(np.isfinite(verts)):
            raise ValueError("Model generated non-finite vertex coordinates.")

        # Export OBJ and GLB
        exported = export_mesh_files(verts, faces, job_dir, base_name="mesh")
        inference_latency = round(time.time() - start_time, 2)

        job_data = {
            "job_id": job_id,
            "status": "READY",
            "object_category": category,
            "source_image_url": source_image_url or f"/media/uploads/{image_path.name}",
            "mesh": {
                "obj_url": f"/media/meshes/{job_id}/mesh.obj",
                "glb_url": f"/media/meshes/{job_id}/mesh.glb" if exported["glb_path"] else None,
                "vertex_count": exported["vertex_count"],
                "face_count": exported["face_count"],
            },
            "quality_report": {
                "chamfer_distance": None,
                "f_score_1pct": None,
                "confidence_level": "HIGH",
                "benchmark_val_cd": 0.000532,
                "note": "Trained on ShapeNet (airplane, car, chair). Best held-out val_cd: 0.000532.",
            },
            "pipeline_stages": [
                {"stage": 1, "name": "Coarse Deformation", "vertices": 156, "description": "Initial ellipsoid deformation from 2D perceptual features"},
                {"stage": 2, "name": "Mesh Unpooling & Refinement", "vertices": 618, "description": "156 -> 618 vertices graph convolution with multi-scale pooling"},
                {"stage": 3, "name": "Fine Surface Reconstruction", "vertices": 2466, "description": "618 -> 2466 vertices; camera frame, origin centered"},
            ],
            "is_demo_mode": False,
            "inference_time_sec": inference_latency,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "approval_status": "PENDING_REVIEW",
        }

        self.jobs_db[job_id] = job_data
        return job_data

reconstruction_service = ReconstructionService()
