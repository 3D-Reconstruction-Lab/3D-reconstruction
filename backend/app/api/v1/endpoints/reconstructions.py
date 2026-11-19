import uuid
import shutil
from pathlib import Path
from typing import Optional, List
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, BackgroundTasks

from backend.app.core.config import settings
from backend.app.models.schemas import (
    ReconstructionJobResponse,
    JobStatusUpdate,
)
from backend.app.services.reconstruction_service import reconstruction_service

router = APIRouter()

@router.post("", response_model=ReconstructionJobResponse)
async def create_reconstruction_job(
    file: Optional[UploadFile] = File(None),
    preset_id: Optional[str] = Form(None),
    object_category: str = Form("chair"),
):
    """
    Submits an image for 3D reconstruction.
    Accepts either an uploaded file (JPEG/PNG) or a preset_id from the demo catalog.
    """
    job_id = str(uuid.uuid4())
    
    if preset_id:
        preset_image = settings.PRESETS_DIR / f"{preset_id}.png"
        if not preset_image.exists():
            raise HTTPException(status_code=404, detail="Preset image not found")
        # Determine category from preset
        category = preset_id.split("-")[0] if "-" in preset_id else object_category
        target_path = preset_image
        image_url = f"/static/presets/{preset_id}.png"
    elif file is not None:
        if file.content_type not in ["image/jpeg", "image/png", "image/webp"]:
            raise HTTPException(status_code=400, detail="Invalid image MIME type. Only JPEG and PNG are supported.")
        
        # Save file to uploads directory
        ext = Path(file.filename or "upload.png").suffix or ".png"
        saved_file_name = f"{job_id}{ext}"
        saved_file_path = settings.MEDIA_DIR / "uploads" / saved_file_name
        
        with saved_file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        target_path = saved_file_path
        image_url = f"/media/uploads/{saved_file_name}"
        category = object_category
    else:
        raise HTTPException(status_code=400, detail="Either an image file or preset_id must be provided.")

    # Execute reconstruction
    result = reconstruction_service.run_reconstruction(
        image_path=target_path,
        category=category,
        job_id=job_id,
        source_image_url=image_url,
    )
    
    return result

@router.get("/{job_id}", response_model=ReconstructionJobResponse)
def get_reconstruction_status(job_id: str):
    """Retrieves status and generated 3D assets for a given reconstruction job."""
    job = reconstruction_service.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Reconstruction job {job_id} not found.")
    return job

@router.patch("/{job_id}/status")
def update_reconstruction_status(job_id: str, update: JobStatusUpdate):
    """Approve or discard a reconstruction job based on quality review."""
    updated = reconstruction_service.update_job_status(
        job_id=job_id,
        approval_status=update.approval_status,
        remarks=update.remarks
    )
    if not updated:
        raise HTTPException(status_code=404, detail=f"Reconstruction job {job_id} not found.")
    return {
        "job_id": job_id,
        "approval_status": updated["approval_status"],
        "message": f"Job status successfully updated to {update.approval_status}"
    }

@router.get("", response_model=List[ReconstructionJobResponse])
def list_reconstruction_jobs():
    """Lists all historical and current reconstruction jobs."""
    return list(reconstruction_service.jobs_db.values())
