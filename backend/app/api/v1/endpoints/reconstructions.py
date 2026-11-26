import uuid
import shutil
from pathlib import Path
from typing import Optional, List
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, status
from PIL import Image

from backend.app.core.config import settings
from backend.app.models.schemas import (
    ReconstructionJobResponse,
    JobStatusUpdate,
)
from backend.app.services.reconstruction_service import reconstruction_service
from ml.framing import FramingError

router = APIRouter()

ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

@router.post("", response_model=ReconstructionJobResponse, status_code=status.HTTP_201_CREATED)
async def create_reconstruction_job(
    file: Optional[UploadFile] = File(None),
    preset_id: Optional[str] = Form(None),
    object_category: str = Form("chair"),
    normalize: bool = Form(True),
):
    """
    Submits a single 2D image for Pixel2Mesh 3D reconstruction.
    Accepts an uploaded image file (JPEG, PNG, WebP <= 15MB) or a demo preset ID.
    """
    job_id = str(uuid.uuid4())

    if preset_id:
        preset_image = settings.PRESETS_DIR / f"{preset_id}.png"
        if not preset_image.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Preset image '{preset_id}' not found."
            )
        category = preset_id.split("-")[0] if "-" in preset_id else object_category
        target_path = preset_image
        image_url = f"/static/presets/{preset_id}.png"
    elif file is not None:
        if file.content_type and file.content_type not in ALLOWED_MIME_TYPES:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file format '{file.content_type}'. Please upload JPEG, PNG, or WebP."
            )

        ext = Path(file.filename or "upload.png").suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            ext = ".png"

        saved_file_name = f"{job_id}{ext}"
        saved_file_path = settings.MEDIA_DIR / "uploads" / saved_file_name

        # Read file contents and check size limit
        contents = await file.read()
        if len(contents) > settings.MAX_IMAGE_SIZE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File exceeds maximum allowed size of {settings.MAX_IMAGE_SIZE_BYTES // (1024*1024)}MB."
            )

        with saved_file_path.open("wb") as buffer:
            buffer.write(contents)

        # Validate that PIL can open and decode the image
        try:
            with Image.open(saved_file_path) as img:
                img.verify()
        except Exception as e:
            if saved_file_path.exists():
                saved_file_path.unlink()
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Uploaded file is not a valid or readable image: {e}"
            )

        target_path = saved_file_path
        image_url = f"/media/uploads/{saved_file_name}"
        category = object_category
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Either an image file or a valid preset_id must be provided."
        )

    try:
        result = await reconstruction_service.run_reconstruction(
            image_path=target_path,
            category=category,
            preset_id=preset_id,
            job_id=job_id,
            source_image_url=image_url,
            normalize=normalize,
        )
        return result
    except FramingError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Reconstruction failed: {str(e)}"
        )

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
