from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field

class MeshMetadata(BaseModel):
    obj_url: str
    glb_url: Optional[str] = None
    vertex_count: int = 2466
    face_count: int = 4928

class QualityReport(BaseModel):
    chamfer_distance: Optional[float] = None
    f_score_1pct: Optional[float] = None
    confidence_level: Optional[str] = "HIGH"
    benchmark_val_cd: Optional[float] = 0.000532
    note: Optional[str] = "Novel 2D image; GT 3D point cloud not available for real-time Chamfer distance. Displaying validation benchmark."

class PipelineStageInfo(BaseModel):
    stage: int
    name: str
    vertices: int
    description: str

class ReconstructionJobResponse(BaseModel):
    job_id: str
    status: str  # PROCESSING, READY, FLAGGED_LOW_QUALITY, FAILED
    object_category: str
    source_image_url: Optional[str] = None
    mesh: Optional[MeshMetadata] = None
    quality_report: Optional[QualityReport] = None
    pipeline_stages: Optional[List[PipelineStageInfo]] = None
    is_demo_mode: bool = False
    inference_time_sec: Optional[float] = None
    created_at: Optional[str] = None
    approval_status: Optional[str] = "PENDING_REVIEW"
    message: Optional[str] = None

class JobStatusUpdate(BaseModel):
    approval_status: str  # APPROVED, DISCARDED, PENDING_REVIEW
    remarks: Optional[str] = None

class PresetItem(BaseModel):
    id: str
    name: str
    category: str
    image_url: str
    description: str
