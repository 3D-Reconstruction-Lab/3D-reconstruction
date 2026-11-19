from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field

class MeshMetadata(BaseModel):
    obj_url: str
    glb_url: Optional[str] = None
    vertex_count: int = 2466
    face_count: int = 4928

class QualityReport(BaseModel):
    chamfer_distance: float
    f_score_1pct: float
    confidence_level: str  # HIGH, MEDIUM, LOW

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
