from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field

class MeshMetadata(BaseModel):
    obj_url: str
    glb_url: Optional[str] = None
    vertex_count: int = 2466
    face_count: int = 4928

class StageMeshItem(BaseModel):
    stage: int
    name: str
    obj_url: str
    glb_url: Optional[str] = None
    vertex_count: int
    face_count: int

class QualityReport(BaseModel):
    chamfer_distance: Optional[float] = None
    f_score_1pct: Optional[float] = None
    confidence_level: Optional[str] = None
    benchmark_val_cd: Optional[float] = None
    sample_gt_cd: Optional[float] = None
    note: Optional[str] = None

class PipelineStageInfo(BaseModel):
    stage: int
    name: str
    vertices: int
    description: str

class NormalizationInfo(BaseModel):
    available: bool
    applied: bool
    reason: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)
    bbox: Optional[List[int]] = None
    scale: Optional[float] = None

class ReconstructionJobResponse(BaseModel):
    job_id: str
    status: str  # PROCESSING, READY, FLAGGED_LOW_QUALITY, FAILED
    object_category: str
    source_image_url: Optional[str] = None
    model_input_url: Optional[str] = None
    normalization: Optional[NormalizationInfo] = None
    mesh: Optional[MeshMetadata] = None
    stage_meshes: Optional[List[StageMeshItem]] = None
    quality_report: Optional[QualityReport] = None
    pipeline_stages: Optional[List[PipelineStageInfo]] = None
    is_demo_mode: bool = False
    inference_time_sec: Optional[float] = None
    total_processing_time_sec: Optional[float] = None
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
    gt_chamfer: Optional[float] = None
    has_ground_truth: bool = False
    description: str
