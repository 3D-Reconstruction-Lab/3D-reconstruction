from fastapi import APIRouter
from typing import List
from backend.app.models.schemas import PresetItem

router = APIRouter()

PRESETS_DATA = [
    PresetItem(
        id="airplane-jet",
        name="Airplane (ShapeNet 02691156)",
        category="airplane",
        image_url="/static/presets/airplane-jet.png",
        gt_chamfer=0.000428,
        description="Official ShapeNet 3D-R2N2 aircraft test render with ground truth CAD model."
    ),
    PresetItem(
        id="car-sedan",
        name="Car (ShapeNet 02958343)",
        category="car",
        image_url="/static/presets/car-sedan.png",
        gt_chamfer=0.000535,
        description="Official ShapeNet 3D-R2N2 sedan vehicle test render with ground truth CAD model."
    ),
    PresetItem(
        id="chair-modern",
        name="Chair (ShapeNet 03001627)",
        category="chair",
        image_url="/static/presets/chair-modern.png",
        gt_chamfer=0.000512,
        description="Official ShapeNet 3D-R2N2 four-legged chair test render with ground truth CAD model."
    ),
]

@router.get("", response_model=List[PresetItem])
def get_presets():
    """Returns available sample 3D reconstruction presets with verified ground-truth Chamfer distance."""
    return PRESETS_DATA
