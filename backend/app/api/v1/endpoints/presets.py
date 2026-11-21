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
        description="Clean single-object aircraft render on white background."
    ),
    PresetItem(
        id="car-sedan",
        name="Car (ShapeNet 02958343)",
        category="car",
        image_url="/static/presets/car-sedan.png",
        description="Clean passenger car silhouette on white background."
    ),
    PresetItem(
        id="chair-modern",
        name="Chair (ShapeNet 03001627)",
        category="chair",
        image_url="/static/presets/chair-modern.png",
        description="Clean four-legged chair model with backrest on white background."
    ),
]

@router.get("", response_model=List[PresetItem])
def get_presets():
    """Returns available sample 3D reconstruction presets for the 3 trained categories."""
    return PRESETS_DATA
