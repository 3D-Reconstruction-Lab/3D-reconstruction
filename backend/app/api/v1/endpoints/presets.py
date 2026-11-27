from fastapi import APIRouter
from typing import List
from backend.app.core.config import settings
from backend.app.models.schemas import PresetItem

router = APIRouter()

_BASE_PRESETS = [
    {
        "id": "airplane-jet",
        "name": "Airplane (ShapeNet 02691156)",
        "category": "airplane",
        "image_url": "/static/presets/airplane-jet.png",
        "description": "Official ShapeNet 3D-R2N2 aircraft test render.",
    },
    {
        "id": "chair",
        "name": "Chair 2 (ShapeNet 03001627)",
        "category": "chair",
        "image_url": "/static/presets/chair.png",
        "description": "Additional ShapeNet chair test render.",
    },
    {
        "id": "car",
        "name": "Car 2 (ShapeNet 02958343)",
        "category": "car",
        "image_url": "/static/presets/car.png",
        "description": "Additional ShapeNet car test render.",
    },
    {
        "id": "car-sedan",
        "name": "Car (ShapeNet 02958343)",
        "category": "car",
        "image_url": "/static/presets/car-sedan.png",
        "description": "Official ShapeNet 3D-R2N2 sedan vehicle test render.",
    },
    {
        "id": "chair-modern",
        "name": "Chair (ShapeNet 03001627)",
        "category": "chair",
        "image_url": "/static/presets/chair-modern.png",
        "description": "Official ShapeNet 3D-R2N2 four-legged chair test render.",
    },

]


@router.get("", response_model=List[PresetItem])
def get_presets():
    """Returns available sample 3D reconstruction presets."""
    items = []
    for p in _BASE_PRESETS:
        has_gt = (
            (settings.PRESETS_DIR / f"{p['id']}.dat").exists()
            or (settings.PRESETS_DIR / f"{p['id']}.xyz").exists()
        )
        items.append(PresetItem(**p, gt_chamfer=None, has_ground_truth=has_gt))
    return items
