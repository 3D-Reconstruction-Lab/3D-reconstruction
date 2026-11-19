from fastapi import APIRouter
from typing import List
from backend.app.models.schemas import PresetItem

router = APIRouter()

PRESETS_DATA = [
    PresetItem(
        id="chair-modern",
        name="Eames Lounge Chair",
        category="chair",
        image_url="/static/presets/chair-modern.png",
        description="Classic ShapeNet chair model with curved back and armrests."
    ),
    PresetItem(
        id="airplane-jet",
        name="Commercial Jetliner",
        category="airplane",
        image_url="/static/presets/airplane-jet.png",
        description="Streamlined aircraft with high aspect ratio wings."
    ),
    PresetItem(
        id="car-sedan",
        name="Sports Sedan",
        category="car",
        image_url="/static/presets/car-sedan.png",
        description="Aerodynamic passenger vehicle with distinct greenhouse."
    ),
    PresetItem(
        id="table-dining",
        name="Minimalist Dining Table",
        category="table",
        image_url="/static/presets/table-dining.png",
        description="Rectangular tabletop with four vertical support legs."
    ),
]

@router.get("", response_model=List[PresetItem])
def get_presets():
    """Returns available sample 3D reconstruction presets for instant demo."""
    return PRESETS_DATA
