from pathlib import Path
from pydantic import BaseModel

class Settings(BaseModel):
    PROJECT_NAME: str = "3D Object Reconstruction API"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"
    
    # Root paths
    ROOT_DIR: Path = Path(__file__).resolve().parent.parent.parent.parent
    BACKEND_DIR: Path = ROOT_DIR / "backend"
    STATIC_DIR: Path = BACKEND_DIR / "static"
    MEDIA_DIR: Path = BACKEND_DIR / "media"
    
    # Model & Weights
    WEIGHTS_DIR: Path = ROOT_DIR / "ml" / "weights"
    DEFAULT_WEIGHTS_PATH: Path = WEIGHTS_DIR / "pixel2mesh_shapenet.pt"
    ELLIPSOID_DIR: Path = ROOT_DIR / "ml" / "datasets" / "data" / "ellipsoid"
    
    # Preset sample assets
    PRESETS_DIR: Path = BACKEND_DIR / "static" / "presets"

settings = Settings()

# Ensure directories exist
settings.STATIC_DIR.mkdir(parents=True, exist_ok=True)
settings.MEDIA_DIR.mkdir(parents=True, exist_ok=True)
(settings.MEDIA_DIR / "uploads").mkdir(parents=True, exist_ok=True)
(settings.MEDIA_DIR / "meshes").mkdir(parents=True, exist_ok=True)
settings.PRESETS_DIR.mkdir(parents=True, exist_ok=True)
