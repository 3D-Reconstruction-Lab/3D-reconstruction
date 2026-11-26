import os
from pathlib import Path
from pydantic import BaseModel


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


class Settings(BaseModel):
    PROJECT_NAME: str = "3D Object Reconstruction API"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"
    
    # Root paths
    ROOT_DIR: Path = Path(__file__).resolve().parent.parent.parent.parent
    BACKEND_DIR: Path = ROOT_DIR / "backend"
    STATIC_DIR: Path = BACKEND_DIR / "static"
    MEDIA_DIR: Path = BACKEND_DIR / "media"
    
    # Model & Weights (env-overridable)
    WEIGHTS_DIR: Path = ROOT_DIR / "ml" / "weights"
    DEFAULT_WEIGHTS_PATH: Path = Path(
        os.getenv("P2M_WEIGHTS_PATH")
        or (
            (ROOT_DIR / "ml" / "weights" / "p2m_best_model_only.pt")
            if (ROOT_DIR / "ml" / "weights" / "p2m_best_model_only.pt").exists()
            else (ROOT_DIR / "ml" / "weights" / "best.pt")
        )
    )
    ELLIPSOID_DIR: Path = Path(
        os.getenv("P2M_ELLIPSOID_DIR")
        or (ROOT_DIR / "ml" / "assets" / "ellipsoid")
    )

    # Input normalization / auto-framing (env-overridable)
    FRAMING_PATH: Path = Path(
        os.getenv("P2M_FRAMING_PATH")
        or (ROOT_DIR / "ml" / "assets" / "framing.json")
    )
    NORMALIZE_UPLOADS: bool = _env_bool("P2M_NORMALIZE_UPLOADS", True)
    FRAMING_BG_THRESHOLD: float = float(os.getenv("P2M_FRAMING_BG_THRESHOLD", "30.0"))
    USE_REMBG: bool = _env_bool("P2M_USE_REMBG", False)
    
    # Presets & Limits
    PRESETS_DIR: Path = BACKEND_DIR / "static" / "presets"
    MAX_IMAGE_SIZE_BYTES: int = 15 * 1024 * 1024  # 15 MB

settings = Settings()

# Ensure runtime directories exist
settings.STATIC_DIR.mkdir(parents=True, exist_ok=True)
settings.MEDIA_DIR.mkdir(parents=True, exist_ok=True)
(settings.MEDIA_DIR / "uploads").mkdir(parents=True, exist_ok=True)
(settings.MEDIA_DIR / "meshes").mkdir(parents=True, exist_ok=True)
settings.PRESETS_DIR.mkdir(parents=True, exist_ok=True)
