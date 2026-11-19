from fastapi import APIRouter
from backend.app.api.v1.endpoints import reconstructions, presets

api_router = APIRouter()
api_router.include_router(reconstructions.router, prefix="/reconstructions", tags=["reconstructions"])
api_router.include_router(presets.router, prefix="/presets", tags=["presets"])
