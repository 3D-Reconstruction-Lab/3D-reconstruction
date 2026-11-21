from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.core.config import settings
from backend.app.api.v1.router import api_router
from backend.app.services.reconstruction_service import reconstruction_service

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Verify predictor is loaded and operational at startup
    if reconstruction_service.predictor is None:
        raise RuntimeError("FastAPI startup failed: Pixel2Mesh predictor could not be initialized.")
    yield

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Pixel2Mesh 3D Object Reconstruction API — Single Image to 3D Mesh",
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    lifespan=lifespan,
)

# CORS configuration for Frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount media and static directories for mesh and preset downloads
app.mount("/media", StaticFiles(directory=str(settings.MEDIA_DIR)), name="media")
app.mount("/static", StaticFiles(directory=str(settings.STATIC_DIR)), name="static")

# Include API router
app.include_router(api_router, prefix=settings.API_V1_STR)

@app.get("/")
def root():
    return {
        "project": "3D Object Reconstruction from 2D (Pixel2Mesh ECCV 2018)",
        "version": settings.VERSION,
        "status": "online",
        "model_loaded": reconstruction_service.predictor is not None,
        "device": str(reconstruction_service.predictor.device) if reconstruction_service.predictor else None,
        "docs_url": "/docs",
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_ready": reconstruction_service.predictor is not None,
        "device": str(reconstruction_service.predictor.device) if reconstruction_service.predictor else None,
    }
