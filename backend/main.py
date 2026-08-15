from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import logging

from backend.core.dependencies import get_registry

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load Singletons
    logger.info("Initializing MAGNUM OPUS Diagnostic API...")
    registry = get_registry()
    registry.load_primary_models()
    
    yield
    
    # Shutdown: Clear Memory
    logger.info("Shutting down API. Unloading models...")
    registry.unload_primary_models()

app = FastAPI(
    title="Skin Cancer Magnum Opus API",
    description="Multi-Modal Diagnostic & Prognostic Interface",
    version="1.0.0",
    lifespan=lifespan
)

# CORS configuration for React Vite (allow_origins=["*"])
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from backend.api import analyze, scribe, simulate

@app.get("/health")
def health_check():
    return {"status": "healthy", "memory_strategy": "MPS Singletons Active"}

app.include_router(analyze.router)
app.include_router(scribe.router)
app.include_router(simulate.router)
