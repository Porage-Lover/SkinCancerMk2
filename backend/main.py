import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api import analyze, scribe, study

logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="SkinCancerMk2 v2 API",
    description="Modality-Aware, Safety-Guaranteed Clinical Decision Support & Reader Study API",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check() -> dict[str, object]:
    return {
        "status": "ok",
        "version": "2.0.0",
        "simulate_retired": True,
    }


app.include_router(analyze.router)
app.include_router(scribe.router)
app.include_router(study.router)
