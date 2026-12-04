from __future__ import annotations

from fastapi import APIRouter

from backend.core.dependencies import get_registry
from backend.core.inference_lock import heavy_inference_lock
from backend.core.schemas import ScribeReport, ScribeRequest
from backend.services.rag_scribe import generate_scribe_report

router = APIRouter(prefix="/api", tags=["scribe"])


@router.post("/scribe", response_model=ScribeReport)
def scribe_report(request: ScribeRequest) -> ScribeReport:
    registry = get_registry()
    with heavy_inference_lock:
        if registry.test_mode:
            return generate_scribe_report(request.analysis, chunks=[])
        return generate_scribe_report(
            request.analysis,
            retriever=registry.guideline_retriever,
        )
