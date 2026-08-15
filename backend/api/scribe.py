from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict, Any

from backend.services.rag_scribe import generate_clinical_report

router = APIRouter()

class ScribeRequest(BaseModel):
    diagnostic_metrics: Dict[str, Any]

@router.post("/api/scribe")
async def scribe(req: ScribeRequest):
    try:
        report = generate_clinical_report(req.diagnostic_metrics)
        return {"status": "success", "report": report}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
