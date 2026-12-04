from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query

from backend.core.schemas import (
    StudyStartRequest,
    StudyStartResponse,
    SubmitFinalRequest,
    SubmitFinalResponse,
    SubmitInitialRequest,
    SubmitInitialResponse,
)
from backend.services.study_store import (
    StudyConflictError,
    StudyForbiddenError,
    StudyNotFoundError,
    StudyStore,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_db_path = PROJECT_ROOT / "data" / "study.db"
_cache_dir = PROJECT_ROOT / "data" / "study_cache"
_store: Optional[StudyStore] = None

router = APIRouter(prefix="/api/study", tags=["study"])


def configure_study_paths(db_path: Path, cache_dir: Path) -> None:
    global _db_path, _cache_dir, _store
    _db_path = Path(db_path)
    _cache_dir = Path(cache_dir)
    _store = StudyStore(db_path=_db_path, cache_dir=_cache_dir)


def get_study_store() -> StudyStore:
    global _store
    if _store is None:
        _store = StudyStore(db_path=_db_path, cache_dir=_cache_dir)
    return _store


@router.post("/start", response_model=StudyStartResponse)
def start_study(request: StudyStartRequest) -> StudyStartResponse:
    try:
        return get_study_store().start_session(request)
    except StudyNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/next_case")
def next_case(session_id: str = Query(...)) -> dict[str, Any]:
    try:
        return get_study_store().get_next_case(session_id)
    except StudyNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/submit_initial", response_model=SubmitInitialResponse)
def submit_initial(request: SubmitInitialRequest) -> SubmitInitialResponse:
    try:
        return get_study_store().submit_initial(request)
    except StudyConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except StudyNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/reveal_ai")
def reveal_ai(session_id: str = Query(...), case_id: str = Query(...)) -> dict[str, Any]:
    try:
        return get_study_store().reveal_ai(session_id, case_id)
    except StudyForbiddenError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except StudyNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/submit_final", response_model=SubmitFinalResponse)
def submit_final(request: SubmitFinalRequest) -> SubmitFinalResponse:
    try:
        return get_study_store().submit_final(request)
    except StudyForbiddenError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except StudyConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except StudyNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
