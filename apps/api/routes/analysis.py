"""Analysis endpoints: status, results and re-runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, status

from apps.api.dependencies import (
    api_key_dep,
    result_store_dep,
    settings_dep,
    validate_job_id,
)
from apps.worker.job_runner import job_status
from schemas.forensic_result import ForensicResult, JobStatus, Modality
from services.core.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/analysis", tags=["analysis"])


@router.get("/{job_id}", response_model=ForensicResult, dependencies=[Depends(api_key_dep)])
async def get_analysis(job_id: str) -> ForensicResult:
    """Return the completed analysis.

    While the job is still running the endpoint answers with ``202`` and a
    progress payload, so clients can distinguish "in flight" from "ready".
    """
    validate_job_id(job_id)
    store = result_store_dep()
    result = store.load(job_id)
    if result is not None:
        return result

    state = job_status(job_id)
    if state:
        raise HTTPException(
            status_code=status.HTTP_202_ACCEPTED,
            detail={
                "message": "analysis still in progress",
                "status": state.get("status"),
                "progress": state.get("progress"),
            },
        )
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="unknown job_id")


@router.get("/{job_id}/status", dependencies=[Depends(api_key_dep)])
async def get_status(job_id: str) -> Dict[str, Any]:
    validate_job_id(job_id)
    store = result_store_dep()
    result = store.load(job_id)
    if result is not None:
        return {
            "job_id": job_id,
            "status": result.status.value,
            "progress": 1.0 if result.status == JobStatus.COMPLETED else 0.0,
            "authenticity_score": result.fusion.authenticity_score,
            "risk_level": result.fusion.risk_level.value,
            "evidence_count": len(result.evidence),
            "tool_count": len(result.tool_results),
            "duration_ms": result.duration_ms,
        }
    state = job_status(job_id)
    if state:
        return {"job_id": job_id, **state}
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="unknown job_id")


@router.get("/{job_id}/evidence", dependencies=[Depends(api_key_dep)])
async def get_evidence(job_id: str) -> Dict[str, Any]:
    validate_job_id(job_id)
    store = result_store_dep()
    result = store.load(job_id)
    if result is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="unknown job_id")
    return {
        "job_id": job_id,
        "evidence": [item.model_dump(mode="json") for item in result.evidence],
        "conflicts": [c.model_dump(mode="json") for c in result.conflicts],
    }


@router.get("/{job_id}/timeline", dependencies=[Depends(api_key_dep)])
async def get_timeline(job_id: str) -> Dict[str, Any]:
    validate_job_id(job_id)
    store = result_store_dep()
    result = store.load(job_id)
    if result is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="unknown job_id")
    return {"job_id": job_id, "timeline": result.timeline}


@router.get("/{job_id}/artifacts", dependencies=[Depends(api_key_dep)])
async def get_artifacts(job_id: str) -> Dict[str, Any]:
    validate_job_id(job_id)
    from services.storage.object_storage import get_storage

    return {"job_id": job_id, "artifacts": get_storage().list_artifacts(job_id)}


@router.delete("/{job_id}", dependencies=[Depends(api_key_dep)])
async def delete_job(job_id: str) -> Dict[str, Any]:
    validate_job_id(job_id)
    from services.storage.object_storage import get_storage

    get_storage().delete_job(job_id)
    return {"job_id": job_id, "deleted": True}
