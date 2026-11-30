"""Health and system-status endpoints."""

from __future__ import annotations

import time
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from apps.api.dependencies import api_key_dep
from schemas.forensic_result import HealthResponse
from services.core.auth import api_key_is_enabled
from services.core.config import get_settings, gpu_status
from services.core.logging import get_logger
from services.core.memory_manager import get_memory_manager
from services.core.registry import adapter_status, catalog_status
from services.reasoning.llm_client import health as reasoning_health

logger = get_logger(__name__)

router = APIRouter(tags=["health"])

_START = time.time()


@router.get("/health", response_model=HealthResponse, dependencies=[Depends(api_key_dep)])
async def health() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        version="0.1.0",
        gpu=gpu_status(),
        models=adapter_status(),
        queue={
            "use_queue": settings.use_queue,
            "redis_url": settings.redis_url if settings.use_queue else None,
        },
        catalog=catalog_status(),
        auth={"api_key_required": api_key_is_enabled()},
        uptime_sec=round(time.time() - _START, 2),
    )


@router.get("/health/ready", dependencies=[Depends(api_key_dep)])
async def readiness() -> Dict[str, Any]:
    settings = get_settings()
    checks = {
        "data_dir": settings.upload_dir.exists(),
        "models_dir": settings.model_dir.exists(),
        "adapters_registered": len(adapter_status()) > 0,
    }
    return {"ready": all(checks.values()), "checks": checks}


@router.get("/models", dependencies=[Depends(api_key_dep)])
async def list_models() -> Dict[str, Any]:
    return {"models": adapter_status(), "reasoning": reasoning_health()}


@router.get("/system/resources", dependencies=[Depends(api_key_dep)])
async def system_resources() -> Dict[str, Any]:
    from services.core.memory_manager import get_memory_manager

    return get_memory_manager().snapshot()


@router.post("/system/resources/profile", dependencies=[Depends(api_key_dep)])
async def update_resource_profile(payload: Dict[str, Any]) -> Dict[str, Any]:
    from fastapi import HTTPException
    from services.core.memory_manager import VALID_RESOURCE_PROFILES, get_memory_manager

    prof = str((payload or {}).get("profile") or "auto").strip().lower()
    if prof not in VALID_RESOURCE_PROFILES:
        raise HTTPException(status_code=400, detail=f"unsupported profile '{prof}'")
    mgr = get_memory_manager()
    eff = mgr.set_profile(prof)
    return {"effective_profile": eff, "snapshot": mgr.snapshot()}


@router.post("/system/models/unload", dependencies=[Depends(api_key_dep)])
async def unload_models_endpoint() -> Dict[str, Any]:
    from services.core.memory_manager import get_memory_manager

    mgr = get_memory_manager()
    stats = mgr.unload_all()
    return {**stats, "snapshot": mgr.snapshot()}


class _ProfilePayload(BaseModel):
    profile: str


@router.get("/system/resources", dependencies=[Depends(api_key_dep)])
async def system_resources() -> Dict[str, Any]:
    """Live host RAM, GPU VRAM, effective resource profile and resident models."""
    return get_memory_manager().snapshot()


@router.post("/system/resources/profile", dependencies=[Depends(api_key_dep)])
async def update_resource_profile(body: _ProfilePayload) -> Dict[str, Any]:
    """Switch resource profile (auto | low_memory | balanced | enterprise) at runtime."""
    try:
        eff = get_memory_manager().set_profile(body.profile)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"effective_profile": eff, "snapshot": get_memory_manager().snapshot()}


@router.post("/system/models/unload", dependencies=[Depends(api_key_dep)])
async def unload_idle_models() -> Dict[str, Any]:
    """Immediately evict all resident neural weights from RAM/VRAM."""
    mgr = get_memory_manager()
    summary = mgr.unload_all()
    return {**summary, "snapshot": mgr.snapshot()}


@router.get("/system/resources", dependencies=[Depends(api_key_dep)])
async def system_resources() -> Dict[str, Any]:
    from services.core.memory_manager import get_memory_manager

    return get_memory_manager().snapshot()


@router.post("/system/resources/profile", dependencies=[Depends(api_key_dep)])
async def set_resource_profile(payload: Dict[str, Any]) -> Dict[str, Any]:
    from fastapi import HTTPException
    from services.core.memory_manager import get_memory_manager

    profile = str((payload or {}).get("profile") or "auto")
    try:
        eff = get_memory_manager().set_profile(profile)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"effective_profile": eff, "snapshot": get_memory_manager().snapshot()}


@router.post("/system/models/unload", dependencies=[Depends(api_key_dep)])
async def unload_idle_models() -> Dict[str, Any]:
    from services.core.memory_manager import get_memory_manager

    report = get_memory_manager().unload_all()
    return {"status": "ok", **report, "snapshot": get_memory_manager().snapshot()}
