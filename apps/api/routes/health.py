"""Health and system-status endpoints."""

from __future__ import annotations

import time
from typing import Any, Dict

from fastapi import APIRouter, Depends

from apps.api.dependencies import api_key_dep
from schemas.forensic_result import HealthResponse
from services.core.auth import api_key_is_enabled
from services.core.config import get_settings, gpu_status
from services.core.logging import get_logger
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
