"""FastAPI dependencies."""

from __future__ import annotations

from typing import Optional

from fastapi import Header, HTTPException, status

from services.core.auth import require_api_key
from services.core.config import get_settings
from services.core.events import get_event_bus
from services.core.registry import adapter_status
from services.storage.object_storage import get_storage
from services.storage.result_store import get_result_store


def settings_dep():
    return get_settings()


def event_bus_dep():
    return get_event_bus()


def storage_dep():
    return get_storage()


def result_store_dep():
    return get_result_store()


def api_key_dep(
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
) -> None:
    """API-key gate. Enabled via the ``API_KEY`` environment variable.

    When ``API_KEY`` is unset the platform is open, which keeps the
    local workflow frictionless. Setting it makes every HTTP route
    require a matching ``X-API-Key`` header or ``Authorization: Bearer``
    token.
    """
    require_api_key(x_api_key=x_api_key, authorization=authorization)


def validate_job_id(job_id: str) -> str:
    if not job_id or not job_id.replace("-", "").replace("_", "").isalnum():
        raise HTTPException(status_code=400, detail="invalid job_id")
    return job_id


def adapter_status_dep():
    return adapter_status()
