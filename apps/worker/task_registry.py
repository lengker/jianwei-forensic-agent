"""Task queue helpers: registry of available job types and queue config."""

from __future__ import annotations

from typing import Any, Dict

from services.core.config import get_settings

TASK_REGISTRY: Dict[str, Dict[str, Any]] = {
    "forensic.analyze": {
        "description": "Run the full multi-modal forensic analysis for one media file",
        "queue": "forensic",
        "timeout_sec": 3600,
    },
}


def task_registry() -> Dict[str, Any]:
    return TASK_REGISTRY


def queue_config() -> Dict[str, Any]:
    settings = get_settings()
    return {
        "use_queue": settings.use_queue,
        "redis_url": settings.redis_url,
        "queue": settings.runtime.get("celery_queue", "forensic"),
        "concurrency": settings.runtime.get("worker_concurrency", 2),
    }
