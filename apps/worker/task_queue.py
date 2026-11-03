"""Task queue configuration and helpers."""

from __future__ import annotations

from typing import Any, Dict

from apps.worker.task_registry import queue_config, task_registry
from services.core.config import get_settings


def celery_app():
    """Return the Celery application (imported lazily)."""
    from apps.worker.tasks import celery_app as app

    return app


def queue_info() -> Dict[str, Any]:
    return queue_config()


def available_tasks() -> Dict[str, Any]:
    return task_registry()


def is_queue_available() -> bool:
    settings = get_settings()
    if not settings.use_queue:
        return False
    try:
        import redis  # type: ignore

        client = redis.from_url(settings.redis_url, socket_connect_timeout=1)
        client.ping()
        return True
    except Exception:
        return False
