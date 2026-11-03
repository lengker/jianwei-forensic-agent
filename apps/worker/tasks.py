"""Celery task definitions for distributed execution.

Enable by setting ``runtime.use_queue = true`` in ``configs/runtime.yaml`` and
providing a reachable Redis instance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from celery import Celery

from schemas.forensic_result import MediaMetadata
from services.core.config import get_settings
from services.core.logging import setup_logging

setup_logging()

settings = get_settings()

# redis-py negotiates RESP3 with modern servers. The bundled Redis 7
# supports it; the options below only tune timeouts.
BROKER_OPTIONS = {
    "socket_connect_timeout": 10,
    "socket_keepalive": True,
    "retry_on_timeout": True,
}

REDIS_URL = settings.redis_url

celery_app = Celery(
    "forensic",
    broker=REDIS_URL,
    backend=REDIS_URL,
)
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=3600,
    worker_prefetch_multiplier=1,
    broker_connection_retry_on_startup=True,
    broker_transport_options=BROKER_OPTIONS,
    redis_socket_connect_timeout=10,
    redis_socket_keepalive=True,
    task_routes={
        "forensic.analyze": {"queue": settings.runtime.get("celery_queue", "forensic")}
    },
)


@celery_app.task(name="forensic.analyze", bind=True)
def analyze_task(self, job_id: str, source_path: str, media: dict) -> dict:
    """Execute a forensic analysis job inside a Celery worker."""
    from apps.worker.job_runner import run_job

    result = run_job(job_id, Path(source_path), MediaMetadata(**media))
    return result.model_dump(mode="json")
