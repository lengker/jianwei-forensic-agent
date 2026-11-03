"""Job runner: executes analysis jobs either inline or via Celery.

Single-node dev mode (``use_queue: false``) runs the job in a background
thread pool. Production mode dispatches to Celery/Redis.
"""

from __future__ import annotations

import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional

from schemas.forensic_result import (
    AgentEventType,
    ForensicResult,
    JobStatus,
    MediaMetadata,
)
from services.core.config import get_settings
from services.core.events import get_event_bus
from services.core.logging import get_logger
from services.orchestrator.forensic_agent import ForensicAgent
from services.storage.result_store import get_result_store

logger = get_logger(__name__)

_executor: Optional[ThreadPoolExecutor] = None
_lock = threading.Lock()
_job_state: Dict[str, Dict[str, Any]] = {}


def get_executor() -> ThreadPoolExecutor:
    global _executor
    with _lock:
        if _executor is None:
            settings = get_settings()
            _executor = ThreadPoolExecutor(
                max_workers=int(settings.runtime.get("worker_concurrency", 2)),
                thread_name_prefix="forensic-job",
            )
        return _executor


def _celery_workers_alive(timeout_sec: float = 1.5) -> bool:
    """Return True when at least one Celery worker answers a ping."""
    try:
        from apps.worker.tasks import celery_app

        replies = celery_app.control.ping(timeout=timeout_sec)
        return bool(replies)
    except Exception as exc:
        logger.warning("celery ping failed: %s", exc)
        return False


def submit_job(job_id: str, source_path: Path, media: MediaMetadata) -> None:
    """Dispatch a job for background execution."""
    settings = get_settings()
    if settings.use_queue:
        try:
            from apps.worker.tasks import analyze_task

            if not _celery_workers_alive():
                raise RuntimeError("no celery workers online")

            mark_queued(job_id)
            analyze_task.delay(job_id, str(source_path), media.model_dump(mode="json"))
            logger.info("job %s dispatched to celery", job_id)
            return
        except Exception as exc:
            logger.warning("celery dispatch failed (%s); running inline", exc)

    _job_state[job_id] = {"status": JobStatus.PENDING.value, "progress": 0.0}
    get_executor().submit(_run_job, job_id, Path(source_path), media)
    logger.info("job %s scheduled inline", job_id)


def run_job(job_id: str, source_path: Path, media: MediaMetadata) -> ForensicResult:
    """Execute the analysis synchronously (used by Celery workers and tests)."""
    return _run_job(job_id, Path(source_path), media)


def _run_job(job_id: str, source_path: Path, media: MediaMetadata) -> ForensicResult:
    bus = get_event_bus()
    store = get_result_store()
    _job_state[job_id] = {"status": JobStatus.RUNNING.value, "progress": 0.02}

    try:
        agent = ForensicAgent(job_id, media, source_path)
        result = agent.run()
    except Exception as exc:
        logger.exception("job %s crashed", job_id)
        bus.publish(
            job_id,
            AgentEventType.JOB_FAILED,
            f"任务执行异常：{exc}",
            level="critical",
            payload={"error": str(exc), "traceback": traceback.format_exc()[-4000:]},
        )
        result = ForensicResult(job_id=job_id, status=JobStatus.FAILED, media=media)

    _mirror_status(job_id, JobStatus.RUNNING.value, 0.5)

    try:
        store.save(result)
    except Exception as exc:
        logger.warning("failed to persist result for %s: %s", job_id, exc)

    _job_state[job_id] = {
        "status": result.status.value,
        "progress": 1.0 if result.status == JobStatus.COMPLETED else 0.0,
    }
    _mirror_status(
        job_id,
        result.status.value,
        1.0 if result.status == JobStatus.COMPLETED else 0.0,
    )
    return result


def _mirror_status(job_id: str, status: str, progress: float) -> None:
    """Publish the job state into Redis so the API can see it.

    The Celery worker runs in its own process, so the API cannot read the
    in-process state dictionary.
    """
    try:
        import redis

        from services.core.config import get_settings

        client = redis.Redis.from_url(
            get_settings().redis_url,
            socket_connect_timeout=3,
            socket_keepalive=True,
        )
        client.hset(
            f"forensic:job:{job_id}",
            mapping={"status": status, "progress": str(progress)},
        )
        client.expire(f"forensic:job:{job_id}", 3600)
    except Exception:
        pass


def job_status(job_id: str) -> Optional[Dict[str, Any]]:
    """Return the in-process state of a job.

    When the task queue is enabled the job runs in a Celery worker, so the
    API process never sees it. The Redis state is consulted as well, which
    keeps the ``202`` (still running) answer correct for queued jobs.
    """
    state = _job_state.get(job_id)
    if state is not None:
        return state

    try:
        from services.core.config import get_settings

        if not get_settings().use_queue:
            return None
    except Exception:
        return None

    return _redis_job_status(job_id)


def _redis_job_status(job_id: str) -> Optional[Dict[str, Any]]:
    """Read the job state that the Celery worker mirrors into Redis."""
    try:
        import redis

        from services.core.config import get_settings

        client = redis.Redis.from_url(
            get_settings().redis_url,
            socket_connect_timeout=3,
            socket_keepalive=True,
        )
        raw = client.hgetall(f"forensic:job:{job_id}")
        if not raw:
            return None
        decoded = {
            (k.decode() if isinstance(k, bytes) else k): (
                v.decode() if isinstance(v, bytes) else v
            )
            for k, v in raw.items()
        }
        return {
            "status": decoded.get("status", "running"),
            "progress": float(decoded.get("progress", 0.0) or 0.0),
            "queue": "celery",
        }
    except Exception:
        return None


def mark_queued(job_id: str) -> None:
    """Record that a job was handed to the queue."""
    _job_state[job_id] = {"status": JobStatus.PENDING.value, "progress": 0.0}

    try:
        import redis

        from services.core.config import get_settings

        client = redis.Redis.from_url(
            get_settings().redis_url,
            socket_connect_timeout=3,
            socket_keepalive=True,
        )
        client.hset(
            f"forensic:job:{job_id}",
            mapping={"status": JobStatus.PENDING.value, "progress": "0.0"},
        )
        client.expire(f"forensic:job:{job_id}", 3600)
    except Exception:
        pass
