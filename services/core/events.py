"""In-process pub/sub event bus for the agent evidence stream.

The bus keeps a bounded history per job so a WebSocket client that connects
late can replay everything it missed, and pushes live events to subscribers
thread-safely (the agent runs in worker threads, the socket handler runs in
the asyncio loop).

When the task queue is enabled the agent runs in a *separate* Celery
process, so an in-memory bus would never reach the API. In that case the
events are mirrored into Redis and the API reads them back from there.
"""

from __future__ import annotations

import json
import os
import threading
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Any, Callable, Deque, Dict, List, Optional

from schemas.forensic_result import AgentEvent, AgentEventType, EvidenceLevel
from services.core.logging import get_logger

logger = get_logger(__name__)

Handler = Callable[[AgentEvent], None]

MAX_HISTORY = 500

#: Redis key holding the event history of one job.
HISTORY_KEY = "forensic:events:{job_id}"
#: Redis pub/sub channel carrying the live events of one job.
CHANNEL_KEY = "forensic:channel:{job_id}"
#: Redis key holding the sequence counter of one job.
SEQUENCE_KEY = "forensic:seq:{job_id}"

#: How long the history is kept in Redis (seconds).
HISTORY_TTL = 3600


class EventBus:
    """Thread-safe publish/subscribe bus with per-job replay.

    When ``redis_url`` is given the events are also written to Redis, which
    lets a WebSocket client in another process follow a job that is being
    executed by a Celery worker.
    """

    def __init__(self, max_history=MAX_HISTORY, redis_url=None) -> None:
        self._lock = threading.RLock()
        self._history = defaultdict(lambda: deque(maxlen=max_history))
        self._subscribers = defaultdict(list)
        self._sequence = defaultdict(int)
        self._redis_url = redis_url
        self._redis = None
        self._redis_checked = False

    # ------------------------------------------------------------------ #
    # Redis plumbing
    # ------------------------------------------------------------------ #
    def _get_redis(self):
        """Return a Redis client, or ``None`` when Redis is unavailable."""
        if not self._redis_url:
            return None
        if self._redis_checked:
            return self._redis
        self._redis_checked = True
        try:
            import redis

            self._redis = redis.Redis.from_url(
                self._redis_url,
                socket_connect_timeout=5,
                socket_keepalive=True,
            )
            self._redis.ping()
            logger.info("event bus mirroring to redis at %s", self._redis_url)
        except Exception as exc:
            logger.warning("event bus redis unavailable (%s); in-process only", exc)
            self._redis = None
        return self._redis

    def _publish_redis(self, job_id, event) -> None:
        client = self._get_redis()
        if client is None:
            return
        try:
            payload = json.dumps(event.model_dump(mode="json"), ensure_ascii=False)
            pipe = client.pipeline()
            pipe.rpush(HISTORY_KEY.format(job_id=job_id), payload)
            pipe.ltrim(HISTORY_KEY.format(job_id=job_id), -MAX_HISTORY, -1)
            pipe.expire(HISTORY_KEY.format(job_id=job_id), HISTORY_TTL)
            pipe.set(SEQUENCE_KEY.format(job_id=job_id), event.seq, ex=HISTORY_TTL)
            pipe.publish(CHANNEL_KEY.format(job_id=job_id), payload)
            pipe.execute()
        except Exception as exc:
            logger.warning("event bus redis publish failed: %s", exc)

    def _replay_redis(self, job_id, after_seq):
        client = self._get_redis()
        if client is None:
            return []
        try:
            raw = client.lrange(HISTORY_KEY.format(job_id=job_id), 0, -1)
        except Exception as exc:
            logger.warning("event bus redis read failed: %s", exc)
            return []
        events = []
        for item in raw:
            try:
                event = AgentEvent(**json.loads(item))
            except Exception:
                continue
            if event.seq > after_seq:
                events.append(event)
        return events

    # ------------------------------------------------------------------ #
    # Publishing
    # ------------------------------------------------------------------ #
    def publish(
        self,
        job_id,
        type,
        message,
        *,
        tool=None,
        level=EvidenceLevel.INFO.value,
        progress=None,
        payload=None,
    ):
        with self._lock:
            self._sequence[job_id] += 1
            seq = self._sequence[job_id]
            event = AgentEvent(
                job_id=job_id,
                seq=seq,
                type=type.value if isinstance(type, AgentEventType) else str(type),
                message=message,
                tool=tool,
                level=level,
                progress=progress,
                payload=payload or {},
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
            self._history[job_id].append(event)
            handlers = list(self._subscribers.get(job_id, []))

        for handler in handlers:
            try:
                handler(event)
            except Exception as exc:
                logger.warning("event subscriber failed: %s", exc)

        self._publish_redis(job_id, event)
        return event

    # ------------------------------------------------------------------ #
    # Subscribing
    # ------------------------------------------------------------------ #
    def subscribe(self, job_id, handler) -> None:
        with self._lock:
            self._subscribers[job_id].append(handler)

    def unsubscribe(self, job_id, handler) -> None:
        with self._lock:
            handlers = self._subscribers.get(job_id, [])
            if handler in handlers:
                handlers.remove(handler)

    def replay(self, job_id, after_seq=0):
        with self._lock:
            local = [e for e in self._history.get(job_id, []) if e.seq > after_seq]

        if self._redis_url:
            remote = self._replay_redis(job_id, after_seq)
            if remote:
                # The worker process is the source of truth when the queue
                # is enabled; merge both without duplicating sequence ids.
                seen = {e.seq for e in local}
                merged = list(local)
                for event in remote:
                    if event.seq not in seen:
                        seen.add(event.seq)
                        merged.append(event)
                return sorted(merged, key=lambda e: e.seq)

        return local

    def history(self, job_id):
        return self.replay(job_id, after_seq=0)

    def clear(self, job_id) -> None:
        with self._lock:
            self._history.pop(job_id, None)
            self._subscribers.pop(job_id, None)
            self._sequence.pop(job_id, None)


_bus = None
_bus_lock = threading.Lock()


def get_event_bus():
    """Return the process-wide event bus.

    The bus mirrors to Redis whenever the task queue is enabled, so a
    WebSocket client in the API process can follow a job that runs in a
    Celery worker.
    """
    global _bus
    with _bus_lock:
        if _bus is None:
            redis_url = None
            try:
                from services.core.config import get_settings

                settings = get_settings()
                if settings.use_queue:
                    redis_url = settings.redis_url
            except Exception:
                redis_url = None
            if not redis_url:
                redis_url = os.getenv("REDIS_URL") or None
            _bus = EventBus(redis_url=redis_url)
        return _bus
