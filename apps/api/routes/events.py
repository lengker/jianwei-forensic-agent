"""WebSocket endpoint streaming the agent's structured evidence events."""

from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect

from services.core.auth import reject_unauthorized, verify_api_key
from services.core.events import get_event_bus
from services.core.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["events"])

#: How often the stream looks for new events when they are produced by a
#: separate worker process.
POLL_INTERVAL = 0.4


@router.websocket("/analysis/{job_id}/events")
async def analysis_events(
    websocket: WebSocket,
    job_id: str,
    after_seq: int = Query(default=0),
    api_key: str = Query(default=""),
) -> None:
    """Stream evidence-chain events for a job.

    The client receives a replay of past events first (so late subscribers do
    not miss anything) and then live updates.

    When ``API_KEY`` is configured the key must be supplied either as the
    ``api_key`` query parameter or as an ``X-API-Key`` header; browsers
    cannot set headers on a WebSocket handshake.
    """
    header_key = websocket.headers.get("x-api-key")
    if not verify_api_key(x_api_key=header_key, api_key=api_key):
        logger.warning("rejected events stream for %s: invalid API key", job_id)
        await reject_unauthorized(websocket)
        return

    await websocket.accept()
    bus = get_event_bus()
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def handler(event) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    bus.subscribe(job_id, handler)

    # The highest sequence number that has already been delivered.
    last_seq = after_seq

    try:
        # Replay history.
        for event in bus.replay(job_id, after_seq=after_seq):
            await websocket.send_text(
                json.dumps(event.model_dump(mode="json"), ensure_ascii=False)
            )
            last_seq = max(last_seq, event.seq)

        # Live stream.
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=POLL_INTERVAL)
            except asyncio.TimeoutError:
                # When the job runs in a Celery worker the events are
                # published in another process, so the in-process queue
                # stays empty. The shared history is polled instead.
                for event in bus.replay(job_id, after_seq=last_seq):
                    await websocket.send_text(
                        json.dumps(event.model_dump(mode="json"), ensure_ascii=False)
                    )
                    last_seq = max(last_seq, event.seq)
                await websocket.send_text(
                    json.dumps({"type": "ping", "job_id": job_id})
                )
                continue

            if event.seq <= last_seq:
                continue
            last_seq = event.seq
            await websocket.send_text(
                json.dumps(event.model_dump(mode="json"), ensure_ascii=False)
            )
    except WebSocketDisconnect:
        logger.info("client disconnected from events stream for %s", job_id)
    except Exception as exc:
        logger.warning("events stream error for %s: %s", job_id, exc)
    finally:
        bus.unsubscribe(job_id, handler)
