"""Verify the event stream works when the job runs in a Celery worker.

The agent publishes its evidence events in the worker process, so the
WebSocket in the API process must read them back from the shared Redis
history. This script checks that the stream still delivers the full
sequence of events in that setup.
"""

from __future__ import annotations

import asyncio
import json
import pathlib
import sys
import urllib.request

import websockets

ROOT = pathlib.Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "samples" / "sample_photo.jpg"
API = "http://127.0.0.1:8000"
WEB = "http://127.0.0.1:3000"


def _upload(base: str) -> str:
    boundary = "----wsqueue"
    payload = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{SAMPLE.name}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + SAMPLE.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(
        f"{base}/upload",
        data=payload,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())["job_id"]


async def _stream(host: str, job_id: str, timeout: float = 300.0) -> list[str]:
    url = f"ws://{host}/analysis/{job_id}/events?after_seq=0"
    seen: list[str] = []
    deadline = asyncio.get_event_loop().time() + timeout
    async with websockets.connect(url, open_timeout=20) as socket:
        while asyncio.get_event_loop().time() < deadline:
            try:
                raw = await asyncio.wait_for(socket.recv(), timeout=20)
            except asyncio.TimeoutError:
                break
            payload = json.loads(raw)
            kind = payload.get("type", "?")
            if kind == "ping":
                continue
            seen.append(kind)
            if kind == "report_ready":
                break
    return seen


def main() -> int:
    failures = []
    checks = []

    job_id = _upload(API)
    print(f"uploaded -> {job_id}")

    seen = asyncio.run(_stream("127.0.0.1:3000", job_id))
    print(f"events: {seen}")

    expected = [
        "job_created",
        "media_identified",
        "plan_created",
        "tool_started",
        "tool_finished",
        "score_fused",
        "report_ready",
    ]
    for kind in expected:
        if kind in seen:
            checks.append(f"received {kind}")
        else:
            failures.append(f"missing {kind}")

    if not failures:
        checks.append(f"{len(seen)} events delivered through the worker")

    print(json.dumps({"checks": checks, "failures": failures}, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
