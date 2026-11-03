"""Check that the agent event stream works through the Next.js proxy.

The browser opens the WebSocket against the Next origin, so the dev
server must forward the upgrade to the FastAPI backend.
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


def _upload() -> str:
    boundary = "----wscheck"
    payload = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{SAMPLE.name}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + SAMPLE.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(
        f"{API}/upload",
        data=payload,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())["job_id"]


async def main(host: str) -> int:
    job_id = _upload()
    print(f"job {job_id}")

    url = f"ws://{host}/analysis/{job_id}/events?after_seq=0"
    seen: list[str] = []
    try:
        async with websockets.connect(url, open_timeout=20) as socket:
            while len(seen) < 12:
                raw = await asyncio.wait_for(socket.recv(), timeout=25)
                payload = json.loads(raw)
                seen.append(payload.get("type", "?"))
                if payload.get("type") == "report_ready":
                    break
    except Exception as exc:
        print(f"FAILED: {type(exc).__name__}: {exc}")
        return 1

    print(f"OK via {host}: {seen}")
    return 0


if __name__ == "__main__":
    host = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1:3000"
    sys.exit(asyncio.run(main(host)))
