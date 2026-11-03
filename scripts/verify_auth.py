"""Verify that the API-key gate protects every route.

Starts a second API instance with ``API_KEY`` set and checks that the
HTTP routes and the WebSocket stream all reject missing or wrong keys.
"""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import websockets

ROOT = pathlib.Path(__file__).resolve().parents[1]
KEY = "test-key-abc123"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _request(base, path, key=None, method="GET", data=None):
    headers = {"X-API-Key": key} if key else {}
    request = urllib.request.Request(
        f"{base}{path}", headers=headers, method=method, data=data
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code
    except Exception as exc:
        return f"error: {exc}"


async def _ws_status(port, job_id, key):
    url = f"ws://127.0.0.1:{port}/analysis/{job_id}/events?after_seq=0"
    if key:
        url += f"&api_key={key}"
    try:
        async with websockets.connect(url, open_timeout=10) as socket:
            # A job with no history sends nothing until the ping interval
            # elapses, so a successful handshake is what matters here.
            try:
                await asyncio.wait_for(socket.recv(), timeout=8)
            except asyncio.TimeoutError:
                pass
            return "connected"
    except websockets.exceptions.InvalidStatus as exc:
        return f"rejected: HTTP {exc.response.status_code}"
    except Exception as exc:
        return f"rejected: {type(exc).__name__}"


def main() -> int:
    port = _free_port()
    base = f"http://127.0.0.1:{port}"

    env = dict(os.environ)
    env["API_KEY"] = KEY
    env["USE_QUEUE"] = "false"
    env["PYTHONPATH"] = str(ROOT)

    process = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn", "apps.api.main:app",
            "--host", "127.0.0.1", "--port", str(port),
        ],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )

    failures = []
    checks = []

    try:
        ready = False
        for _ in range(90):
            try:
                urllib.request.urlopen(f"{base}/health", timeout=3)
                ready = True
                break
            except urllib.error.HTTPError:
                ready = True
                break
            except Exception:
                time.sleep(1)
        if not ready:
            print("server did not start")
            return 1

        cases = [
            ("/health", None, 401, "GET"),
            ("/health", "wrong-key", 401, "GET"),
            ("/health", KEY, 200, "GET"),
            ("/models", None, 401, "GET"),
            ("/models", KEY, 200, "GET"),
            ("/analysis/job-nonexistent", None, 401, "GET"),
            ("/analysis/job-nonexistent", KEY, 404, "GET"),
            ("/report/job-nonexistent", None, 401, "GET"),
            ("/upload", None, 401, "POST"),
            ("/upload", KEY, 422, "POST"),
        ]
        for path, key, expected, method in cases:
            got = _request(base, path, key, method=method)
            label = f"{method} {path} key={'none' if key is None else ('wrong' if key != KEY else 'valid')}"
            if got == expected:
                checks.append(f"{label} -> {got}")
            else:
                failures.append(f"{label} -> {got}, expected {expected}")

        status = asyncio.run(_ws_status(port, "job-nonexistent", None))
        if "rejected" in status:
            checks.append(f"websocket without key -> {status}")
        else:
            failures.append(f"websocket without key -> {status}, expected rejection")

        status = asyncio.run(_ws_status(port, "job-nonexistent", "wrong-key"))
        if "rejected" in status:
            checks.append(f"websocket with wrong key -> {status}")
        else:
            failures.append(f"websocket with wrong key -> {status}, expected rejection")

        status = asyncio.run(_ws_status(port, "job-nonexistent", KEY))
        if status == "connected":
            checks.append("websocket with valid key -> connected")
        else:
            failures.append(f"websocket with valid key -> {status}, expected connected")
    finally:
        process.terminate()
        try:
            process.wait(timeout=15)
        except Exception:
            process.kill()

    print(json.dumps({"checks": checks, "failures": failures}, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
