"""Probe the WebSocket auth behaviour in detail."""

from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

import websockets

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = "test-key-abc123"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


async def _probe(port: int, label: str, key: str | None) -> None:
    url = f"ws://127.0.0.1:{port}/analysis/job-probe/events?after_seq=0"
    if key is not None:
        url += f"&api_key={key}"
    print(f"--- {label}")
    print(f"    url: {url}")
    try:
        async with websockets.connect(url, open_timeout=10) as socket:
            print("    connect: OK")
            try:
                msg = await asyncio.wait_for(socket.recv(), timeout=6)
                print(f"    recv: {msg[:90]}")
            except asyncio.TimeoutError:
                print("    recv: TIMEOUT (connected, but silent)")
            except websockets.exceptions.ConnectionClosed as exc:
                print(f"    recv: CLOSED code={exc.code} reason={exc.reason}")
    except websockets.exceptions.InvalidStatusCode as exc:
        print(f"    connect: HTTP {exc.status_code} (rejected at handshake)")
    except Exception as exc:
        print(f"    connect: FAILED {type(exc).__name__}: {exc}")


def main() -> int:
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    env = dict(os.environ)
    env["API_KEY"] = KEY
    env["USE_QUEUE"] = "false"

    process = subprocess.Popen(
        [
            sys.executable, "-m", "uvicorn", "apps.api.main:app",
            "--host", "127.0.0.1", "--port", str(port),
        ],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )
    try:
        for _ in range(90):
            try:
                urllib.request.urlopen(f"{base}/health", timeout=3)
                break
            except urllib.error.HTTPError:
                break
            except Exception:
                time.sleep(1)

        async def run():
            await _probe(port, "no key", None)
            await _probe(port, "wrong key", "wrong-key")
            await _probe(port, "valid key", KEY)

        asyncio.run(run())
    finally:
        process.terminate()
        try:
            process.wait(timeout=15)
        except Exception:
            process.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
