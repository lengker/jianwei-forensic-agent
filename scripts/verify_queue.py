"""Verify the Celery + Redis task queue end to end.

Confirms that a job submitted to the API is picked up by a Celery
worker, executed by the worker process and written back to the result
store.

Usage::

    python scripts/verify_queue.py
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "samples" / "sample_photo.jpg"
API = "http://127.0.0.1:8000"
REDIS_CLI = ROOT / ".runtime" / "redis" / "redis-cli.exe"


def _upload() -> str:
    boundary = "----queuecheck"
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


def _redis(*args: str) -> str:
    result = subprocess.run(
        [str(REDIS_CLI), *args], capture_output=True, text=True, timeout=30
    )
    return result.stdout.strip()


def main() -> int:
    failures = []
    checks = []

    health = json.loads(urllib.request.urlopen(f"{API}/health", timeout=30).read())
    use_queue = health.get("queue", {}).get("use_queue")
    if use_queue:
        checks.append("API reports use_queue=true")
    else:
        failures.append(f"API reports use_queue={use_queue}, expected true")
        print(json.dumps({"checks": checks, "failures": failures}, indent=2))
        return 1

    length = _redis("LLEN", "forensic")
    checks.append(f"redis queue length before submit: {length or '0'}")

    job_id = _upload()
    print(f"uploaded -> {job_id}")

    deadline = time.time() + 600
    finished = False
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{API}/analysis/{job_id}", timeout=30) as response:
                if response.status == 200:
                    body = json.loads(response.read())
                    if body.get("status") == "completed":
                        finished = True
                        break
        except urllib.error.HTTPError as exc:
            # 202 = still running, 404 = the worker has not written the
            # result yet. Both mean "keep waiting".
            if exc.code not in (202, 404):
                break
        except Exception:
            pass
        time.sleep(3)

    if finished:
        checks.append(f"job {job_id} completed through the queue")
    else:
        failures.append(f"job {job_id} did not complete within the timeout")

    keys = _redis("--scan", "--pattern", "celery-task-meta-*").split()
    if keys:
        checks.append(f"celery task metadata stored ({len(keys)} key(s))")
    else:
        failures.append("no celery task metadata found in redis")

    print(json.dumps({"checks": checks, "failures": failures}, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
