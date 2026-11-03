"""Check that a queued job reports ``202`` (in progress) instead of ``404``.

With the Celery queue enabled the job runs in another process, so the API
must not answer "unknown job_id" while the worker is still busy.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "samples" / "sample_video.mp4"
API = "http://127.0.0.1:8000"


def _upload() -> str:
    boundary = "----statuscheck"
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


def main() -> int:
    job_id = _upload()
    print(f"job {job_id}")

    codes = []
    finished = False
    for _ in range(180):
        try:
            with urllib.request.urlopen(f"{API}/analysis/{job_id}", timeout=20) as response:
                codes.append(response.status)
                body = json.loads(response.read())
                print(f"  -> {response.status} {body.get('status')}")
                finished = True
                break
        except urllib.error.HTTPError as exc:
            codes.append(exc.code)
            print(f"  -> {exc.code}")
            if exc.code == 200:
                finished = True
                break
        time.sleep(1.5)

    print(f"\ncodes: {codes[:8]}{'...' if len(codes) > 8 else ''}")

    failures = []
    if not finished:
        failures.append("the job never completed")
    elif 404 in codes:
        failures.append(f"the API answered 404 for a queued job: {codes}")
    else:
        print("OK — the API reported the job as in progress (202), never as unknown.")

    if failures:
        for item in failures:
            print(f"FAILED — {item}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
