"""Measure how long a video analysis takes and on which device.

The video path is the heaviest: several spatial localizers run over a
frame budget on top of the audio and physiology operators. This script
reports the wall-clock time so the effect of the GPU can be seen.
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
    boundary = "----bench"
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
    started = time.time()

    body = None
    for _ in range(300):
        try:
            with urllib.request.urlopen(f"{API}/analysis/{job_id}", timeout=30) as response:
                if response.status == 200:
                    body = json.loads(response.read())
                    break
        except urllib.error.HTTPError:
            pass
        time.sleep(1)

    elapsed = time.time() - started
    if body is None:
        print("the job never completed")
        return 1

    print(f"job        {job_id}")
    print(f"wall clock {elapsed:.1f} s")
    print(f"status     {body.get('status')}")
    print(f"risk       {body.get('fusion', {}).get('risk_level')}")

    tools = body.get("tool_results", [])
    print(f"\noperators ({len(tools)}):")
    for tool in tools:
        print(
            f"  {tool.get('tool', '?'):<14} {tool.get('status', '?'):<6} "
            f"fake={tool.get('fake_score', 0):.3f} "
            f"rel={tool.get('reliability_score', 0):.2f}"
        )

    print(f"\nbackend: {body.get('backend', 'n/a')}")
    print(f"duration_ms: {body.get('duration_ms')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
