"""Audit every registered operator: is it really running its native backend?

``adapter_status()`` reports ``loaded`` only after an adapter has actually
been exercised, so this script runs one analysis per modality and then
reports which operators fell back to the heuristic implementation.

Usage::

    python scripts/audit_operators.py [base_url]
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"


def _post_multipart(url: str, path: Path) -> dict:
    boundary = "----auditboundary"
    filename = path.name
    payload = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()

    request = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.loads(response.read())


def _wait(base: str, job_id: str, timeout: float = 600.0) -> dict:
    import time

    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            result = _get_json(f"{base}/analysis/{job_id}")
            if result.get("status") == "completed" or "fusion" in result:
                return result
        except urllib.error.HTTPError as exc:
            if exc.code != 202:
                raise
        time.sleep(1.0)
    raise TimeoutError(f"job {job_id} did not finish")


def main(base: str = "http://127.0.0.1:8000") -> int:
    health = _get_json(f"{base}/health")
    registry = health["models"]

    print("=" * 74)
    print("OPERATOR AUDIT")
    print("=" * 74)
    print(f"{'operator':<16}{'configured':<12}{'runtime':<12}{'weight':<8}{'device'}")
    print("-" * 74)

    configured_native = []
    for name, meta in sorted(registry.items()):
        print(
            f"{name:<16}{meta['configured_backend']:<12}{meta['backend']:<12}"
            f"{meta['weight']:<8}{meta.get('device') or '-'}"
        )
        if meta["configured_backend"] == "native":
            configured_native.append(name)

    plan = [
        ("sample_photo.jpg", "image"),
        ("sample_tampered.jpg", "image"),
        ("sample_video.mp4", "video"),
        ("sample_audio.wav", "audio"),
    ]

    observed: dict[str, set[str]] = {}
    failures: list[str] = []

    for filename, modality in plan:
        path = SAMPLES / filename
        if not path.exists():
            failures.append(f"missing sample {filename}")
            continue
        upload = _post_multipart(f"{base}/upload", path)
        job_id = upload["job_id"]
        result = _wait(base, job_id)

        tools = result.get("tool_results", [])
        names = ", ".join(t["tool"] for t in tools)
        print(f"\n--- {filename} ({modality}) job={job_id}")
        print(f"    tools: {names}")

        for tool in tools:
            observed.setdefault(tool["tool"], set()).add(tool["backend"])
            if tool["status"] not in ("ok", "skipped"):
                failures.append(
                    f"{filename}: operator {tool['tool']} status={tool['status']}"
                )
            if tool["backend"] != "native" and tool["tool"] in configured_native:
                failures.append(
                    f"{filename}: operator {tool['tool']} fell back to "
                    f"{tool['backend']} (configured native)"
                )

    print("\n" + "=" * 74)
    print("NATIVE EXECUTION SUMMARY")
    print("=" * 74)
    native_ok, fallback = [], []
    for name in configured_native:
        backends = observed.get(name)
        if not backends:
            fallback.append((name, "never ran"))
        elif "native" in backends:
            native_ok.append(name)
        else:
            fallback.append((name, ",".join(sorted(backends))))

    for name in native_ok:
        print(f"  OK      {name}  -> native")
    for name, why in fallback:
        print(f"  FALLBACK {name}  -> {why}")

    print(f"\nnative: {len(native_ok)}/{len(configured_native)}")
    if failures:
        print("\nISSUES:")
        for item in failures:
            print(f"  ! {item}")
    else:
        print("\nNo issues found.")

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"))
