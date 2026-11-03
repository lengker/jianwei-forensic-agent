"""Report the readiness of the whole platform.

Checks, in order:

* the local CUDA / GPU situation
* the torch build and whether CUDA is usable
* the InsightFace weights
* the Redis broker
* the Celery worker
* the API and the web front end
* every registered operator and the backend it actually runs

Usage::

    python scripts/check_environment.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = "http://127.0.0.1:8000"
WEB = "http://127.0.0.1:3000"


def _ok(label: str, detail: str) -> dict:
    return {"check": label, "state": "OK", "detail": detail}


def _warn(label: str, detail: str) -> dict:
    return {"check": label, "state": "WARN", "detail": detail}


def _fail(label: str, detail: str) -> dict:
    return {"check": label, "state": "FAIL", "detail": detail}


def _http(url: str, timeout: float = 5.0):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, b""
    except Exception as exc:
        return None, str(exc).encode()


def check_torch() -> list[dict]:
    results = []
    try:
        import torch

        results.append(_ok("torch", torch.__version__))
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / 1e9
            results.append(
                _ok("cuda", f"{torch.version.cuda} on {name} ({vram:.1f} GB)")
            )
        else:
            results.append(
                _warn("cuda", "not available — the CPU build is installed")
            )
    except Exception as exc:
        results.append(_fail("torch", str(exc)))
    return results


def check_gpu() -> list[dict]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if result.returncode == 0 and result.stdout.strip():
            return [_ok("nvidia-smi", result.stdout.strip().splitlines()[0])]
        return [_warn("nvidia-smi", "no GPU reported")]
    except FileNotFoundError:
        return [_warn("nvidia-smi", "not installed")]
    except Exception as exc:
        return [_warn("nvidia-smi", str(exc))]


def check_insightface() -> list[dict]:
    home = Path(os.environ.get("INSIGHTFACE_HOME", ROOT / ".cache" / "insightface"))
    bundle = home / "models" / "buffalo_l"
    det = bundle / "det_10g.onnx"
    if det.exists():
        size = det.stat().st_size / 1e6
        return [_ok("insightface", f"buffalo_l cached at {bundle} (det {size:.0f} MB)")]
    return [
        _warn(
            "insightface",
            f"weights missing — run scripts/fetch_insightface.py (looked in {bundle})",
        )
    ]


def check_redis() -> list[dict]:
    cli = ROOT / ".runtime" / "redis" / "redis-cli.exe"
    if not cli.exists():
        return [_fail("redis", "not installed — run scripts/setup_redis.py")]
    try:
        result = subprocess.run(
            [str(cli), "ping"], capture_output=True, text=True, timeout=15
        )
        if "PONG" in result.stdout:
            version = subprocess.run(
                [str(cli), "info", "server"], capture_output=True, text=True, timeout=15
            ).stdout
            for line in version.splitlines():
                if line.startswith("redis_version"):
                    return [_ok("redis", line.strip())]
            return [_ok("redis", "responding")]
        return [_fail("redis", "not responding on 6379")]
    except Exception as exc:
        return [_fail("redis", str(exc))]


def check_api() -> list[dict]:
    status, body = _http(f"{API}/health")
    if status == 200:
        try:
            data = json.loads(body)
            queue = data.get("queue", {})
            return [
                _ok(
                    "api",
                    f"up — queue={'celery' if queue.get('use_queue') else 'inline'}, "
                    f"gpu={'yes' if data.get('gpu', {}).get('available') else 'no'}",
                )
            ]
        except Exception:
            return [_ok("api", "up")]
    if status is None:
        return [_fail("api", "not reachable on :8000")]
    return [_fail("api", f"HTTP {status}")]


def check_web() -> list[dict]:
    status, _ = _http(f"{WEB}/")
    if status == 200:
        return [_ok("web", "up on :3000")]
    if status is None:
        return [_fail("web", "not reachable on :3000")]
    return [_fail("web", f"HTTP {status}")]


def check_operators() -> list[dict]:
    status, body = _http(f"{API}/health")
    if status != 200:
        return [_warn("operators", "api unavailable")]
    try:
        models = json.loads(body).get("models", {})
    except Exception:
        return [_warn("operators", "unreadable health payload")]

    native = [n for n, m in models.items() if m.get("backend") == "native"]
    heuristic = [n for n, m in models.items() if m.get("backend") == "heuristic"]
    detail = f"{len(native)} native, {len(heuristic)} heuristic"
    return [_ok("operators", detail)]


def check_celery() -> list[dict]:
    cli = ROOT / ".runtime" / "redis" / "redis-cli.exe"
    if not cli.exists():
        return [_warn("celery", "redis not installed")]
    try:
        result = subprocess.run(
            [str(cli), "--scan", "--pattern", "celery-task-meta-*"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        keys = result.stdout.split()
        if keys:
            return [_ok("celery", f"{len(keys)} task(s) recorded in redis")]
        return [_warn("celery", "no task metadata yet")]
    except Exception as exc:
        return [_warn("celery", str(exc))]


def main() -> int:
    sections = [
        ("gpu", check_gpu()),
        ("torch", check_torch()),
        ("insightface", check_insightface()),
        ("redis", check_redis()),
        ("celery", check_celery()),
        ("api", check_api()),
        ("web", check_web()),
        ("operators", check_operators()),
    ]

    failed = 0
    for name, results in sections:
        print(f"\n[{name}]")
        for item in results:
            marker = {"OK": "  ok  ", "WARN": " warn ", "FAIL": " FAIL "}[item["state"]]
            print(f"{marker} {item['check']:<14} {item['detail']}")
            if item["state"] == "FAIL":
                failed += 1

    print()
    if failed:
        print(f"{failed} check(s) failed.")
        return 1
    print("all checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
