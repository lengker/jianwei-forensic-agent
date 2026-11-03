"""Start the whole platform: Redis, Celery worker, API and web front end.

Every component is launched as a separate process with its output written
to ``.runtime/logs``. The script waits for the API to answer before
reporting success.

Usage::

    python scripts/run_stack.py            # start everything
    python scripts/run_stack.py --stop     # stop everything
    python scripts/run_stack.py --status   # show what is running
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".runtime"
LOGS = RUNTIME / "logs"
REDIS_DIR = RUNTIME / "redis"
REDIS_DATA = RUNTIME / "redis-data"

API_PORT = 8000
WEB_PORT = 3000

#: Ports that belong to this stack.
MANAGED_PORTS = {API_PORT, WEB_PORT, 6379}


def _port_pid(port: int) -> int | None:
    """Return the PID listening on ``port`` (Windows only)."""
    if os.name != "nt":
        return None
    try:
        result = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f"(Get-NetTCPConnection -LocalPort {port} -State Listen "
                f"-ErrorAction SilentlyContinue).OwningProcess",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        value = result.stdout.strip().splitlines()
        return int(value[0]) if value and value[0].strip() else None
    except Exception:
        return None


def _kill_port(port: int) -> None:
    pid = _port_pid(port)
    if pid:
        print(f"  stopping pid {pid} on port {port}")
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)


def _start(name: str, command: list[str], cwd: Path | None = None) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    out = (LOGS / f"{name}.log").open("w", encoding="utf-8")
    err = (LOGS / f"{name}.err.log").open("w", encoding="utf-8")
    creationflags = 0
    if os.name == "nt":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP
    subprocess.Popen(
        command,
        cwd=str(cwd or ROOT),
        stdout=out,
        stderr=err,
        creationflags=creationflags,
    )
    print(f"  started {name}")


def _wait_http(url: str, timeout: float = 120.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                if response.status < 500:
                    return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def start() -> int:
    RUNTIME.mkdir(parents=True, exist_ok=True)
    REDIS_DATA.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    # Free the managed ports.
    for port in sorted(MANAGED_PORTS):
        _kill_port(port)
    time.sleep(2)

    print("starting redis ...")
    redis_server = REDIS_DIR / "redis-server.exe"
    if not redis_server.exists():
        print(f"  missing {redis_server} — run scripts/setup_redis.py")
        return 1
    # The Windows build is an msys2 binary: it resolves the config path
    # against its own root, so a relative path is used.
    _start(
        "redis",
        [str(redis_server), "..\\..\\configs\\redis.conf"],
        cwd=REDIS_DIR,
    )
    time.sleep(4)

    print("starting celery worker ...")
    _start(
        "celery",
        [
            sys.executable,
            "-m",
            "celery",
            "-A",
            "apps.worker.tasks.celery_app",
            "worker",
            "--loglevel",
            "info",
            "--pool",
            "solo",
            "-Q",
            "forensic",
        ],
    )

    print("starting api ...")
    _start(
        "api",
        [
            sys.executable,
            "-m",
            "uvicorn",
            "apps.api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(API_PORT),
        ],
    )

    print("starting web ...")
    npm = "npm.cmd" if os.name == "nt" else "npm"
    _start("web", [npm, "run", "dev"], cwd=ROOT / "apps" / "web")

    print("\nwaiting for the api ...")
    if not _wait_http(f"http://127.0.0.1:{API_PORT}/health", timeout=180):
        print("  api did not become ready — see .runtime/logs/api.err.log")
        return 1
    print("  api ready")

    print("waiting for the web front end ...")
    if not _wait_http(f"http://127.0.0.1:{WEB_PORT}/", timeout=180):
        print("  web did not become ready — see .runtime/logs/web.err.log")
        return 1
    print("  web ready")

    # The Celery worker has no port, so it is checked through its log.
    time.sleep(4)
    celery_log = LOGS / "celery.err.log"
    if celery_log.exists() and "ready." in celery_log.read_text(
        encoding="utf-8", errors="ignore"
    ):
        print("  celery ready")
    else:
        print("  celery did not report ready — see .runtime/logs/celery.err.log")

    print(f"\nweb  http://127.0.0.1:{WEB_PORT}")
    print(f"api  http://127.0.0.1:{API_PORT}/docs")
    print(f"logs {LOGS}")
    return 0


def stop() -> int:
    print("stopping ...")
    for port in sorted(MANAGED_PORTS):
        _kill_port(port)
    return 0


def status() -> int:
    state = {}
    for port in sorted(MANAGED_PORTS):
        pid = _port_pid(port)
        state[str(port)] = pid or "stopped"
    print(json.dumps(state, indent=2))
    return 0


def prepare() -> int:
    """Run every installation step needed before the first start."""
    steps = [
        ("cache directories", [sys.executable, str(ROOT / "scripts" / "setup_env.py")]),
        ("redis", [sys.executable, str(ROOT / "scripts" / "setup_redis.py")]),
        ("insightface weights", [sys.executable, str(ROOT / "scripts" / "fetch_insightface.py")]),
        ("cuda torch", [sys.executable, str(ROOT / "scripts" / "install_cuda_torch.py")]),
    ]
    for name, command in steps:
        print(f"\n=== {name} ===")
        result = subprocess.run(command, cwd=str(ROOT))
        if result.returncode != 0:
            print(f"step failed: {name}")
            return result.returncode
    print("\nall preparation steps finished")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stop", action="store_true", help="stop every component")
    parser.add_argument("--status", action="store_true", help="show what is running")
    parser.add_argument(
        "--prepare", action="store_true", help="install redis, weights and CUDA torch"
    )
    args = parser.parse_args()

    if args.prepare:
        return prepare()
    if args.stop:
        return stop()
    if args.status:
        return status()
    return start()


if __name__ == "__main__":
    sys.exit(main())
