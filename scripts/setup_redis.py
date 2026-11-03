"""Install a Windows Redis server into the project folder.

The task queue needs a broker. On Windows there is no system Redis, so a
portable build is downloaded and unpacked under ``.runtime/redis`` — the
system drive is nearly full and must not be touched.

Redis 7 is preferred because redis-py negotiates RESP3 by default and the
older 5.0 builds answer ``unknown command 'HELLO'``.

Run once::

    python scripts/setup_redis.py
"""

from __future__ import annotations

import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".runtime"
REDIS_DIR = RUNTIME / "redis"

#: Redis 7.4 for Windows (msys2 build), with a 5.0 fallback.
CANDIDATES = [
    (
        "https://github.com/redis-windows/redis-windows/releases/download/"
        "7.4.0/Redis-7.4.0-Windows-x64-msys2.zip"
    ),
    (
        "https://github.com/tporadowski/redis/releases/download/"
        "v5.0.14.1/Redis-x64-5.0.14.1.zip"
    ),
]


def _download(url, target):
    if target.exists() and target.stat().st_size > 0:
        print(f"  cached: {target.name}")
        return True
    print(f"  downloading {target.name}")
    request = urllib.request.Request(
        url, headers={"User-Agent": "forensic-agent-setup/1.0"}
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            total = int(response.headers.get("Content-Length") or 0)
            downloaded = 0
            with target.open("wb") as fh:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = downloaded * 100 // total
                        print(f"\r  {pct}% ({downloaded / 1e6:.1f} MB)", end="")
    except Exception as exc:
        print(f"  failed: {exc}")
        return False
    print()
    return True


def _extract(archive):
    """Unpack the archive into ``.runtime/redis``."""
    print("  extracting ...")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(RUNTIME)

    nested = sorted(p for p in RUNTIME.glob("Redis-*") if p.is_dir())
    if nested:
        source = nested[0]
        REDIS_DIR.mkdir(parents=True, exist_ok=True)
        for item in source.iterdir():
            target = REDIS_DIR / item.name
            if not target.exists():
                shutil.move(str(item), str(target))
        shutil.rmtree(source, ignore_errors=True)
    else:
        REDIS_DIR.mkdir(parents=True, exist_ok=True)
        for pattern in ("*.exe", "*.conf", "*.txt"):
            for item in RUNTIME.glob(pattern):
                target = REDIS_DIR / item.name
                if not target.exists():
                    shutil.move(str(item), str(target))


def main() -> int:
    RUNTIME.mkdir(parents=True, exist_ok=True)

    if (REDIS_DIR / "redis-server.exe").exists():
        print(f"redis already installed at {REDIS_DIR}")
    else:
        ok = False
        for url in CANDIDATES:
            archive = RUNTIME / "redis.zip"
            if not _download(url, archive):
                continue
            _extract(archive)
            if (REDIS_DIR / "redis-server.exe").exists():
                ok = True
                break
        if not ok:
            print("FAILED: could not install redis")
            return 1

    print(f"redis-server : {REDIS_DIR / 'redis-server.exe'}")
    print(f"redis-cli    : {REDIS_DIR / 'redis-cli.exe'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
