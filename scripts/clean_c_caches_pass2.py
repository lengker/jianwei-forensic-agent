"""Second-pass cleanup for browser/thumbnail caches on C:."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

USER = Path.home()
LOCAL = Path(os.environ["LOCALAPPDATA"])

EXTRA = [
    LOCAL / "Microsoft" / "Windows" / "INetCache",
    LOCAL / "Microsoft" / "Windows" / "Explorer" / "thumbcache_*.db",
    LOCAL / "Google" / "Chrome" / "User Data" / "Default" / "Cache",
    LOCAL / "Google" / "Chrome" / "User Data" / "Default" / "Code Cache",
    LOCAL / "Google" / "Chrome" / "User Data" / "Default" / "GPUCache",
    LOCAL / "Google" / "Chrome" / "User Data" / "ShaderCache",
    LOCAL / "ms-playwright",
    LOCAL / "pip" / "Cache",
    LOCAL / "npm-cache",
    LOCAL / "Yarn" / "Cache",
    USER / "AppData" / "Local" / "Temp",
]


def folder_size(path: Path) -> int:
    total = 0
    if not path.exists() and "*" not in path.name:
        return 0
    if "*" in path.name:
        for match in path.parent.glob(path.name):
            try:
                total += match.stat().st_size if match.is_file() else 0
            except OSError:
                pass
        return total
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                pass
    return total


def clear(path: Path) -> tuple[int, str]:
    if "*" in path.name:
        size = folder_size(path)
        for match in path.parent.glob(path.name):
            try:
                match.unlink(missing_ok=True)
            except OSError:
                pass
        return size, "cleaned" if size else "missing"
    if not path.exists():
        return 0, "missing"
    size = folder_size(path)
    for child in list(path.iterdir()) if path.is_dir() else []:
        try:
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
        except OSError:
            pass
    if path.is_file():
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
    return size, "cleaned"


def free_gb() -> float:
    import ctypes

    free = ctypes.c_ulonglong(0)
    total = ctypes.c_ulonglong(0)
    ctypes.windll.kernel32.GetDiskFreeSpaceExW(
        ctypes.c_wchar_p("C:\\"),
        ctypes.pointer(free),
        ctypes.pointer(total),
        None,
    )
    return free.value / 1e9


def main() -> int:
    before = free_gb()
    print(f"C: free before: {before:.2f} GB")
    for target in EXTRA:
        size, status = clear(target)
        if status != "missing" or size:
            print(f"  {status:8} {size/1e6:7.1f} MB  {target}")
    after = free_gb()
    print(f"C: free after:  {after:.2f} GB (+{after-before:.2f} GB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
