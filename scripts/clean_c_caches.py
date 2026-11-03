"""Clean regenerable caches and temp files on the system drive.

Only touches known cache/temp locations. Does NOT delete documents,
source code, or application settings.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

USER = Path.home()
LOCAL = Path(os.environ.get("LOCALAPPDATA", USER / "AppData" / "Local"))
ROAMING = Path(os.environ.get("APPDATA", USER / "AppData" / "Roaming"))
WINDIR = Path(os.environ.get("WINDIR", r"C:\Windows"))

TARGETS = [
    LOCAL / "Temp",
    WINDIR / "Temp",
    LOCAL / "CrashDumps",
    USER / ".cache" / "huggingface",
    USER / ".cache" / "torch",
    USER / ".cache" / "whisper",
    USER / ".cache" / "gdown",
    USER / ".cache" / "modelscope",
    USER / ".cache" / "codex-runtimes",
    USER / ".insightface",
    LOCAL / "uv",
    LOCAL / "pip" / "Cache",
    ROAMING / "Cursor" / "Cache",
    ROAMING / "Cursor" / "CachedData",
    ROAMING / "Cursor" / "CachedExtensionVSIXs",
    ROAMING / "Cursor" / "logs",
    ROAMING / "Cursor" / "snapshots",
    ROAMING / "Cursor" / "WebStorage",
    ROAMING / "Cursor" / "GPUCache",
    ROAMING / "Cursor" / "Code Cache",
    LOCAL / "@deepseek-aidsh-desktop-updater",
]


def folder_size(path: Path) -> int:
    total = 0
    try:
        for root, _dirs, files in os.walk(path):
            for name in files:
                try:
                    total += (Path(root) / name).stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    return total


def free_bytes(drive: str = "C:\\") -> int:
    import ctypes

    free = ctypes.c_ulonglong(0)
    total = ctypes.c_ulonglong(0)
    ctypes.windll.kernel32.GetDiskFreeSpaceExW(
        ctypes.c_wchar_p(drive),
        ctypes.pointer(free),
        ctypes.pointer(total),
        None,
    )
    return int(free.value)


def clear_path(path: Path) -> tuple[int, str]:
    if not path.exists():
        return 0, "missing"
    size = folder_size(path)
    try:
        if path.is_file():
            path.unlink(missing_ok=True)
        else:
            # Delete contents first so locked files don't abort the whole tree.
            for child in list(path.iterdir()):
                try:
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        child.unlink(missing_ok=True)
                except OSError:
                    pass
            # Keep the root folder if Windows recreates Temp.
            if path.name.lower() not in {"temp"}:
                shutil.rmtree(path, ignore_errors=True)
        return size, "cleaned"
    except Exception as exc:
        return size, f"partial ({exc})"


def main() -> int:
    before = free_bytes()
    print(f"C: free before: {before / 1e9:.2f} GB")
    attempted = 0
    for target in TARGETS:
        size, status = clear_path(target)
        if size or status != "missing":
            print(f"  {status:10} {size / 1e6:8.1f} MB  {target}")
            attempted += size
    after = free_bytes()
    print(f"\nattempted reclaim: {attempted / 1e9:.2f} GB")
    print(f"C: free after:  {after / 1e9:.2f} GB")
    print(f"actually freed: {(after - before) / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
