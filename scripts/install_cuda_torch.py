"""Download the CUDA build of PyTorch into the project cache.

The wheels are large (~2.4 GB) and the connection is slow, so a plain
``pip install`` often stalls. This script fetches the wheels with curl,
which resumes a partial download automatically, then hands the local
files to pip.

Usage::

    python scripts/install_cuda_torch.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WHEEL_DIR = ROOT / ".cache" / "wheels"
INDEX = "https://download.pytorch.org/whl/cu121"

#: (package, version) pairs matching the CPU build already in use.
PACKAGES = [
    ("torch", "2.3.1+cu121"),
    ("torchvision", "0.18.1+cu121"),
]

#: The python tag this interpreter needs.
PY_TAG = f"cp{sys.version_info.major}{sys.version_info.minor}"


def _wheel_name(package: str, version: str) -> str:
    return f"{package}-{version}-{PY_TAG}-{PY_TAG}-win_amd64.whl"


def _download(url: str, target: Path) -> bool:
    """Fetch ``url`` into ``target``, resuming a partial download."""
    print(f"  downloading {target.name} ...")
    command = [
        "curl.exe",
        "-L",
        "--fail",
        "--retry",
        "8",
        "--retry-delay",
        "5",
        "--retry-all-errors",
        "-C",
        "-",
        "--connect-timeout",
        "30",
        "--speed-time",
        "120",
        "--speed-limit",
        "10000",
        "-o",
        str(target),
        url,
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  curl failed ({result.returncode}): {result.stderr[-300:]}")
        return False
    return target.exists() and target.stat().st_size > 0


def main() -> int:
    WHEEL_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("PIP_CACHE_DIR", str(ROOT / ".cache" / "pip"))

    wheels = []
    for package, version in PACKAGES:
        name = _wheel_name(package, version)
        target = WHEEL_DIR / name
        if target.exists() and target.stat().st_size > 0:
            print(f"cached: {name} ({target.stat().st_size / 1e6:.0f} MB)")
            wheels.append(target)
            continue

        url = f"{INDEX}/{name.replace('+', '%2B')}"
        if not _download(url, target):
            print(f"FAILED: could not download {name}")
            return 1
        print(f"  done ({target.stat().st_size / 1e6:.0f} MB)")
        wheels.append(target)

    print("\ninstalling from local wheels ...")
    command = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-index",
        "--no-deps",
        "--force-reinstall",
        *[str(w) for w in wheels],
    ]
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        return result.returncode

    print("\nverifying ...")
    import torch

    print(f"  torch     {torch.__version__}")
    print(f"  cuda      {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  device    {torch.cuda.get_device_name(0)}")
        print(f"  vram      {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
