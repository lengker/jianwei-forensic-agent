"""Pre-download the InsightFace ``buffalo_l`` bundle into the project cache.

The face detector loads the bundle lazily, but a first-use download stalls
a request for minutes. This script fetches it up front, into the
project-local cache (``INSIGHTFACE_HOME``), so the system drive stays
untouched and the first analysis is fast.
"""

from __future__ import annotations

import os
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
INSIGHTFACE_HOME = CACHE / "insightface"

#: The upstream release bundle published by the InsightFace project.
BUNDLE_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"

#: Files that must be present for the detector to work.
REQUIRED_SUFFIXES = ("det_10g.onnx", "w600k_r50.onnx")


def _download(url: str, target: Path) -> Path:
    """Download ``url`` to ``target`` unless it already exists."""
    if target.exists() and target.stat().st_size > 0:
        print(f"  already present: {target.name}")
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    print(f"  downloading {target.name} ...")

    request = urllib.request.Request(
        url, headers={"User-Agent": "forensic-agent-setup/1.0"}
    )
    with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as fh:
        total = int(response.headers.get("Content-Length") or 0)
        downloaded = 0
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            downloaded += len(chunk)
            if total:
                pct = downloaded * 100 // total
                print(f"\r  {target.name}: {pct}% ({downloaded / 1e6:.1f} MB)", end="")
    print()
    partial.replace(target)
    return target


def main() -> int:
    os.environ.setdefault("INSIGHTFACE_HOME", str(INSIGHTFACE_HOME))
    models_dir = INSIGHTFACE_HOME / "models"

    print(f"InsightFace home: {INSIGHTFACE_HOME}")
    archive = _download(BUNDLE_URL, CACHE / "buffalo_l.zip")

    bundle_dir = models_dir / "buffalo_l"
    if not bundle_dir.is_dir():
        print("  extracting ...")
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(models_dir)

    # The published archive is flat (the onnx files sit at the root), so
    # the files may need to be moved into the ``buffalo_l`` sub-directory
    # that InsightFace expects. Some mirrors do ship a ``buffalo_l/``
    # prefix, in which case the directory is already correct.
    if not any(bundle_dir.glob("*.onnx")) and any(models_dir.glob("*.onnx")):
        bundle_dir.mkdir(parents=True, exist_ok=True)
        for onnx in list(models_dir.glob("*.onnx")):
            target = bundle_dir / onnx.name
            if not target.exists():
                onnx.replace(target)
        print("  moved onnx files into models/buffalo_l/")

    present = sorted(p.name for p in bundle_dir.glob("*"))
    print(f"  bundle: {bundle_dir}")
    for name in present:
        size = (bundle_dir / name).stat().st_size
        print(f"    {name:<24} {size / 1e6:7.2f} MB")

    missing = [
        suffix
        for suffix in REQUIRED_SUFFIXES
        if not (bundle_dir / suffix).exists()
    ]
    if missing:
        print(f"\nMISSING required files: {missing}")
        return 1

    print("\nOK — the detector will use InsightFace from now on.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
