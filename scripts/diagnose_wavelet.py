"""Calibrate the wavelet and noise operators on the sample images."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pywt  # noqa: E402


def block_scores(gray: np.ndarray, block: int = 32):
    coeffs = pywt.dwt2(gray, "haar", mode="symmetric")
    detail = np.abs(coeffs[0]) + np.abs(coeffs[1][0]) + np.abs(coeffs[1][1])
    h, w = gray.shape
    rows, cols = max(1, h // block), max(1, w // block)
    stats = np.zeros((rows, cols))
    for r in range(rows):
        for c in range(cols):
            tile = detail[r * block: (r + 1) * block, c * block: (c + 1) * block]
            stats[r, c] = float(tile.mean()) if tile.size else 0.0
    med = float(np.median(stats))
    mad = float(np.median(np.abs(stats - med))) + 1e-9
    z = (stats - med) / (1.4826 * mad)
    return stats, z, med, mad


def analyze(path: Path) -> None:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    stats, z, med, mad = block_scores(gray)

    top = np.sort(z.flatten())[-8:]
    print(f"--- {path.name} ---")
    print(f"  median={med:.4f} mad={mad:.4f}")
    print(f"  z: max={z.max():.2f} p90={np.percentile(z,90):.2f} top8mean={top.mean():.2f}")
    print(f"  frac z>3: {(z>3).mean():.4f}   frac z>6: {(z>6).mean():.4f}")

    # Also check the finest HH band energy per block.
    coeffs = pywt.dwt2(gray, "haar", mode="symmetric")
    hh = coeffs[1][2]
    hh_blocks = []
    h, w = hh.shape
    for r in range(max(1, h // 32)):
        for c in range(max(1, w // 32)):
            tile = hh[r * 32: (r + 1) * 32, c * 32: (c + 1) * 32]
            if tile.size:
                hh_blocks.append(float(np.mean(np.abs(tile))))
    hh_blocks = np.array(hh_blocks)
    hh_med = np.median(hh_blocks)
    hh_mad = np.median(np.abs(hh_blocks - hh_med)) + 1e-9
    hh_z = (hh_blocks - hh_med) / (1.4826 * hh_mad)
    print(f"  HH z: max={hh_z.max():.2f} top8mean={np.sort(hh_z)[-8:].mean():.2f}")


if __name__ == "__main__":
    for name in ("sample_photo.jpg", "sample_tampered.jpg"):
        analyze(ROOT / "data" / "samples" / name)
