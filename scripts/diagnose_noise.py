"""Calibrate the image operators on the sample images."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402


def analyze(path: Path) -> None:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    residual = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.2))
    h, w = residual.shape
    block = max(16, min(h, w) // 16)
    rows, cols = max(1, h // block), max(1, w // block)
    stats = np.zeros((rows, cols))
    for r in range(rows):
        for c in range(cols):
            tile = residual[r * block: (r + 1) * block, c * block: (c + 1) * block]
            stats[r, c] = float(tile.std()) if tile.size else 0.0
    med = float(np.median(stats))
    mad = float(np.median(np.abs(stats - med)))
    scale = max(1.4826 * mad, 1e-6)
    z = np.abs(stats - med) / scale
    score = np.clip(z / 3.0, 0, 1)

    print(f"--- {path.name} ---")
    print(f"  residual std: median={med:.4f} mad={mad:.4f}")
    print(f"  z: max={z.max():.2f} p90={np.percentile(z,90):.2f}")
    print(f"  frac z>3 (tiles): {(z>3).mean():.4f}")
    print(f"  score map: mean={score.mean():.4f} max={score.max():.4f}")
    print(f"  frac score>0.35: {(score>0.35).mean():.4f}")
    top = np.sort(score.flatten())[-16:]
    print(f"  top16 mean={top.mean():.4f}")

    # jpeg blockiness
    dh = np.abs(np.diff(gray, axis=0)).sum(axis=1)
    dw = np.abs(np.diff(gray, axis=1)).sum(axis=0)
    rm = np.zeros_like(gray); cm = np.zeros_like(gray)
    ri = [i for i in range(len(dh)) if i % 8 == 0]
    ci = [i for i in range(len(dw)) if i % 8 == 0]
    rm[ri, :] = dh[ri][:, None]
    cm[:, ci] = dw[ci][None, :]
    comb = rm + cm
    cmed = float(np.median(comb)); cmad = float(np.median(np.abs(comb - cmed)))
    cz = np.clip((comb - cmed) / max(1.4826*cmad, 1e-6) / 4.0, 0, 1)
    print(f"  jpeg: med={cmed:.1f} mad={cmad:.1f} frac>0.35={(cz>0.35).mean():.4f}")


if __name__ == "__main__":
    for name in ("sample_photo.jpg", "sample_tampered.jpg"):
        analyze(ROOT / "data" / "samples" / name)
