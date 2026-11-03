"""Diagnose the discrimination between a clean and a spliced image."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from services.image_forensics.trufor_adapter import TruForAdapter  # noqa: E402


def analyze(path: Path) -> None:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = rgb.astype(np.float32).mean(axis=2)
    adapter = TruForAdapter()
    noise_map, reliability_map = adapter._noise_residual_analysis(gray)
    integrity = adapter._integrity_score(gray, noise_map)

    print(f"--- {path.name} ---")
    print(f"  integrity        = {integrity:.4f}  -> fake {1 - integrity:.4f}")
    print(f"  noise map mean   = {noise_map.mean():.4f}")
    print(f"  coverage >0.5    = {(noise_map > 0.5).mean():.4f}")
    print(f"  coverage >0.7    = {(noise_map > 0.7).mean():.4f}")
    print(f"  peak             = {noise_map.max():.4f}")
    print(f"  lap_var          = {cv2.Laplacian(gray, cv2.CV_32F).var():.2f}")
    edge = (cv2.Canny(gray.astype(np.uint8), 80, 160) > 0).mean()
    print(f"  edge density     = {edge:.4f}")
    print(f"  reliability mean = {reliability_map.mean():.4f}")


if __name__ == "__main__":
    for name in ("sample_photo.jpg", "sample_tampered.jpg"):
        analyze(ROOT / "data" / "samples" / name)
