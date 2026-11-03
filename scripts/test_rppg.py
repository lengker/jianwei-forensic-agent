"""Validate the rPPG extraction against a synthetic pulse signal."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from services.physiological.bpm_extractor import estimate_bpm  # noqa: E402
from services.physiological.rppg_core import chrom_rppg, green_rppg, pos_rppg  # noqa: E402
from services.physiological.snr_analyzer import signal_quality  # noqa: E402

FPS = 8.0
TRUE_HZ = 1.2  # 72 BPM


def synthetic(t_frames: int = 90, h: int = 120, w: int = 160, with_pulse: bool = True) -> np.ndarray:
    video = np.zeros((t_frames, h, w, 3), dtype=np.float32)
    video[..., 0] = 180
    video[..., 1] = 140
    video[..., 2] = 120
    t = np.arange(t_frames) / FPS
    if with_pulse:
        pulse = 1.0 + 0.05 * np.sin(2 * np.pi * TRUE_HZ * t)
        for i in range(t_frames):
            video[i, :, :, 1] = 140 * pulse[i]
    else:
        rng = np.random.default_rng(1)
        video += rng.normal(0, 1.5, video.shape)
    return video


def main() -> None:
    for label, video in (("with pulse", synthetic()), ("no pulse", synthetic(with_pulse=False))):
        print(f"--- {label} ---")
        for name, fn in (("pos", pos_rppg), ("chrom", chrom_rppg), ("green", green_rppg)):
            start = time.perf_counter()
            signal = fn(video, FPS)
            elapsed = (time.perf_counter() - start) * 1000
            info = estimate_bpm(signal, FPS)
            quality = signal_quality(signal, FPS, info.get("peak_frequency_hz", 0.0))
            print(
                f"  {name:6s} {elapsed:6.0f}ms  bpm={info['bpm']:6.1f}  "
                f"snr={quality['snr_db']:6.2f}  quality={quality['quality_score']:.3f}"
            )


if __name__ == "__main__":
    main()
