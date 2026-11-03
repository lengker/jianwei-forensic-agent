"""Audio pre-processing: resampling, normalisation, silence trimming."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from services.core.logging import get_logger

logger = get_logger(__name__)


def normalize(samples: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """Peak-normalise a waveform."""
    sig = np.asarray(samples, dtype=np.float32)
    peak = float(np.max(np.abs(sig))) if sig.size else 0.0
    if peak < 1e-6:
        return sig
    return (sig / peak * target_peak).astype(np.float32)


def trim_silence(
    samples: np.ndarray, sample_rate: int, threshold_db: float = -40.0, keep_pad: float = 0.1
) -> np.ndarray:
    """Remove leading/trailing silence."""
    sig = np.asarray(samples, dtype=np.float32)
    if sig.size == 0:
        return sig
    amplitude = np.abs(sig)
    threshold = 10 ** (threshold_db / 20.0)
    above = np.where(amplitude > threshold)[0]
    if above.size == 0:
        return sig
    pad = int(keep_pad * sample_rate)
    start = max(0, above[0] - pad)
    end = min(sig.size, above[-1] + pad)
    return sig[start:end]


def pre_emphasis(samples: np.ndarray, coefficient: float = 0.97) -> np.ndarray:
    """Pre-emphasis filter used before MFCC extraction."""
    sig = np.asarray(samples, dtype=np.float32)
    if sig.size < 2:
        return sig
    out = np.empty_like(sig)
    out[0] = sig[0]
    out[1:] = sig[1:] - coefficient * sig[:-1]
    return out


def compute_statistics(samples: np.ndarray, sample_rate: int) -> Dict[str, float]:
    """Basic acoustic statistics of a waveform."""
    sig = np.asarray(samples, dtype=np.float32)
    if sig.size == 0:
        return {}
    duration = sig.size / max(1, sample_rate)
    rms = float(np.sqrt(np.mean(sig**2)))
    peak = float(np.max(np.abs(sig)))
    zcr = float(np.mean(np.abs(np.diff(np.sign(sig))) > 0))
    return {
        "duration_sec": round(duration, 4),
        "rms": round(rms, 8),
        "peak": round(peak, 8),
        "zcr": round(zcr, 6),
        "dBFS": round(20 * np.log10(rms + 1e-12), 3),
        "clipping_ratio": round(float(np.mean(np.abs(sig) > 0.99)), 6),
    }


def segment(samples: np.ndarray, segment_sec: float, sample_rate: int, overlap: float = 0.5):
    """Split a waveform into overlapping segments."""
    seg_len = int(segment_sec * sample_rate)
    step = max(1, int(seg_len * (1 - overlap)))
    for start in range(0, max(1, len(samples) - seg_len + 1), step):
        chunk = samples[start: start + seg_len]
        if chunk.size == seg_len:
            yield start / sample_rate, chunk
