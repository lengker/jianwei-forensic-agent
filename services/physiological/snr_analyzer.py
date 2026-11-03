"""rPPG signal quality analysis (SNR, periodicity, artifact ratio)."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from services.core.logging import get_logger

logger = get_logger(__name__)


def signal_quality(signal: np.ndarray, fps: float, peak_freq: float = 0.0) -> Dict[str, float]:
    """Assess the quality of an extracted rPPG waveform."""
    sig = np.asarray(signal, dtype=np.float64)
    if sig.size < 16 or fps <= 0:
        return {
            "snr_db": 0.0,
            "periodicity": 0.0,
            "artifact_ratio": 1.0,
            "quality_score": 0.0,
            "kurtosis": 0.0,
        }

    sig = sig - sig.mean()
    spectrum = np.abs(np.fft.rfft(sig * np.hanning(len(sig)))) ** 2
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / fps)

    band = (freqs >= 0.7) & (freqs <= 3.5)
    if peak_freq <= 0 and band.any():
        peak_freq = float(freqs[band][int(np.argmax(spectrum[band]))])

    peak_mask = np.abs(freqs - peak_freq) <= 0.15 if peak_freq else np.zeros_like(freqs, bool)
    noise_mask = band & (~peak_mask)
    peak_energy = float(spectrum[peak_mask].sum()) if peak_mask.any() else 0.0
    noise_energy = float(spectrum[noise_mask].mean()) if noise_mask.any() else 0.0
    snr = 10.0 * np.log10(peak_energy / (noise_energy + 1e-12) + 1e-12) if noise_energy else 30.0
    snr = float(max(0.0, snr))

    total_energy = float(spectrum[band].sum()) + 1e-12
    periodicity = float(np.clip(peak_energy / total_energy, 0.0, 1.0))

    # Artifact ratio: proportion of samples whose first difference is an outlier.
    diffs = np.abs(np.diff(sig))
    if diffs.size:
        thr = np.percentile(diffs, 98)
        artifact_ratio = float((diffs > thr).mean())
    else:
        artifact_ratio = 1.0

    kurtosis = float(_kurtosis(sig))
    quality = float(
        np.clip(
            0.4 * np.clip(snr / 12.0, 0, 1)
            + 0.35 * periodicity
            + 0.25 * (1.0 - artifact_ratio),
            0,
            1,
        )
    )

    return {
        "snr_db": round(snr, 4),
        "periodicity": round(periodicity, 4),
        "artifact_ratio": round(artifact_ratio, 4),
        "quality_score": round(quality, 4),
        "kurtosis": round(kurtosis, 4),
        "peak_frequency_hz": round(float(peak_freq), 4),
    }


def _kurtosis(signal: np.ndarray) -> float:
    centered = signal - signal.mean()
    std = centered.std()
    if std < 1e-12:
        return 0.0
    return float(np.mean((centered / std) ** 4) - 3.0)


def physiological_consistency(
    bpm_values: List[float],
    quality: Dict[str, float],
    min_bpm: float = 40.0,
    max_bpm: float = 200.0,
) -> Dict[str, float]:
    """Check whether the recovered heart rate is physiologically plausible."""
    values = [v for v in bpm_values if v > 0]
    if not values:
        return {"plausible": 0.0, "in_range_ratio": 0.0, "stability": 0.0}
    in_range = [1.0 if min_bpm <= v <= max_bpm else 0.0 for v in values]
    ratio = float(np.mean(in_range))
    stability = float(np.clip(1.0 - np.std(values) / 25.0, 0, 1))
    plausible = float(np.clip(0.6 * ratio + 0.4 * stability, 0, 1))
    return {
        "plausible": round(plausible, 4),
        "in_range_ratio": round(ratio, 4),
        "stability": round(stability, 4),
    }
