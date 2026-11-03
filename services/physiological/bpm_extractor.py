"""Heart-rate and BPM extraction from an rPPG waveform."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from services.core.logging import get_logger

logger = get_logger(__name__)


def estimate_bpm(signal: np.ndarray, fps: float) -> Dict[str, float]:
    """Estimate BPM via spectral peak with harmonic correction."""
    sig = np.asarray(signal, dtype=np.float64)
    if sig.size < 16 or fps <= 0:
        return {"bpm": 0.0, "confidence": 0.0, "snr": 0.0}

    sig = sig - sig.mean()
    window = np.hanning(len(sig))
    spectrum = np.abs(np.fft.rfft(sig * window))
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / fps)

    band = (freqs >= 0.7) & (freqs <= 3.5)  # 42 - 210 BPM
    if not band.any():
        return {"bpm": 0.0, "confidence": 0.0, "snr": 0.0}

    band_freqs = freqs[band]
    band_spectrum = spectrum[band]
    peak_idx = int(np.argmax(band_spectrum))
    peak_freq = float(band_freqs[peak_idx])

    # Sub-band refinement around the peak.
    lo = max(0, peak_idx - 3)
    hi = min(len(band_spectrum), peak_idx + 4)
    refined = band_spectrum[lo:hi]
    if refined.size:
        weights = refined / (refined.sum() + 1e-9)
        peak_freq = float((band_freqs[lo:hi] * weights).sum())

    bpm = peak_freq * 60.0
    snr = compute_snr(sig, peak_freq, fps)
    peak_power = float(band_spectrum[peak_idx])
    total_power = float(band_spectrum.sum()) + 1e-9
    concentration = peak_power / total_power
    confidence = float(np.clip(0.5 * concentration + 0.5 * np.clip(snr / 10.0, 0, 1), 0, 1))

    return {
        "bpm": round(bpm, 2),
        "confidence": round(confidence, 4),
        "snr": round(snr, 4),
        "peak_frequency_hz": round(peak_freq, 4),
        "spectral_concentration": round(concentration, 4),
    }


def compute_snr(signal: np.ndarray, peak_freq: float, fps: float) -> float:
    """SNR (dB) of the cardiac peak versus the surrounding band energy."""
    sig = np.asarray(signal, dtype=np.float64)
    if sig.size < 16:
        return 0.0
    sig = sig - sig.mean()
    spectrum = np.abs(np.fft.rfft(sig * np.hanning(len(sig)))) ** 2
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / fps)

    peak_mask = np.abs(freqs - peak_freq) <= 0.12
    noise_mask = (freqs >= 0.7) & (freqs <= 3.5) & (~peak_mask)
    if not noise_mask.any() or not peak_mask.any():
        return 0.0
    peak_energy = float(spectrum[peak_mask].sum())
    noise_energy = float(spectrum[noise_mask].sum()) / max(1, int(noise_mask.sum()))
    if noise_energy <= 0:
        return 30.0
    snr = 10.0 * np.log10((peak_energy / max(1, int(peak_mask.sum()))) / noise_energy + 1e-12)
    return float(max(0.0, snr))


def heart_rate_series(signal: np.ndarray, fps: float, window_sec: float = 2.0) -> List[Dict[str, float]]:
    """Sliding-window heart-rate estimates."""
    sig = np.asarray(signal, dtype=np.float64)
    window = int(window_sec * fps)
    if sig.size < window or window < 8:
        return []
    stride = max(1, window // 2)
    series: List[Dict[str, float]] = []
    for start in range(0, sig.size - window + 1, stride):
        chunk = sig[start: start + window]
        info = estimate_bpm(chunk, fps)
        series.append(
            {
                "time": round(start / fps, 3),
                "bpm": info["bpm"],
                "confidence": info["confidence"],
                "snr": info["snr"],
            }
        )
    return series


def bpm_variability(series: List[Dict[str, float]]) -> float:
    """Standard deviation of the BPM series (ms)."""
    values = [s["bpm"] for s in series if s.get("bpm", 0) > 0]
    if len(values) < 3:
        return 0.0
    return float(np.std(values))
