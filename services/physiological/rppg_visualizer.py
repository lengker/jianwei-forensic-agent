"""Rendering of rPPG waveforms and BPM charts as PNG artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from services.core.logging import get_logger
from services.core.utils import artifact_uri

logger = get_logger(__name__)


def plot_rppg(
    signal: np.ndarray,
    fps: float,
    out_path: Path,
    title: str = "rPPG waveform",
    bpm: Optional[float] = None,
) -> Optional[str]:
    """Render the rPPG waveform to a PNG file."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        logger.warning("plot_rppg: matplotlib unavailable (%s)", exc)
        return None

    sig = np.asarray(signal, dtype=np.float64)
    if sig.size == 0:
        return None

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    times = np.arange(len(sig)) / max(1e-6, fps)

    fig, axes = plt.subplots(2, 1, figsize=(9, 4.5), height_ratios=[3, 1.2])
    axes[0].plot(times, sig, linewidth=1.0, color="#e05252")
    axes[0].set_title(title)
    axes[0].set_xlabel("time (s)")
    axes[0].set_ylabel("amplitude")
    axes[0].grid(alpha=0.25)

    if bpm and bpm > 0:
        axes[0].axvline(0, color="none")
        axes[0].set_xlabel(f"time (s) — estimated heart rate: {bpm:.1f} BPM")

    # Spectrum inset.
    spectrum = np.abs(np.fft.rfft(sig - sig.mean()))
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / max(1e-6, fps))
    band = (freqs >= 0.5) & (freqs <= 4.0)
    axes[1].plot(freqs[band], spectrum[band], color="#3b82f6")
    axes[1].set_xlabel("frequency (Hz)")
    axes[1].set_ylabel("magnitude")
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=120)
    plt.close(fig)
    return artifact_uri(out_path)


def plot_bpm_series(
    series: List[Dict[str, float]],
    out_path: Path,
    title: str = "Heart-rate timeline",
) -> Optional[str]:
    """Render the BPM-over-time series."""
    if not series:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        logger.warning("plot_bpm_series: matplotlib unavailable (%s)", exc)
        return None

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    times = [s["time"] for s in series]
    bpm = [s["bpm"] for s in series]

    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(times, bpm, marker="o", linewidth=1.4, color="#10b981")
    ax.set_title(title)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("BPM")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=120)
    plt.close(fig)
    return artifact_uri(out_path)
