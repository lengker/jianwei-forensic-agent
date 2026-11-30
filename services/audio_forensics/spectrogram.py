"""Mel / linear spectrogram generation and artifact visualization."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from services.core.logging import get_logger

logger = get_logger(__name__)

# librosa is optional and can fail to initialise (numba/ABI issues); probe once.
_LIBROSA_OK: Optional[bool] = None

#: Opt-in switch. On this project's Windows + numpy 1.26 + Anaconda stack, the
#: librosa/numba JIT aborts the interpreter with
#: ``LLVM ERROR: Symbol not found: __svml_cosf16_ha`` — an abort, not an
#: exception, so no try/except can contain it and the whole API process dies.
#: The numpy mel fallback below is therefore the default; set
#: ``options.use_librosa: true`` (or ``AUDIO_USE_LIBROSA=1``) only after
#: verifying librosa works in *your* environment.
def _librosa_enabled() -> bool:
    import os

    env = (os.getenv("AUDIO_USE_LIBROSA") or "").strip().lower()
    if env in ("1", "true", "yes"):
        return True
    if env in ("0", "false", "no"):
        return False
    try:
        from services.core.config import get_settings

        spec = get_settings().model("spectrogram")
        options = (getattr(spec, "options", None) or {}) if spec else {}
        return bool(options.get("use_librosa", False))
    except Exception:
        return False


def _librosa_available() -> bool:
    global _LIBROSA_OK
    if not _librosa_enabled():
        _LIBROSA_OK = False
        return False
    if _LIBROSA_OK is None:
        try:
            import librosa

            # The lazy loader only defers the real import; probe the actual call
            # so a broken numba/librosa install is detected immediately.
            librosa.feature.melspectrogram(
                y=np.zeros(2048, dtype=np.float32), sr=16000, n_mels=16
            )
            _LIBROSA_OK = True
        except Exception as exc:  # pragma: no cover - environment dependent
            logger.warning("librosa unusable (%s); using numpy mel fallback", exc)
            _LIBROSA_OK = False
    return _LIBROSA_OK


def mel_spectrogram(
    samples: np.ndarray,
    sample_rate: int,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
    fmin: float = 20.0,
    fmax: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute a log-mel spectrogram. Returns ``(mel_db, times)``."""
    sig = np.asarray(samples, dtype=np.float32)
    fmax = fmax or sample_rate / 2.0
    if _librosa_available():
        try:
            import librosa

            mel = librosa.feature.melspectrogram(
                y=sig,
                sr=sample_rate,
                n_fft=n_fft,
                hop_length=hop_length,
                n_mels=n_mels,
                fmin=fmin,
                fmax=fmax,
                power=2.0,
            )
            mel_db = librosa.power_to_db(mel, ref=np.max)
            times = librosa.frames_to_time(
                np.arange(mel.shape[1]), sr=sample_rate, hop_length=hop_length
            )
            return mel_db.astype(np.float32), times.astype(np.float32)
        except Exception as exc:
            logger.warning("librosa mel failed (%s); using numpy fallback", exc)
    return _numpy_mel(sig, sample_rate, n_fft, hop_length, n_mels, fmin, fmax)


def _numpy_mel(
    samples: np.ndarray,
    sample_rate: int,
    n_fft: int,
    hop_length: int,
    n_mels: int,
    fmin: float,
    fmax: float,
) -> Tuple[np.ndarray, np.ndarray]:
    import numpy as np

    win = np.hanning(n_fft).astype(np.float32)
    frames = 1 + (len(samples) - n_fft) // hop_length if len(samples) >= n_fft else 1
    if len(samples) < n_fft:
        samples = np.pad(samples, (0, n_fft - len(samples)))
        frames = 1
    spec = np.zeros((n_fft // 2 + 1, frames), dtype=np.float32)
    for i in range(frames):
        seg = samples[i * hop_length: i * hop_length + n_fft] * win
        spec[:, i] = np.abs(np.fft.rfft(seg)) ** 2

    freqs = np.linspace(0, sample_rate / 2.0, spec.shape[0])
    mel_points = _hz_to_mel(np.linspace(fmin, fmax, n_mels + 2))
    bin_idx = np.floor(_mel_to_hz(mel_points) / (sample_rate / 2.0) * spec.shape[0]).astype(int)
    bin_idx = np.clip(bin_idx, 0, spec.shape[0] - 1)

    mel = np.zeros((n_mels, frames), dtype=np.float32)
    for m in range(n_mels):
        lo, mid, hi = bin_idx[m], bin_idx[m + 1], bin_idx[m + 2]
        if hi <= lo:
            continue
        mel[m] = spec[lo:hi].sum(axis=0)
    mel_db = 10 * np.log10(mel + 1e-10)
    times = np.arange(frames) * hop_length / sample_rate
    return mel_db.astype(np.float32), times.astype(np.float32)


def _hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def spectral_anomalies(mel_db: np.ndarray) -> Dict[str, float]:
    """Quantify spectral anomalies associated with vocoder artefacts.

    Synthesised speech often shows an unnaturally smooth long-term spectrum,
    over-smoothed formants and a lack of natural high-frequency noise floor.
    """
    if mel_db.size == 0:
        return {}

    # Long-term average spectrum smoothness (second difference energy).
    ltas = mel_db.mean(axis=1)
    curvature = float(np.mean(np.abs(np.diff(ltas, n=2)))) if ltas.size > 2 else 0.0

    # Frame-to-frame spectral variance: natural speech is more dynamic.
    frame_var = float(np.mean(np.var(mel_db, axis=1)))

    # High-frequency energy floor relative to the low band.
    n = mel_db.shape[0]
    low = float(np.mean(mel_db[: max(1, n // 3)]))
    high = float(np.mean(mel_db[max(1, (2 * n) // 3):]))
    hf_ratio = float(high - low)

    # Spectral flatness in the upper band: vocoders tend to flatten it.
    upper = mel_db[max(1, (2 * n) // 3):]
    diff = np.diff(upper, axis=1)
    flatness = float(np.mean(np.exp(np.mean(np.abs(diff), axis=0))) / (np.mean(np.abs(diff)) + 1e-9))

    return {
        "spectral_curvature": round(curvature, 4),
        "frame_variance": round(frame_var, 4),
        "hf_ratio_db": round(hf_ratio, 4),
        "upper_band_flatness": round(flatness, 4),
    }


def plot_spectrogram(
    mel_db: np.ndarray,
    times: np.ndarray,
    out_path: Path,
    title: str = "Mel spectrogram",
    highlight: Optional[Tuple[float, float]] = None,
) -> Optional[str]:
    """Render the mel spectrogram to a PNG file."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        logger.warning("plot_spectrogram: matplotlib unavailable (%s)", exc)
        return None

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    extent = [float(times[0]), float(times[-1]) if len(times) else 1.0, 0, mel_db.shape[0]]
    ax.imshow(mel_db, aspect="auto", origin="lower", extent=extent, cmap="magma")
    if highlight:
        ax.axvspan(highlight[0], highlight[1], color="red", alpha=0.25)
    ax.set_title(title)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("mel bin")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=120)
    plt.close(fig)
    from services.core.utils import artifact_uri

    return artifact_uri(out_path)


def segment_energy_profile(
    samples: np.ndarray, sample_rate: int, segment_sec: float = 1.0
) -> List[Dict[str, float]]:
    """Per-segment RMS / zero-crossing profile used for the audio timeline."""
    seg_len = max(1, int(segment_sec * sample_rate))
    profile: List[Dict[str, float]] = []
    for start in range(0, len(samples), seg_len):
        chunk = samples[start: start + seg_len]
        if chunk.size == 0:
            continue
        rms = float(np.sqrt(np.mean(chunk**2)))
        zcr = float(np.mean(np.abs(np.diff(np.sign(chunk))) > 0))
        profile.append(
            {
                "time": round(start / sample_rate, 3),
                "rms": round(rms, 8),
                "zcr": round(zcr, 6),
                "dBFS": round(20 * np.log10(rms + 1e-12), 3),
            }
        )
    return profile


def plot_audio_forensics(
    samples: np.ndarray,
    sample_rate: int,
    out_path: Path,
    *,
    window_scores: Optional[List[float]] = None,
    window_times: Optional[List[float]] = None,
    title: str = "Waveform & Linear STFT Spectrum (0–8 kHz)",
    threshold: float = 0.58,
) -> Optional[str]:
    """Render waveform + window spoof risk + linear 0–8 kHz STFT spectrogram."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        logger.warning("plot_audio_forensics: matplotlib unavailable (%s)", exc)
        return None

    sig = np.asarray(samples, dtype=np.float32).reshape(-1)
    if sig.size < 64:
        return None
    sr = max(1, int(sample_rate))
    dur = sig.size / float(sr)

    # Linear-scale STFT (preserves 4–8 kHz neural vocoder artefacts)
    n_fft = 512
    hop = 160
    win = np.hanning(n_fft).astype(np.float32)
    padded = sig if sig.size >= n_fft else np.pad(sig, (0, n_fft - sig.size))
    n_frames = max(1, 1 + (padded.size - n_fft) // hop)
    spec = np.empty((n_fft // 2 + 1, n_frames), dtype=np.float32)
    for i in range(n_frames):
        seg = padded[i * hop : i * hop + n_fft] * win
        spec[:, i] = np.abs(np.fft.rfft(seg))
    spec_db = 20.0 * np.log10(spec + 1e-6)
    vmax = float(np.percentile(spec_db, 99.5))
    vmin = max(vmax - 72.0, float(np.percentile(spec_db, 5.0)))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_w, ax_s) = plt.subplots(
        2, 1, figsize=(10.4, 5.2), gridspec_kw={"height_ratios": [1.0, 1.85]}, sharex=True
    )
    fig.patch.set_facecolor("#ffffff")

    # Downsample waveform cleanly for sharp plotting
    max_pts = 4000
    step = max(1, sig.size // max_pts)
    t_wave = np.arange(0, sig.size, step, dtype=np.float32) / float(sr)
    y_wave = sig[::step]
    ax_w.set_facecolor("#f8fafd")
    ax_w.plot(t_wave, y_wave, color="#2859e8", linewidth=0.75, alpha=0.88)
    ax_w.set_ylim(-1.05, 1.05)
    ax_w.set_ylabel("Amp", fontsize=9, color="#475b75")
    ax_w.set_title(title, fontsize=11, fontweight="semibold", color="#182c47", pad=8)
    ax_w.grid(color="#e2eaf4", linewidth=0.6)

    if window_scores and window_times and len(window_scores) == len(window_times):
        ax_r = ax_w.twinx()
        ax_r.plot(
            window_times,
            window_scores,
            color="#dc3545",
            linewidth=1.8,
            marker="o",
            markersize=3.5,
            label="Spoof Risk",
        )
        ax_r.axhline(threshold, color="#f59e0b", linestyle="--", linewidth=1.0, alpha=0.8)
        ax_r.set_ylim(-0.04, 1.06)
        ax_r.set_ylabel("Risk", fontsize=9, color="#c74146")
        ax_r.tick_params(axis="y", colors="#c74146", labelsize=8)
        half_w = (window_times[1] - window_times[0]) * 0.5 if len(window_times) > 1 else dur * 0.5
        for wt, ws in zip(window_times, window_scores):
            if ws >= threshold:
                ax_w.axvspan(max(0.0, wt - half_w), min(dur, wt + half_w), color="#ef4444", alpha=0.14)

    ax_s.imshow(
        spec_db,
        aspect="auto",
        origin="lower",
        extent=[0.0, max(dur, 0.05), 0.0, sr / 2000.0],
        cmap="magma",
        vmin=vmin,
        vmax=vmax,
    )
    ax_s.set_ylabel("Freq (kHz)", fontsize=9, color="#475b75")
    ax_s.set_xlabel("Time (s)", fontsize=9, color="#475b75")
    for ax in (ax_w, ax_s):
        ax.tick_params(labelsize=8.5, colors="#475b75")
        for spine in ax.spines.values():
            spine.set_color("#d7e1ef")

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=130)
    plt.close(fig)
    from services.core.utils import artifact_uri

    return artifact_uri(out_path)


def plot_phase_residual_map(
    samples: np.ndarray,
    sample_rate: int,
    out_path: Path,
    *,
    title: str = "LFCC Spectral Delta & Phase Group-Delay Residual",
) -> Optional[str]:
    """Render temporal spectral delta + frequency-axis phase group-delay residual."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        logger.warning("plot_phase_residual_map: matplotlib unavailable (%s)", exc)
        return None

    sig = np.asarray(samples, dtype=np.float32).reshape(-1)
    if sig.size < 64:
        return None
    sr = max(1, int(sample_rate))
    dur = sig.size / float(sr)

    n_fft = 512
    hop = 160
    win = np.hanning(n_fft).astype(np.float32)
    padded = sig if sig.size >= n_fft else np.pad(sig, (0, n_fft - sig.size))
    n_frames = max(2, 1 + (padded.size - n_fft) // hop)
    stft = np.empty((n_fft // 2, n_frames), dtype=np.complex64)
    for i in range(n_frames):
        start = min(i * hop, max(0, padded.size - n_fft))
        seg = padded[start : start + n_fft] * win
        stft[:, i] = np.fft.rfft(seg)[: n_fft // 2]

    log_mag = np.log(np.abs(stft) + 1e-6)
    log_norm = (log_mag - log_mag.mean()) / (log_mag.std() + 1e-5)
    delta_t = np.diff(log_norm, axis=1, prepend=log_norm[:, :1])

    phase = np.angle(stft)
    dphi = np.diff(phase, axis=0, prepend=phase[:1, :])
    gd = np.arctan2(np.sin(dphi), np.cos(dphi)) / np.pi

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.4, 5.2), sharex=True)
    fig.patch.set_facecolor("#ffffff")
    extent = [0.0, max(dur, 0.05), 0.0, sr / 2000.0]

    ax1.imshow(delta_t, aspect="auto", origin="lower", extent=extent, cmap="RdBu_r", vmin=-2.2, vmax=2.2)
    ax1.set_title(title, fontsize=11, fontweight="semibold", color="#182c47", pad=8)
    ax1.set_ylabel("Delta (kHz)", fontsize=9, color="#475b75")

    ax2.imshow(gd, aspect="auto", origin="lower", extent=extent, cmap="twilight", vmin=-1.0, vmax=1.0)
    ax2.set_ylabel("Phase GD (kHz)", fontsize=9, color="#475b75")
    ax2.set_xlabel("Time (s)", fontsize=9, color="#475b75")

    for ax in (ax1, ax2):
        ax.tick_params(labelsize=8.5, colors="#475b75")
        for spine in ax.spines.values():
            spine.set_color("#d7e1ef")

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=130)
    plt.close(fig)
    from services.core.utils import artifact_uri

    return artifact_uri(out_path)
