"""Audio extraction and resampling."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from services.core.logging import get_logger

logger = get_logger(__name__)


def load_audio(
    path: Path,
    sample_rate: int = 16000,
    mono: bool = True,
    offset: float = 0.0,
    duration: Optional[float] = None,
) -> Tuple[np.ndarray, int]:
    """Load an audio file as a float32 waveform.

    Tries soundfile first, then ffmpeg (via PyAV), then the standard library
    ``wave`` module, so the platform works in minimal environments too.
    """
    path = Path(path)

    for loader in (_load_with_soundfile, _load_with_pyav, _load_with_wave):
        try:
            samples, rate = loader(path)
        except Exception as exc:
            logger.debug("%s failed for %s: %s", loader.__name__, path, exc)
            continue
        if samples is None or samples.size == 0:
            continue
        samples, sample_rate = _process(
            samples, rate, sample_rate, mono, offset, duration
        )
        return samples, sample_rate

    raise RuntimeError(f"unable to decode audio from {path}")


def _load_with_soundfile(path: Path) -> Tuple[np.ndarray, int]:
    import soundfile as sf

    samples, rate = sf.read(str(path), dtype="float32", always_2d=False)
    return np.asarray(samples, dtype=np.float32), int(rate)


def _load_with_pyav(path: Path) -> Tuple[np.ndarray, int]:
    import av

    chunks = []
    rate = 16000
    with av.open(str(path)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise RuntimeError("no audio stream")
        rate = int(stream.rate or rate)
        resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=rate)
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
        # Flush the resampler.
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))

    if not chunks:
        raise RuntimeError("no audio decoded")
    return np.concatenate(chunks).astype(np.float32) / 32768.0, rate


def _load_with_wave(path: Path) -> Tuple[np.ndarray, int]:
    import wave

    with wave.open(str(path), "rb") as wf:
        rate = wf.getframerate()
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}.get(width)
    if dtype is None:
        raise RuntimeError(f"unsupported sample width {width}")
    samples = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    if width == 1:
        samples = (samples - 128.0) / 128.0
    else:
        samples = samples / float(2 ** (8 * width - 1))
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, int(rate)


def _process(
    samples: np.ndarray,
    rate: int,
    target_rate: int,
    mono: bool,
    offset: float,
    duration: Optional[float],
) -> Tuple[np.ndarray, int]:
    samples = np.asarray(samples, dtype=np.float32)
    if mono and samples.ndim > 1:
        # Downmix multi-channel audio (e.g., (N, 2) from soundfile) before resampling
        if samples.shape[0] <= 8 and samples.shape[-1] > 8:
            samples = samples.mean(axis=0)
        else:
            samples = samples.mean(axis=-1)
    if offset > 0:
        start = int(offset * rate)
        samples = samples[start:]
    if duration:
        samples = samples[: int(duration * rate)]
    if rate != target_rate:
        samples = _resample(samples, rate, target_rate)
        rate = target_rate
    if not mono and samples.ndim == 1:
        samples = samples[:, None]
    return samples, rate


def _resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Anti-aliased polyphase FIR resampling (prevents high-frequency fold-back spoofing artefacts)."""
    if source_rate == target_rate or samples.size == 0:
        return samples
    try:
        import math
        from scipy.signal import resample_poly

        g = math.gcd(int(source_rate), int(target_rate))
        up = int(target_rate) // g
        down = int(source_rate) // g
        # Cap huge prime ratios by rounding to 100 Hz grid if needed
        if up > 512 or down > 512:
            g2 = math.gcd(int(round(source_rate / 100.0)), int(round(target_rate / 100.0)))
            up = max(1, int(round(target_rate / 100.0)) // max(1, g2))
            down = max(1, int(round(source_rate / 100.0)) // max(1, g2))
        return resample_poly(samples, up, down, axis=0).astype(np.float32)
    except Exception:
        duration = samples.shape[0] / float(source_rate)
        target_length = max(1, int(round(duration * target_rate)))
        source_positions = np.linspace(0, samples.shape[0] - 1, num=target_length)
        xp = np.arange(samples.shape[0])
        if samples.ndim == 1:
            return np.interp(source_positions, xp, samples).astype(np.float32)
        cols = [
            np.interp(source_positions, xp, samples[:, ch]).astype(np.float32)
            for ch in range(samples.shape[1])
        ]
        return np.stack(cols, axis=1)


def extract_from_video(path: Path, sample_rate: int = 16000) -> Tuple[np.ndarray, int]:
    """Extract the audio track of a video file."""
    return load_audio(path, sample_rate=sample_rate, mono=True)
