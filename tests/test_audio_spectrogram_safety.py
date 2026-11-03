"""Audio analysis must never abort the interpreter.

Field failure: the audio job ran AASIST, then the spectrogram operator pulled in
librosa/numba, and the process died with

    LLVM ERROR: Symbol not found: __svml_cosf16_ha

That is an ``abort()`` inside llvmlite, not a Python exception — no try/except can
contain it, and because the Next dev server proxies ``/api/*`` to the API, one
audio upload took down every subsequent request. The numpy mel fallback is
therefore the default and librosa is opt-in.
"""

from __future__ import annotations

import numpy as np

from services.audio_forensics import spectrogram


def test_librosa_is_off_by_default(monkeypatch):
    monkeypatch.delenv("AUDIO_USE_LIBROSA", raising=False)
    monkeypatch.setattr(spectrogram, "_LIBROSA_OK", None)
    assert spectrogram._librosa_available() is False


def test_librosa_gate_follows_env_and_config(monkeypatch):
    """The switch itself is testable; actually importing librosa can abort the
    interpreter on this toolchain, so the import is never exercised in-process."""
    monkeypatch.setenv("AUDIO_USE_LIBROSA", "1")
    assert spectrogram._librosa_enabled() is True
    monkeypatch.setenv("AUDIO_USE_LIBROSA", "0")
    assert spectrogram._librosa_enabled() is False
    monkeypatch.delenv("AUDIO_USE_LIBROSA", raising=False)
    # No env override and no config flag → fall back to the config value (false).
    assert isinstance(spectrogram._librosa_enabled(), bool)


def test_numpy_mel_fallback_is_usable(monkeypatch):
    monkeypatch.setenv("AUDIO_USE_LIBROSA", "0")
    monkeypatch.setattr(spectrogram, "_LIBROSA_OK", None)
    sample_rate = 16000
    t = np.linspace(0, 1.0, sample_rate, endpoint=False)
    signal = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    mel, times = spectrogram.mel_spectrogram(signal, sample_rate, n_mels=64)
    assert mel.ndim == 2 and mel.shape[0] == 64
    assert times.shape[0] == mel.shape[1]
    assert np.isfinite(mel).all()
    # A pure tone must concentrate energy in a few mel bands, not be uniform.
    profile = mel.mean(axis=1)
    assert profile.max() > profile.mean() * 2