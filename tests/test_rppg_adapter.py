"""Tests for the rPPG signal extraction and the physiological operator."""

from __future__ import annotations

import numpy as np
import pytest

from services.physiological.bpm_extractor import estimate_bpm
from services.physiological.rppg_core import chrom_rppg, green_rppg, pos_rppg
from services.physiological.snr_analyzer import signal_quality

FPS = 8.0
TRUE_HZ = 1.2  # 72 BPM


def _synthetic(with_pulse: bool = True, frames: int = 90) -> np.ndarray:
    video = np.zeros((frames, 120, 160, 3), dtype=np.float32)
    video[..., 0] = 180
    video[..., 1] = 140
    video[..., 2] = 120
    t = np.arange(frames) / FPS
    if with_pulse:
        pulse = 1.0 + 0.05 * np.sin(2 * np.pi * TRUE_HZ * t)
        for i in range(frames):
            video[i, :, :, 1] = 140 * pulse[i]
    else:
        rng = np.random.default_rng(1)
        video += rng.normal(0, 1.5, video.shape)
    return video


@pytest.mark.parametrize("extractor", [pos_rppg, chrom_rppg, green_rppg])
def test_extractor_recovers_heart_rate(extractor):
    signal = extractor(_synthetic(), FPS)
    assert signal.size > 0
    info = estimate_bpm(signal, FPS)
    assert abs(info["bpm"] - TRUE_HZ * 60) < 12.0


def test_signal_quality_separates_real_from_fake():
    good_signal = pos_rppg(_synthetic(), FPS)
    bad_signal = pos_rppg(_synthetic(with_pulse=False), FPS)

    good = estimate_bpm(good_signal, FPS)
    bad = estimate_bpm(bad_signal, FPS)

    good_quality = signal_quality(good_signal, FPS, good["peak_frequency_hz"])
    bad_quality = signal_quality(bad_signal, FPS, bad["peak_frequency_hz"])

    assert good_quality["snr_db"] > bad_quality["snr_db"]
    assert good_quality["periodicity"] > bad_quality["periodicity"]
    assert good_quality["quality_score"] > bad_quality["quality_score"]


def test_rppg_adapter_on_video(sample_video):
    from services.core.registry import get_adapter
    from services.media.frame_sampler import FrameSampler

    frames = FrameSampler().sample(sample_video)
    assert len(frames) >= 10

    video = np.stack([f.image for f in frames], axis=0)
    adapter = get_adapter("rppg")
    result = adapter.run({"video": video, "fps": FPS, "frames": frames})

    assert result.status in ("ok", "skipped")
    assert 0.0 <= result.fake_score <= 1.0
    if result.status == "ok":
        assert "bpm" in result.metrics
        assert "snr_db" in result.metrics


def test_bpm_extractor_rejects_empty_signal():
    info = estimate_bpm(np.zeros(0, dtype=np.float32), FPS)
    assert info["bpm"] == 0.0
