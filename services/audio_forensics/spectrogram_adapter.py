"""Spectrogram-based audio anomaly operator."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from schemas.forensic_result import Modality
from services.core.adapters import HeuristicAdapter
from services.core.logging import get_logger
from services.core.utils import clamp

logger = get_logger(__name__)


class SpectrogramAdapter(HeuristicAdapter):
    """Generates the mel spectrogram and scores spectral anomalies that are
    characteristic of vocoder-generated speech."""

    name = "spectrogram"
    modality = Modality.AUDIO
    default_backend = "heuristic"

    def heuristic_predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        from services.audio_forensics.spectrogram import (
            mel_spectrogram,
            plot_spectrogram,
            segment_energy_profile,
            spectral_anomalies,
        )

        samples = payload.get("samples")
        sample_rate = int(payload.get("sample_rate") or 16000)
        if samples is None:
            raise ValueError("spectrogram adapter requires 'samples'")
        samples = np.asarray(samples, dtype=np.float32)
        if samples.size == 0:
            return {
                "fake_score": 0.0,
                "status": "skipped",
                "reliability_score": 0.0,
                "warnings": ["empty audio signal"],
            }

        mel_db, times = mel_spectrogram(samples, sample_rate)
        anomalies = spectral_anomalies(mel_db)

        # Slicing / concatenation artefacts: abrupt energy jumps in the profile.
        profile = segment_energy_profile(samples, sample_rate)
        energies = [p["dBFS"] for p in profile]
        jump_count = 0
        for i in range(1, len(energies)):
            if abs(energies[i] - energies[i - 1]) > 12.0:
                jump_count += 1
        # Fraction of segment boundaries that jump, not a saturating count: the
        # old normalisation pinned this at 1.0 for any modulated signal, which
        # is why this operator returned exactly 0.500 for every audio file.
        boundaries = max(1, len(energies) - 1)
        discontinuity = clamp(jump_count / boundaries)

        flatness = clamp(anomalies.get("upper_band_flatness", 0.0) * 2.5)
        fake = clamp(0.6 * discontinuity + 0.4 * flatness)

        if len(energies) < 2 and "upper_band_flatness" not in anomalies:
            return {
                "fake_score": 0.5,
                "reliability_score": 0.0,
                "confidence": 0.0,
                "status": "inconclusive",
                "warnings": ["音频过短或无有效频谱特征，频谱指标不适用"],
                "metrics": dict(anomalies),
            }

        artifacts: List[str] = []
        out_dir = payload.get("artifact_dir")
        if out_dir is not None:
            uri = plot_spectrogram(
                mel_db,
                times,
                Path(out_dir) / f"{payload.get('stem', 'spectrogram')}_mel.png",
                title="Mel spectrogram",
            )
            if uri:
                artifacts.append(uri)

        return {
            "fake_score": fake,
            "reliability_score": 0.45,
            "confidence": clamp(fake * 0.45),
            "artifacts": artifacts,
            "metrics": {
                **anomalies,
                "energy_jumps": jump_count,
                "jump_fraction": round(discontinuity, 6),
                "segment_profile": profile[:120],
                "duration_sec": round(samples.size / max(1, sample_rate), 3),
            },
        }
