"""LFCC + Phase-Residual SE-ResNet2D Audio Anti-Spoofing Operator (`lfcc_audio`).

Complements raw-waveform AASIST with an orthogonal frequency-phase representation:
  Channel 0: Log-Power Linear-Scale STFT Spectrogram (preserves 4-8 kHz vocoder artefacts
             that Mel compression blurs!)
  Channel 1: Temporal First-Order Delta Spectrogram (captures neural codec frame-boundary glitches)
  Channel 2: Instantaneous Phase Group-Delay Residual (captures phase-vocoder / neural TTS phase lock)

Trained on disjoint ASVspoof2019_LA + Modern Voice-Cloning speech corpus.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from schemas.forensic_result import Modality
from services.core.adapters import ForensicModelAdapter
from services.core.logging import get_logger
from services.core.utils import clamp

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHT = PROJECT_ROOT / "models" / "lfcc_audio" / "weights" / "lfcc_resnet_best.pt"


def extract_3ch_spec_phase(wave_batch: torch.Tensor, n_fft: int = 512, hop: int = 160) -> torch.Tensor:
    """Convert (B, T) 16kHz waveform tensor into (B, 3, 256, T_frames) spectral-phase tensor."""
    win = torch.hann_window(n_fft, device=wave_batch.device, dtype=torch.float32)
    stft = torch.stft(
        wave_batch.float(),
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=win,
        return_complex=True,
    )  # (B, 257, F_t)
    stft = stft[:, :256, :]  # drop Nyquist -> (B, 256, F_t)
    mag = stft.abs().clamp_min(1e-6)
    log_mag = torch.log(mag)
    # Per-utterance mean/std normalization
    log_norm = (log_mag - log_mag.mean(dim=(1, 2), keepdim=True)) / (log_mag.std(dim=(1, 2), keepdim=True) + 1e-5)

    # Channel 1: Temporal delta
    delta_t = F.pad(log_norm[:, :, 1:] - log_norm[:, :, :-1], (1, 0))

    # Channel 2: Wrapped frequency-axis phase derivative (group delay proxy)
    phase = torch.angle(stft)
    dphi = phase[:, 1:, :] - phase[:, :-1, :]
    dphi = torch.atan2(torch.sin(dphi), torch.cos(dphi)) / math.pi  # [-1, 1]
    gd = F.pad(dphi, (0, 0, 1, 0))

    return torch.stack([log_norm, delta_t, gd], dim=1)  # (B, 3, 256, F_t)


class _SEBasicBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch, max(8, out_ch // 4), 1),
            nn.GELU(),
            nn.Conv2d(max(8, out_ch // 4), out_ch, 1),
            nn.Sigmoid(),
        )
        self.down = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm2d(out_ch))
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out * self.se(out)
        return F.gelu(out + self.down(x))


class LFCCPhaseResNet(nn.Module):
    """2D Spectral-Phase SE-ResNet with Attentive Statistics Pooling."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.stage1 = _SEBasicBlock(32, 48, stride=2)
        self.stage2 = _SEBasicBlock(48, 96, stride=2)
        self.stage3 = _SEBasicBlock(96, 160, stride=2)
        self.stage4 = _SEBasicBlock(160, 256, stride=2)
        # Attentive temporal pooling over (B, 256, F'=16, T') -> collapse freq then attend over time
        self.freq_proj = nn.Sequential(
            nn.Conv1d(256 * 2, 256, kernel_size=1, bias=False),
            nn.BatchNorm1d(256),
            nn.GELU(),
        )
        self.attn = nn.Sequential(
            nn.Conv1d(256, 64, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(64, 256, kernel_size=1),
            nn.Softmax(dim=-1),
        )
        self.head = nn.Sequential(
            nn.Linear(512, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, 1),
        )

    def forward(self, wave_batch: torch.Tensor) -> torch.Tensor:
        feat2d = extract_3ch_spec_phase(wave_batch)  # (B, 3, 256, T')
        x = self.stem(feat2d)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)  # (B, 256, 16, T'')
        # Preserve high-freq vs low-freq split!
        low_f = x[:, :, :8, :].mean(dim=2)
        high_f = x[:, :, 8:, :].mean(dim=2)
        seq = self.freq_proj(torch.cat([low_f, high_f], dim=1))  # (B, 256, T'')
        w = self.attn(seq)
        mean = (seq * w).sum(dim=-1)
        std = torch.sqrt(((seq - mean.unsqueeze(-1)).pow(2) * w).sum(dim=-1).clamp_min(1e-6))
        pooled = torch.cat([mean, std], dim=-1)  # (B, 512)
        return self.head(pooled)


class LFCCAudioAdapter(ForensicModelAdapter):
    """Linear-spectrum + phase-group-delay neural audio anti-spoofing adapter."""

    name = "lfcc_audio"
    modality = Modality.AUDIO
    default_backend = "native"
    supported_backends = ("native", "heuristic")

    def _checkpoint_path(self) -> Path:
        raw = self.spec.checkpoint if self.spec else None
        path = Path(raw) if raw else DEFAULT_WEIGHT
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path

    def _load_native(self) -> Any:
        checkpoint = self._checkpoint_path()
        if not checkpoint.exists():
            raise RuntimeError(f"LFCC-ResNet weights not found: {checkpoint}")
        model = LFCCPhaseResNet()
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=True)
        model.eval()
        if self.device != "cpu":
            model = model.to(self.device)
        logger.info("LFCC-Audio: loaded native spectral-phase network from %s", checkpoint)
        return model

    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        samples = payload.get("samples")
        sample_rate = int(payload.get("sample_rate") or 16000)
        if samples is None:
            raise ValueError("lfcc_audio adapter requires 'samples'")
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if samples.size < 3200:
            return {
                "fake_score": 0.5,
                "status": "inconclusive",
                "reliability_score": 0.0,
                "warnings": ["音频时长不足 0.2s，线性频谱相位检验不适用"],
            }
        if self.backend == "native" and self._model is not None:
            try:
                return self._predict_native(samples, sample_rate, payload)
            except Exception as exc:
                logger.warning("LFCC-Audio native failed (%s); using heuristic", exc)
        return self._predict_heuristic(samples, sample_rate)

    def _predict_native(
        self, samples: np.ndarray, sample_rate: int, payload: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        if sample_rate != 16000 and sample_rate > 0:
            from services.media.audio_extractor import _resample

            samples = _resample(samples, sample_rate, 16000).reshape(-1)

        win_len = 64000  # 4.0 seconds @ 16kHz
        hop = 32000
        dur_sec = samples.size / 16000.0
        if samples.size < win_len:
            reps = int(math.ceil(win_len / max(1, samples.size)))
            padded = np.tile(samples, reps)[:win_len]
            windows = [padded]
            win_times = [round(dur_sec * 0.5, 3)]
        else:
            starts = list(range(0, samples.size - win_len + 1, hop))[:16]
            windows = [samples[s : s + win_len] for s in starts]
            win_times = [round((s + win_len * 0.5) / 16000.0, 3) for s in starts]

        batch = torch.from_numpy(np.stack(windows, axis=0)).float().to(self.device)
        with torch.inference_mode():
            logits = self._model(batch).reshape(-1)
            probs = torch.sigmoid(logits).detach().cpu().numpy()

        fake = clamp(float(np.mean(probs)))
        peak = clamp(float(np.max(probs)))
        ci_lo = float(np.percentile(probs, 10)) if probs.size >= 3 else fake
        ci_hi = float(np.percentile(probs, 90)) if probs.size >= 3 else fake
        timeline = [
            {"time": t, "score": round(clamp(float(p)), 4), "peak": round(clamp(float(p)), 4)}
            for t, p in zip(win_times, probs)
        ]

        artifacts: List[str] = []
        heatmap_uri: Optional[str] = None
        overlay_uri: Optional[str] = None
        out_dir = (payload or {}).get("artifact_dir")
        if out_dir is not None:
            from services.audio_forensics.spectrogram import (
                plot_audio_forensics,
                plot_phase_residual_map,
            )

            stem = (payload or {}).get("stem", "primary")
            heatmap_uri = plot_audio_forensics(
                samples,
                16000,
                Path(out_dir) / f"{stem}_lfcc_audio_heatmap.png",
                window_scores=[float(p) for p in probs],
                window_times=win_times,
                title="LFCC-Phase Window Spoof Risk & Linear STFT Spectrum (0–8 kHz)",
                threshold=0.58,
            )
            overlay_uri = plot_phase_residual_map(
                samples,
                16000,
                Path(out_dir) / f"{stem}_lfcc_audio_overlay.png",
                title="LFCC Spectral Delta & Phase Group-Delay Residual",
            )
            if heatmap_uri:
                artifacts.append(heatmap_uri)
            if overlay_uri:
                artifacts.append(overlay_uri)

        return {
            "fake_score": fake,
            "localization_score": peak,
            "reliability_score": 0.88,
            "confidence": clamp(fake * 0.88),
            "heatmap_uri": heatmap_uri,
            "overlay_uri": overlay_uri,
            "artifacts": artifacts,
            "metrics": {
                "window_scores": [round(float(p), 6) for p in probs],
                "mean": round(fake, 6),
                "peak": round(peak, 6),
                "ci_80": [round(ci_lo, 4), round(ci_hi, 4)],
                "window_count": int(len(windows)),
                "duration_sec": round(dur_sec, 3),
                "sample_rate": 16000,
                "timeline": timeline,
                "features": "linear_stft+delta+phase_group_delay",
                "native": True,
            },
            "warnings": [],
        }

    def _predict_heuristic(self, samples: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        self._fell_back_this_call = True
        from services.audio_forensics.spectrogram import mel_spectrogram, spectral_anomalies

        mel_db, _ = mel_spectrogram(samples, sample_rate)
        anom = spectral_anomalies(mel_db)
        fake = clamp(0.5 * clamp(anom.get("upper_band_flatness", 0.0) * 2.5) + 0.5 * clamp(anom.get("spectral_curvature", 0.0) / 14.0))
        return {
            "fake_score": fake,
            "reliability_score": 0.35,
            "confidence": clamp(fake * 0.35),
            "metrics": {**anom, "native": False},
            "warnings": ["LFCC-Audio weights unavailable; using spectral heuristic"],
        }
