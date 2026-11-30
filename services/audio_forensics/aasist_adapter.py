"""AASIST adapter (clovaai/aasist).

Audio anti-spoofing detector used to spot TTS / voice-conversion synthesis.

Native mode expects the upstream repository vendored at ``models/aasist`` with
a checkpoint at ``models/aasist/weights/aasist.pth``. The upstream AASIST
model is a raw-waveform RawNet2 variant, so the adapter converts 16 kHz mono
waveforms into the expected tensor layout.

Heuristic mode scores the audio using long-term spectral statistics that
separate natural from vocoder-generated speech.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from schemas.forensic_result import Modality
from services.core.adapters import ForensicModelAdapter
from services.core.logging import get_logger
from services.core.utils import clamp
from services.audio_forensics.spectrogram import mel_spectrogram, spectral_anomalies

logger = get_logger(__name__)


class AASISTAdapter(ForensicModelAdapter):
    name = "aasist"
    modality = Modality.AUDIO
    default_backend = "native"
    supported_backends = ("native", "heuristic")

    def _load_native(self) -> Any:
        repo = self._repo_path()
        if repo is None:
            raise RuntimeError("AASIST repository not vendored at models/aasist")
        checkpoint = self._checkpoint_path()
        if checkpoint is None or not checkpoint.exists():
            raise RuntimeError(f"AASIST checkpoint not found ({checkpoint})")
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))

        model = self._build_model(repo, checkpoint)
        model.eval()
        if self.device != "cpu" and hasattr(model, "to"):
            model = model.to(self.device)
        logger.info("AASIST: loaded native model from %s", checkpoint)
        return model

    @staticmethod
    def _build_model(repo: Path, checkpoint: Path) -> Any:
        """Build the upstream ``models.AASIST.Model`` and load the checkpoint.

        Upstream contract (``clovaai/aasist``):
          * the network is ``models/AASIST.py::Model`` and is instantiated with
            the ``model_config`` block of ``config/AASIST.conf``,
          * the released checkpoint is a plain ``state_dict``,
          * the input is a raw 16 kHz waveform of ``nb_samp`` samples.
        """
        import torch

        from models.AASIST import Model  # type: ignore

        model_config = dict(
            nb_samp=64600,
            first_conv=128,
            filts=[70, [1, 32], [32, 32], [32, 64], [64, 64]],
            gat_dims=[64, 32],
            pool_ratios=[0.5, 0.7, 0.5, 0.5],
            temperatures=[2.0, 2.0, 100.0, 100.0],
        )
        # Prefer the upstream config file when it is available.
        config_path = repo / "config" / "AASIST.conf"
        if config_path.exists():
            try:
                import json

                with config_path.open("r", encoding="utf-8") as fh:
                    raw = json.load(fh)
                model_config.update(raw.get("model_config") or {})
            except Exception as exc:  # pragma: no cover - upstream config drift
                logger.warning("AASIST config unreadable (%s); using defaults", exc)

        model = Model(model_config)
        state = torch.load(str(checkpoint), map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=False)
        model.nb_samp = int(model_config.get("nb_samp", 64600))
        return model

    def _repo_path(self) -> Optional[Path]:
        raw = self.spec.repo or "models/aasist"
        path = Path(raw)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        return path if path.exists() else None

    def _checkpoint_path(self) -> Optional[Path]:
        raw = self.spec.checkpoint
        if not raw:
            return None
        path = Path(raw)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        return path

    # ------------------------------------------------------------------ #
    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        samples = payload.get("samples")
        sample_rate = int(payload.get("sample_rate") or 16000)
        if samples is None:
            raise ValueError("aasist adapter requires 'samples'")
        samples = np.asarray(samples, dtype=np.float32)
        if samples.size == 0:
            return {
                "fake_score": 0.0,
                "status": "skipped",
                "reliability_score": 0.0,
                "warnings": ["empty audio signal"],
            }

        if self.backend == "native" and self._model is not None:
            try:
                return self._predict_native(samples, sample_rate, payload)
            except Exception as exc:
                logger.warning("AASIST native inference failed (%s); using heuristic", exc)
        return self._predict_heuristic(samples, sample_rate, payload)

    def _predict_native(self, samples: np.ndarray, sample_rate: int, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run the upstream AASIST network over fixed-length waveform windows.

        Upstream contract: the input is a raw 16 kHz waveform of exactly
        ``nb_samp`` samples and the model returns ``(embedding, logits)`` with
        a 2-class logit vector — class 1 is *spoofed*.
        """
        import torch

        if sample_rate != 16000 and sample_rate > 0:
            from services.media.audio_extractor import _resample

            samples = _resample(samples.reshape(-1), sample_rate, 16000).reshape(-1)

        nb_samp = int(getattr(self, "_nb_samp", 64600))
        hop = max(1, nb_samp // 2)
        scores: List[float] = []
        win_times: List[float] = []
        dur_sec = samples.size / 16000.0

        if samples.size < nb_samp:
            # Pad a short clip so the network always sees its expected length.
            padded = np.zeros(nb_samp, dtype=np.float32)
            padded[: samples.size] = samples
            windows = [padded]
            win_times = [round(dur_sec * 0.5, 3)]
        else:
            starts = list(range(0, samples.size - nb_samp + 1, hop))[:32]
            windows = [samples[start : start + nb_samp] for start in starts]
            win_times = [round((start + nb_samp * 0.5) / 16000.0, 3) for start in starts]

        for chunk in windows:
            tensor = torch.from_numpy(chunk[None, :]).float().to(self.device)
            with torch.no_grad():
                out = self._model(tensor)
            logits = out[1] if isinstance(out, (tuple, list)) else out
            arr = logits.detach().float().cpu().numpy().reshape(-1)
            if arr.size >= 2:
                # Upstream clovaai/aasist ASVspoof2019_LA convention:
                # index 0 == spoof, index 1 == bonafide (genuine).
                e_spoof, e_bona = float(arr[0]), float(arr[1])
                scores.append(float(1.0 / (1.0 + np.exp(-(e_spoof - e_bona)))))
            elif arr.size == 1:
                scores.append(float(1.0 / (1.0 + np.exp(-float(arr[0])))))

        if not scores:
            raise RuntimeError("no audio windows processed")
        fake = float(np.mean(scores))
        peak = float(np.max(scores))
        timeline = [
            {"time": t, "score": round(clamp(s), 4), "peak": round(clamp(s), 4)}
            for t, s in zip(win_times, scores)
        ]

        artifacts: List[str] = []
        heatmap_uri: Optional[str] = None
        out_dir = payload.get("artifact_dir")
        if out_dir is not None:
            from services.audio_forensics.spectrogram import plot_audio_forensics

            stem = payload.get("stem", "primary")
            heatmap_uri = plot_audio_forensics(
                samples,
                16000,
                Path(out_dir) / f"{stem}_aasist_heatmap.png",
                window_scores=scores,
                window_times=win_times,
                title="AASIST Waveform Spoof Risk & Linear STFT Spectrum",
                threshold=0.6667,
            )
            if heatmap_uri:
                artifacts.append(heatmap_uri)

        return {
            "fake_score": clamp(fake),
            "localization_score": clamp(peak),
            "reliability_score": 0.85,
            "confidence": clamp(fake * 0.85),
            "heatmap_uri": heatmap_uri,
            "artifacts": artifacts,
            "metrics": {
                "window_scores": [round(s, 6) for s in scores],
                "mean": round(fake, 6),
                "peak": round(peak, 6),
                "window_count": len(scores),
                "duration_sec": round(dur_sec, 3),
                "sample_rate": 16000,
                "timeline": timeline,
                "native": True,
            },
        }

    def _predict_heuristic(self, samples: np.ndarray, sample_rate: int, payload: Dict[str, Any]) -> Dict[str, Any]:
        mel_db, times = mel_spectrogram(samples, sample_rate)
        anomalies = spectral_anomalies(mel_db)

        # Spectral over-smoothing + flattened HF floor are vocoder hallmarks.
        smoothness = clamp(anomalies.get("spectral_curvature", 0.0) / 12.0)
        hf_flat = clamp(1.0 - abs(anomalies.get("hf_ratio_db", 0.0)) / 25.0)
        flatness = clamp(anomalies.get("upper_band_flatness", 0.0) * 3.0)

        fake = clamp(0.4 * smoothness + 0.35 * hf_flat + 0.25 * flatness)

        artifacts: List[str] = []
        out_dir = payload.get("artifact_dir")
        if out_dir is not None:
            from services.audio_forensics.spectrogram import plot_spectrogram

            uri = plot_spectrogram(
                mel_db, times, Path(out_dir) / f"{payload.get('stem', 'aasist')}_mel.png",
                title="Mel spectrogram (AASIST)",
            )
            if uri:
                artifacts.append(uri)

        return {
            "fake_score": fake,
            "reliability_score": 0.4,
            "confidence": clamp(fake * 0.4),
            "artifacts": artifacts,
            "warnings": ["AASIST weights unavailable; using spectral-artifact heuristic"],
            "metrics": {
                **anomalies,
                "duration_sec": round(samples.size / max(1, sample_rate), 3),
                "sample_rate": sample_rate,
                "native": False,
            },
        }
