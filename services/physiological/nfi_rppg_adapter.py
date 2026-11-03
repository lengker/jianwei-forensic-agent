"""Netherlands Forensic Institute rPPG deepfake-detection adapter.

Native mode loads the upstream rPPG-Deepfake-Detection model from
``models/rppg`` and uses its uncertainty-aware heart-rate estimate.

The adapter also produces the physiological authenticity signal used by the
fusion stage: deepfake video typically has either (a) no extractable pulse at
all, or (b) a pulse whose SNR is far below genuine footage.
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
from services.physiological.bpm_extractor import estimate_bpm, heart_rate_series
from services.physiological.rppg_core import chrom_rppg, green_rppg, pos_rppg
from services.physiological.snr_analyzer import physiological_consistency, signal_quality

logger = get_logger(__name__)


class NFIRPPGAdapter(ForensicModelAdapter):
    """rPPG-based deepfake detection with heart-rate uncertainty."""

    name = "rppg"
    modality = Modality.VIDEO
    default_backend = "native"
    supported_backends = ("native", "heuristic")

    def __init__(self, spec=None, **kwargs: Any) -> None:
        super().__init__(spec, **kwargs)
        self.last_signal: Optional[np.ndarray] = None

    # ------------------------------------------------------------------ #
    def _load_native(self) -> Any:
        repo = self._repo_path()
        if repo is None:
            raise RuntimeError("rPPG repository not vendored at models/rppg")
        checkpoint = self._checkpoint_path()
        if checkpoint is None or not checkpoint.exists():
            raise RuntimeError(f"rPPG checkpoint not found ({checkpoint})")
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))

        model = self._build_model(repo, checkpoint)
        model.eval()
        if self.device != "cpu" and hasattr(model, "to"):
            model = model.to(self.device)
        logger.info("rPPG: loaded native model from %s", checkpoint)
        return model

    @staticmethod
    def _build_model(repo: Path, checkpoint: Path) -> Any:
        """Build the upstream rPPG-Toolbox network and load its weights.

        Upstream contract (``BMI-Lab-IITH/rPPG-Toolbox``):
          * the neural methods live in ``neural_methods/model`` —
            ``DeepPhys``, ``EfficientPhys``, ``PhysNet``, ``TS_CAN``,
            ``BigSmall``,
          * ``DeepPhys`` / ``EfficientPhys`` consume a 6-channel tensor
            (3 * DiffNormalized* + 3 * Raw*) of 36x36 crops,
          * the released checkpoints are plain ``state_dict`` files.
        """
        import torch

        from neural_methods.model.DeepPhys import DeepPhys

        model = DeepPhys(in_channels=3, nb_filters1=32, nb_filters2=64,
                         kernel_size=3, dropout_rate1=0.25, dropout_rate2=0.5,
                         pool_size=(2, 2), nb_dense=128, img_size=36)

        state = torch.load(str(checkpoint), map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=False)
        return model

    def _repo_path(self) -> Optional[Path]:
        raw = self.spec.repo or "models/rppg"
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
        video = payload.get("video")
        fps = float(payload.get("fps") or 25.0)
        if video is None:
            raise ValueError("rppg adapter requires 'video' (T,H,W,3)")

        video = np.asarray(video, dtype=np.float32)
        if video.ndim != 4 or video.shape[0] < 10:
            return {
                "fake_score": 0.0,
                "status": "skipped",
                "reliability_score": 0.0,
                "warnings": ["insufficient frames for rPPG extraction"],
            }

        # Restrict the analysis to the facial region when one was detected,
        # otherwise fall back to a skin-tone ROI heuristic.
        roi = self._extract_roi(video, payload)
        video = roi if roi is not None else video

        if self.backend == "native" and self._model is not None:
            try:
                return self._predict_native(video, fps, payload)
            except Exception as exc:
                logger.warning("rPPG native inference failed (%s); using signal methods", exc)
        return self._predict_signal(video, fps, payload)

    # -- ROI -------------------------------------------------------------- #
    @staticmethod
    def _extract_roi(video: np.ndarray, payload: Dict[str, Any]) -> Optional[np.ndarray]:
        """Crop a facial ROI (per detected face box) from the video stack."""
        faces = payload.get("faces")
        if not faces:
            return None
        # ``faces`` is a per-frame list of face lists.
        boxes = []
        for entry in faces:
            if isinstance(entry, list) and entry:
                face = max(entry, key=lambda f: f.area)
                boxes.append(face.box)
            elif hasattr(entry, "area"):
                boxes.append(entry.box)
        if not boxes:
            return None

        t, h, w = video.shape[:3]
        x, y, fw, fh = boxes[len(boxes) // 2]
        x0 = max(0, int(x - 0.15 * fw))
        y0 = max(0, int(y - 0.15 * fh))
        x1 = min(w, int(x + fw * 1.15))
        y1 = min(h, int(y + fh * 1.15))
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None
        return video[:, y0:y1, x0:x1, :]

    # -- native ----------------------------------------------------------- #
    def _predict_native(self, video: np.ndarray, fps: float, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run the upstream DeepPhys network on the facial ROI.

        Upstream contract (``BMI-Lab-IITH/rPPG-Toolbox``):
          * the input is a 6-channel tensor built as
            ``[DiffNormalized | Raw]`` where ``DiffNormalized`` is the frame
            difference divided by its standard deviation
            (``BaseLoader.diff_normalize_data``),
          * frames are resized to 36x36,
          * the output is the raw BVP signal, one value per frame.
        """
        import cv2
        import torch

        tensor = self._build_input_tensor(video).to(self.device)
        with torch.no_grad():
            out = self._model(tensor)

        signal = np.asarray(out.detach().float().cpu().numpy()).reshape(-1)

        # The upstream network outputs the BVP waveform; the authenticity of
        # the sample is decided by the *quality* of that waveform (a deepfake
        # has no genuine blood-volume pulsation), exactly like the signal
        # backend — but computed on the deep model's own output.
        if signal.size < 4:
            raise RuntimeError("rPPG network returned too few samples")

        info = estimate_bpm(signal, fps)
        quality = signal_quality(signal, fps, info.get("peak_frequency_hz", 0.0))
        fake = self._fake_score_from_quality(quality)

        reliability = clamp(0.55 + 0.35 * quality.get("quality_score", 0.0))
        result: Dict[str, Any] = {
            "fake_score": fake,
            "reliability_score": reliability,
            "confidence": clamp(fake * reliability),
        }
        result.update(self._signal_metrics(signal, fps, payload, method="deepphys", quality=quality))
        result["metrics"]["native"] = True
        result["metrics"]["model"] = "rPPG-Toolbox/DeepPhys"
        return result

    @staticmethod
    def _build_input_tensor(video: np.ndarray) -> Any:
        """Build the ``[DiffNormalized | Raw]`` 36x36 input of the upstream model.

        This mirrors ``BaseLoader.diff_normalize_data`` of rPPG-Toolbox:
        the frame difference is divided by the frame *sum* and the result is
        normalised by its global standard deviation.
        """
        import cv2
        import torch

        frames = np.asarray(video, dtype=np.float32)
        if frames.max() > 1.5:
            frames = frames / 255.0

        t = frames.shape[0]
        raw = np.empty((t, 36, 36, 3), dtype=np.float32)
        for i in range(t):
            raw[i] = cv2.resize(frames[i], (36, 36), interpolation=cv2.INTER_AREA)

        # ``diff_normalize_data``: (f[t+1] - f[t]) / (f[t+1] + f[t] + eps),
        # then normalised by the global standard deviation.
        diff = np.zeros_like(raw)
        for i in range(t - 1):
            diff[i] = (raw[i + 1] - raw[i]) / (raw[i + 1] + raw[i] + 1e-7)
        std = diff.std()
        if std > 0:
            diff = diff / std
        diff[~np.isfinite(diff)] = 0.0

        stacked = np.concatenate([diff, raw], axis=-1)  # (T, 36, 36, 6)
        # DeepPhys is a 2D CNN: the time axis is the *batch* axis, so the
        # tensor is (T, 6, 36, 36) and the model returns one BVP value per
        # frame.
        tensor = torch.from_numpy(
            np.ascontiguousarray(stacked.transpose(0, 3, 1, 2))
        ).float()
        return tensor

    @staticmethod
    def _interpret_native_output(out: Any) -> Dict[str, Any]:
        if isinstance(out, dict):
            fake = float(out.get("fake_score", out.get("probability", 0.0)))
            bpm = float(out.get("bpm", out.get("heart_rate", 0.0)))
            unc = float(out.get("uncertainty", 0.0))
            return {
                "fake_score": clamp(fake),
                "metrics": {
                    "native": True,
                    "bpm": round(bpm, 2),
                    "uncertainty": round(unc, 4),
                },
            }
        if isinstance(out, (tuple, list)):
            if len(out) >= 2:
                fake = float(out[0].reshape(-1)[0].item())
                bpm = float(out[1].reshape(-1)[0].item())
                return {
                    "fake_score": clamp(fake),
                    "metrics": {"native": True, "bpm": round(bpm, 2)},
                }
        if hasattr(out, "reshape"):
            return {
                "fake_score": clamp(float(out.reshape(-1)[0].item())),
                "metrics": {"native": True},
            }
        return {"fake_score": clamp(float(out)), "metrics": {"native": True}}

    # -- signal based ----------------------------------------------------- #
    def _predict_signal(self, video: np.ndarray, fps: float, payload: Dict[str, Any]) -> Dict[str, Any]:
        methods = {}
        for name, fn in (("pos", pos_rppg), ("chrom", chrom_rppg), ("green", green_rppg)):
            try:
                sig = fn(video, fps)
                if sig.size:
                    methods[name] = sig
            except Exception as exc:
                logger.warning("rPPG method %s failed: %s", name, exc)

        if not methods:
            return {
                "fake_score": 0.0,
                "status": "skipped",
                "reliability_score": 0.0,
                "warnings": ["no rPPG signal could be extracted"],
            }

        best_name, best_sig, best_quality = None, None, {}
        for name, sig in methods.items():
            info = estimate_bpm(sig, fps)
            quality = signal_quality(sig, fps, info.get("peak_frequency_hz", 0.0))
            score = quality["quality_score"]
            if best_sig is None or score > best_quality.get("quality_score", 0.0):
                best_name, best_sig, best_quality = name, sig, quality

        self.last_signal = best_sig
        fake = self._fake_score_from_quality(best_quality)
        reliability = clamp(0.3 + 0.4 * best_quality.get("quality_score", 0.0))
        out = {
            "fake_score": fake,
            "reliability_score": reliability,
            "confidence": clamp(fake * reliability),
            "warnings": ["rPPG native weights unavailable; using POS/CHROM signal analysis"],
        }
        out.update(self._signal_metrics(best_sig, fps, payload, method=best_name, quality=best_quality))
        out["metrics"]["method"] = best_name
        out["metrics"]["methods_available"] = list(methods.keys())
        return out

    @staticmethod
    def _fake_score_from_quality(quality: Dict[str, float]) -> float:
        """Map the signal-quality profile onto a manipulation score.

        Genuine footage yields a strong, periodic cardiac signal (high SNR and
        high spectral concentration). Deepfake video usually shows either no
        recoverable pulse at all or a weak, non-periodic one, because the
        synthesiser does not reproduce blood-volume pulsation.

        The mapping is calibrated so that a real pulse (SNR >= 18 dB,
        periodicity >= 0.6) yields a score near 0, while an unusable signal
        (SNR <= 4 dB) yields a score near 1.
        """
        snr = float(quality.get("snr_db", 0.0))
        periodicity = float(quality.get("periodicity", 0.0))

        # SNR term: 0 dB -> 1.0, 18 dB -> 0.0
        snr_term = float(np.clip((18.0 - snr) / 18.0, 0.0, 1.0))
        # Periodicity term: 0.0 -> 1.0, 0.6 -> 0.0
        periodicity_term = float(np.clip((0.6 - periodicity) / 0.6, 0.0, 1.0))

        # A clean periodic signal overrides the raw SNR reading.
        if snr >= 18.0 and periodicity >= 0.6:
            return 0.0
        return float(np.clip(0.65 * snr_term + 0.35 * periodicity_term, 0.0, 1.0))

    def _signal_metrics(
        self,
        signal: np.ndarray,
        fps: float,
        payload: Dict[str, Any],
        method: Optional[str] = None,
        quality: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        info = estimate_bpm(signal, fps)
        quality = quality or signal_quality(signal, fps, info.get("peak_frequency_hz", 0.0))
        series = heart_rate_series(signal, fps)
        consistency = physiological_consistency([s["bpm"] for s in series], quality)

        artifacts: List[str] = []
        out_dir = payload.get("artifact_dir")
        if out_dir is not None:
            from services.physiological.rppg_visualizer import plot_bpm_series, plot_rppg

            out_path = Path(out_dir) / f"{payload.get('stem', 'rppg')}_waveform.png"
            uri = plot_rppg(
                signal, fps, out_path, title=f"rPPG waveform ({method or 'pos'})", bpm=info["bpm"]
            )
            if uri:
                artifacts.append(uri)
            bpm_uri = plot_bpm_series(
                series, Path(out_dir) / f"{payload.get('stem', 'rppg')}_bpm.png"
            )
            if bpm_uri:
                artifacts.append(bpm_uri)

        return {
            "artifacts": artifacts,
            "metrics": {
                "bpm": info["bpm"],
                "bpm_confidence": info["confidence"],
                "peak_frequency_hz": info.get("peak_frequency_hz", 0.0),
                "snr_db": quality.get("snr_db", 0.0),
                "periodicity": quality.get("periodicity", 0.0),
                "quality_score": quality.get("quality_score", 0.0),
                "artifact_ratio": quality.get("artifact_ratio", 0.0),
                "physiological_plausibility": consistency.get("plausible", 0.0),
                "heart_rate_series": series,
                "sample_count": int(signal.size),
            },
        }
