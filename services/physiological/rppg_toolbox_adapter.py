"""rPPG-Toolbox adapter (BMI-Lab-IITH/rPPG-Toolbox).

Native mode runs the upstream ``rPPG-Toolbox`` pipeline (MediaPipe face
detection + POS/CHROM extraction + heart-rate estimation). The vendored repo
is expected at ``models/rppg_toolbox``.

Heuristic mode reuses the built-in POS/CHROM implementations and reports a
comparable metric set.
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
from services.physiological.rppg_core import chrom_rppg, pos_rppg
from services.physiological.snr_analyzer import signal_quality

logger = get_logger(__name__)


class RPPGToolboxAdapter(ForensicModelAdapter):
    name = "rppg_toolbox"
    modality = Modality.VIDEO
    default_backend = "native"
    supported_backends = ("native", "heuristic")

    def _load_native(self) -> Any:
        repo = self._repo_path()
        if repo is None:
            raise RuntimeError("rPPG-Toolbox not vendored at models/rppg_toolbox")
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        try:
            from rPPG_Toolbox import get_face_detector, get_read_video, get_pre_process  # type: ignore

            face_detector = get_face_detector("haar")
            read_video = get_read_video()
            pre_process = get_pre_process(face_detector)
            return {"face_detector": face_detector, "read_video": read_video, "pre_process": pre_process}
        except Exception as exc:
            raise RuntimeError(f"cannot initialise rPPG-Toolbox: {exc}")

    def _repo_path(self) -> Optional[Path]:
        raw = self.spec.repo or "models/rppg_toolbox"
        path = Path(raw)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        return path if path.exists() else None

    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        video = payload.get("video")
        fps = float(payload.get("fps") or 25.0)
        if video is None:
            raise ValueError("rppg_toolbox adapter requires 'video'")
        video = np.asarray(video, dtype=np.float32)
        if video.ndim != 4:
            return {"fake_score": 0.0, "status": "skipped", "reliability_score": 0.0,
                    "warnings": ["invalid video shape"]}

        if self.backend == "native" and self._model is not None:
            try:
                return self._predict_native(video, fps, payload)
            except Exception as exc:
                logger.warning("rPPG-Toolbox native run failed (%s); using built-in methods", exc)
        return self._predict_builtin(video, fps, payload)

    def _predict_native(self, video: np.ndarray, fps: float, payload: Dict[str, Any]) -> Dict[str, Any]:
        toolbox = self._model
        from services.core.config import get_settings

        video_path = payload.get("video_path")
        if not video_path:
            raise RuntimeError("rPPG-Toolbox native mode requires 'video_path'")
        read_video = toolbox["read_video"]
        pre_process = toolbox["pre_process"]
        detected = pre_process(read_video(str(video_path)))
        frames = detected[0] if isinstance(detected, tuple) else detected
        faces = frames[0] if isinstance(frames, list) and len(frames) and isinstance(frames[0], list) else None
        if faces is None or len(faces) == 0:
            raise RuntimeError("rPPG-Toolbox found no faces")
        signal = np.asarray(faces, dtype=np.float32)
        info = estimate_bpm(signal, fps)
        quality = signal_quality(signal, fps, info.get("peak_frequency_hz", 0.0))
        from services.physiological.pyvhr_adapter import _fake_score_from_quality

        fake = _fake_score_from_quality(quality)
        return {
            "fake_score": fake,
            "reliability_score": 0.75,
            "confidence": clamp(0.75 * fake),
            "metrics": {
                "bpm": info["bpm"],
                "snr_db": quality["snr_db"],
                "quality_score": quality["quality_score"],
                "method": "rppg_toolbox",
                "native": True,
            },
        }

    def _predict_builtin(self, video: np.ndarray, fps: float, payload: Dict[str, Any]) -> Dict[str, Any]:
        best = None
        best_quality: Dict[str, float] = {}
        for name, fn in (("pos", pos_rppg), ("chrom", chrom_rppg)):
            try:
                sig = fn(video, fps)
            except Exception:
                continue
            if not sig.size:
                continue
            info = estimate_bpm(sig, fps)
            quality = signal_quality(sig, fps, info.get("peak_frequency_hz", 0.0))
            if best is None or quality["quality_score"] > best_quality.get("quality_score", 0.0):
                best, best_quality = sig, quality
                best_info = info

        if best is None:
            return {"fake_score": 0.0, "status": "skipped", "reliability_score": 0.0,
                    "warnings": ["no rPPG signal extracted"]}

        from services.physiological.pyvhr_adapter import _fake_score_from_quality

        fake = _fake_score_from_quality(best_quality)
        return {
            "fake_score": fake,
            "reliability_score": clamp(0.25 + 0.35 * best_quality["quality_score"]),
            "confidence": clamp(fake * 0.5),
            "warnings": ["rPPG-Toolbox unavailable; using built-in POS/CHROM"],
            "metrics": {
                "bpm": best_info["bpm"],
                "snr_db": best_quality["snr_db"],
                "periodicity": best_quality["periodicity"],
                "quality_score": best_quality["quality_score"],
                "method": "builtin",
            },
        }
