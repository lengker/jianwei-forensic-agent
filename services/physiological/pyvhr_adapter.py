"""pyVHR adapter (phuselab/pyVHR).

pyVHR exposes the classic rPPG algorithms (POS, CHROM, ICA, GREEN). The
platform does not vendor pyVHR itself; instead it uses the *same*
algorithms from the vendored rPPG-Toolbox repository
(``unsupervised_methods/methods``), which implements the identical
publications. When the upstream sources cannot be loaded the adapter falls
back to the built-in implementations so the operator stays available.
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
from services.physiological.bpm_extractor import estimate_bpm
from services.physiological.rppg_core import chrom_rppg, green_rppg, pos_rppg
from services.physiological.snr_analyzer import signal_quality

logger = get_logger(__name__)


def _fake_score_from_quality(stats: Dict[str, Any]) -> float:
    """Shared calibration for rPPG-based manipulation scoring.

    A strong, periodic cardiac signal (SNR >= 18 dB, periodicity >= 0.6)
    indicates authentic footage; a weak or aperiodic signal indicates a
    manipulated clip.
    """
    snr = float(stats.get("snr_db", 0.0))
    periodicity = float(stats.get("periodicity", 0.0))
    if snr >= 18.0 and periodicity >= 0.6:
        return 0.0
    snr_term = float(np.clip((18.0 - snr) / 18.0, 0.0, 1.0))
    periodicity_term = float(np.clip((0.6 - periodicity) / 0.6, 0.0, 1.0))
    return float(np.clip(0.65 * snr_term + 0.35 * periodicity_term, 0.0, 1.0))


class PyVHRAdapter(ForensicModelAdapter):
    name = "pyvhr"
    modality = Modality.VIDEO
    default_backend = "native"
    supported_backends = ("native", "heuristic")

    def __init__(self, spec=None, **kwargs: Any) -> None:
        super().__init__(spec, **kwargs)
        self._methods: Dict[str, Any] = {}

    # ------------------------------------------------------------------ #
    def _load_native(self) -> Any:
        """Load the upstream unsupervised rPPG methods.

        The methods come from the vendored rPPG-Toolbox repository, which
        implements the same publications as pyVHR (Wang et al. 2016 POS,
        de Haan & Jeanne 2013 CHROM, ...).
        """
        from services.physiological._rppg_toolbox_loader import (
            load_unsupervised_methods,
        )

        repo = self._repo_path()
        if repo is None:
            raise RuntimeError("rPPG-Toolbox repository not vendored at models/rppg")

        methods = load_unsupervised_methods(repo)
        if not methods:
            raise RuntimeError("no upstream rPPG method could be loaded")
        self._methods = methods
        logger.info("pyVHR: loaded %d upstream rPPG methods", len(methods))
        return methods

    def _repo_path(self) -> Optional[Path]:
        raw = getattr(self.spec, "repo", None) or "models/rppg"
        path = Path(raw)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[2] / path
        return path if path.exists() else None

    def _predict_native(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        video = payload.get("video")
        fps = float(payload.get("fps") or 25.0)
        if video is None:
            raise ValueError("pyvhr adapter requires 'video'")
        video = np.asarray(video, dtype=np.uint8)
        if video.ndim != 4 or video.shape[0] < 10:
            return {
                "fake_score": 0.0,
                "status": "skipped",
                "reliability_score": 0.0,
                "warnings": ["insufficient frames for rPPG extraction"],
            }

        results: Dict[str, Dict[str, float]] = {}
        signals: Dict[str, np.ndarray] = {}
        for name, fn in self._methods.items():
            try:
                sig = np.asarray(fn(video, fps)).reshape(-1)
                if not sig.size:
                    continue
                info = estimate_bpm(sig, fps)
                quality = signal_quality(sig, fps, info.get("peak_frequency_hz", 0.0))
                results[name] = {**info, **quality}
                signals[name] = sig
            except Exception as exc:
                logger.debug("upstream rPPG method %s failed: %s", name, exc)

        if not results:
            raise RuntimeError("no upstream rPPG signal could be extracted")

        return self._summarise(results, native=True)

    def heuristic_predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        video = payload.get("video")
        fps = float(payload.get("fps") or 25.0)
        if video is None:
            raise ValueError("pyvhr adapter requires 'video'")
        video = np.asarray(video, dtype=np.float32)
        if video.ndim != 4 or video.shape[0] < 10:
            return {
                "fake_score": 0.0,
                "status": "skipped",
                "reliability_score": 0.0,
                "warnings": ["insufficient frames for rPPG extraction"],
            }

        methods = {
            "pos": pos_rppg,
            "chrom": chrom_rppg,
            "green": green_rppg,
        }
        results: Dict[str, Dict[str, float]] = {}
        signals: Dict[str, np.ndarray] = {}
        for name, fn in methods.items():
            try:
                sig = fn(video, fps)
                if not sig.size:
                    continue
                info = estimate_bpm(sig, fps)
                quality = signal_quality(sig, fps, info.get("peak_frequency_hz", 0.0))
                results[name] = {**info, **quality}
                signals[name] = sig
            except Exception as exc:
                logger.debug("pyVHR method %s failed: %s", name, exc)

        if not results:
            return {
                "fake_score": 0.0,
                "status": "skipped",
                "reliability_score": 0.0,
                "warnings": ["no rPPG signal extracted"],
            }

        return self._summarise(results, native=False)

    @staticmethod
    def _summarise(results: Dict[str, Dict[str, float]], native: bool) -> Dict[str, Any]:
        best = max(results.items(), key=lambda kv: kv[1].get("quality_score", 0.0))
        best_name, best_stats = best
        fake = _fake_score_from_quality(best_stats)

        # Cross-method agreement raises reliability.
        bpms = [v["bpm"] for v in results.values() if v.get("bpm", 0) > 0]
        agreement = 0.0
        if len(bpms) > 1:
            agreement = float(1.0 - np.std(bpms) / 20.0)

        reliability = clamp(0.3 + 0.3 * best_stats.get("quality_score", 0.0) + 0.2 * agreement)

        return {
            "fake_score": fake,
            "reliability_score": reliability,
            "confidence": clamp(fake * reliability),
            "metrics": {
                "best_method": best_name,
                "methods": results,
                "bpm": best_stats.get("bpm", 0.0),
                "snr_db": best_stats.get("snr_db", 0.0),
                "quality_score": best_stats.get("quality_score", 0.0),
                "method_agreement": round(agreement, 4),
                "native": native,
            },
        }
