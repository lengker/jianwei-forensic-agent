"""Wavelet-domain forensic analysis.

Multi-resolution wavelet analysis exposes manipulation artefacts that are
invisible in the spatial domain: a spliced or inpainted region has a detail
energy distribution that differs sharply from the surrounding content.

The detector works on the highest-frequency sub-band (HH) of the first Haar
level, blocks the image into tiles and computes a robust z-score of each
tile's detail energy against the image's own median. A manipulated region
produces a small number of tiles with an extremely high z-score; an
unmodified image keeps every tile close to the median.

Reference: Ng & Marr, "Wavelet-based spatial domain noise estimation and
smoothing of images", and the classic JPEG2000 forensics literature.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from schemas.forensic_result import Modality
from services.core.adapters import HeuristicAdapter
from services.core.logging import get_logger
from services.core.utils import clamp

logger = get_logger(__name__)


class WaveletAnalyzerAdapter(HeuristicAdapter):
    """Locates anomalous high-frequency regions using wavelets."""

    name = "wavelet"
    modality = Modality.IMAGE
    default_backend = "heuristic"

    def heuristic_predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        frames = payload.get("frames")
        if frames:
            return self._predict_on_frames(frames, payload)

        image = payload.get("image")
        if image is None:
            raise ValueError("wavelet adapter requires 'image' or 'frames'")

        gray = np.asarray(image, dtype=np.float32).mean(axis=2)
        levels = int(self.options.get("levels", 4))
        block_size = int(self.options.get("block_size", 32))

        analysis = self._analyze(gray, block_size)
        if analysis is None:
            return {
                "fake_score": 0.0,
                "status": "skipped",
                "reliability_score": 0.0,
                "warnings": ["PyWavelets unavailable"],
            }

        detail_energies = self._detail_energies(gray, levels)
        score = analysis["score"]
        reliability = clamp(0.4 + 0.3 * min(1.0, len(detail_energies) / 4))

        artifacts: List[str] = []
        mask_uri = heatmap_uri = None
        out_dir = payload.get("artifact_dir")
        if out_dir is not None:
            from services.image_forensics.mask_processor import save_mask_artifacts

            uris = save_mask_artifacts(
                analysis["map"], Path(out_dir), payload.get("stem", "wavelet")
            )
            mask_uri = uris.get("mask_uri")
            heatmap_uri = uris.get("heatmap_uri")
            artifacts.extend(uris.values())

        return {
            "fake_score": score,
            "localization_score": clamp(analysis["coverage"]),
            "reliability_score": reliability,
            "confidence": clamp(score * reliability),
            "mask_uri": mask_uri,
            "heatmap_uri": heatmap_uri,
            "artifacts": artifacts,
            "metrics": {
                "levels": levels,
                "detail_energies": detail_energies,
                "anomaly_coverage": round(analysis["coverage"], 6),
                "max_zscore": round(analysis["max_z"], 4),
                "top_tile_mean_z": round(analysis["top_mean_z"], 4),
            },
        }

    # ------------------------------------------------------------------ #
    def _predict_on_frames(self, frames: List[Any], payload: Dict[str, Any]) -> Dict[str, Any]:
        """Aggregate the wavelet anomaly across sampled frames."""
        times = payload.get("frame_times") or list(range(len(frames)))
        scores: List[float] = []
        best_map = None
        best_score = -1.0
        stem = payload.get("stem", "wavelet")
        block_size = int(self.options.get("block_size", 32))

        for index, frame in enumerate(frames):
            image = frame.image if hasattr(frame, "image") else frame
            gray = np.asarray(image, dtype=np.float32).mean(axis=2)
            analysis = self._analyze(gray, block_size)
            if analysis is None:
                scores.append(0.0)
                continue
            scores.append(analysis["score"])
            if analysis["score"] > best_score:
                best_score = analysis["score"]
                best_map = analysis["map"]

        mean_score = float(np.mean(scores)) if scores else 0.0
        peak = float(np.max(scores)) if scores else 0.0
        fake = clamp(0.6 * mean_score + 0.4 * peak)

        artifacts: List[str] = []
        mask_uri = heatmap_uri = None
        out_dir = payload.get("artifact_dir")
        if out_dir is not None and best_map is not None:
            from services.image_forensics.mask_processor import save_mask_artifacts

            uris = save_mask_artifacts(best_map, Path(out_dir), stem)
            mask_uri = uris.get("mask_uri")
            heatmap_uri = uris.get("heatmap_uri")
            artifacts.extend(uris.values())

        timeline = [
            {
                "time": round(float(times[i]) if i < len(times) else float(i), 3),
                "score": round(float(scores[i]), 4),
                "peak": round(float(scores[i]), 4),
            }
            for i in range(len(scores))
        ]
        return {
            "fake_score": fake,
            "localization_score": clamp(peak),
            "reliability_score": 0.4,
            "confidence": clamp(fake * 0.4),
            "mask_uri": mask_uri,
            "heatmap_uri": heatmap_uri,
            "artifacts": artifacts,
            "metrics": {
                "frame_count": len(scores),
                "mean_frame_score": round(mean_score, 6),
                "peak_frame_score": round(peak, 6),
                "timeline": timeline,
            },
        }

    # ------------------------------------------------------------------ #
    def _analyze(self, gray: np.ndarray, block_size: int) -> Optional[Dict[str, Any]]:
        """Robust tile-wise anomaly analysis of the finest wavelet band."""
        try:
            import pywt
        except ImportError:
            logger.warning("PyWavelets unavailable; skipping the wavelet operator")
            return None

        coeffs = pywt.dwt2(gray, "haar", mode="symmetric")
        if len(coeffs) < 2 or len(coeffs[1]) < 3:
            return None
        hh = coeffs[1][2]  # highest-frequency diagonal band
        if hh.size == 0:
            return None

        h, w = hh.shape
        rows = max(1, h // block_size)
        cols = max(1, w // block_size)
        energies = np.zeros((rows, cols), dtype=np.float64)
        for r in range(rows):
            for c in range(cols):
                tile = hh[r * block_size: (r + 1) * block_size, c * block_size: (c + 1) * block_size]
                energies[r, c] = float(np.mean(np.abs(tile))) if tile.size else 0.0

        median = float(np.median(energies))
        mad = float(np.median(np.abs(energies - median)))
        scale = 1.4826 * mad
        if scale < 1e-9:
            # Degenerate case: fall back to the max/median ratio.
            scale = max(1e-9, median * 0.1)
        z = (energies - median) / scale

        # Score: how far the extreme tiles deviate from the image's own norm.
        flat = np.sort(z.flatten())
        top = flat[-max(1, min(8, flat.size)):]
        top_mean = float(top.mean())
        max_z = float(flat[-1])

        # A manipulated region shows tiles with z far above the image's own
        # texture statistics. The mapping is continuous (the previous version
        # gated on z > 5 and produced a 0/1 output that carried no information);
        # ``top_mean`` near 1.5–2 is what a clean photograph produces.
        capped = min(top_mean, 10.0)
        info = clamp((capped - 1.8) / 4.0)
        coverage = float((z > 5.0).mean())
        score = clamp(0.65 * info + 0.35 * clamp(coverage * 8.0))

        # Build a full-resolution localisation map from the tile scores.
        map_ = np.zeros((rows, cols), dtype=np.float32)
        map_[:] = np.clip(z / 8.0, 0.0, 1.0)
        import cv2

        map_ = cv2.resize(map_, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
        map_ = cv2.GaussianBlur(map_, (9, 9), 0)

        return {
            "map": map_,
            "score": score,
            "coverage": coverage,
            "max_z": max_z,
            "top_mean_z": top_mean,
        }

    @staticmethod
    def _detail_energies(gray: np.ndarray, levels: int) -> List[Dict[str, float]]:
        """Per-level detail-band energies (LH, HL, HH)."""
        try:
            import pywt
        except ImportError:
            return []

        coeffs = pywt.dwt2(gray, "haar", mode="symmetric")
        detail: List[Dict[str, float]] = []
        names = ["LH", "HL", "HH"]
        for level in range(levels):
            if not coeffs or len(coeffs) < 2:
                break
            cA, (cH, cV, cD) = coeffs[0], coeffs[1]
            energies = [
                float(np.mean(cH**2)),
                float(np.mean(cV**2)),
                float(np.mean(cD**2)),
            ]
            total = sum(energies) + 1e-12
            detail.append(
                {
                    "level": level + 1,
                    "energies": {n: round(e, 6) for n, e in zip(names, energies)},
                    "ratio": round(sum(energies) / total, 6),
                    "anisotropy": round(max(energies) / (min(energies) + 1e-12), 4),
                }
            )
            coeffs = pywt.dwt2(cD, "haar", mode="symmetric")
        return detail
