"""Sensor-noise / compression inconsistency analyzer.

Manipulated regions are re-encoded or re-composited, so their sensor-noise
signature differs from the untouched parts of the frame. This operator
localises those regions by comparing each tile of the high-frequency residual
against the image's own robust (median / MAD) baseline, which makes the
score independent of the overall image content.

Reference: Mahdavi & Chignalier, "A Local Variance-Based Edge Detection
Approach to JPEG Noise", and the noise-inconsistency literature used for
splice detection.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from schemas.forensic_result import Modality
from services.core.adapters import HeuristicAdapter
from services.core.logging import get_logger
from services.core.utils import clamp

logger = get_logger(__name__)


class NoiseAnalyzerAdapter(HeuristicAdapter):
    """Detects regions whose noise signature differs from the rest of the
    frame — a strong indicator of re-encoded or re-composited areas."""

    name = "noise"
    modality = Modality.IMAGE
    default_backend = "heuristic"

    def heuristic_predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        frames = payload.get("frames")
        if frames:
            return self._predict_on_frames(frames, payload)

        image = payload.get("image")
        if image is None:
            raise ValueError("noise adapter requires 'image' or 'frames'")

        analysis = self._analyze(image)
        score = analysis["score"]
        reliability = 0.45

        # No measurable noise floor (flat gradient, pure black, heavy denoise):
        # a robust z-score is undefined there, so the operator must abstain
        # instead of reporting the maximum anomaly.
        if analysis["residual_median"] < 0.5:
            return {
                "fake_score": 0.5,
                "localization_score": 0.0,
                "reliability_score": 0.0,
                "confidence": 0.0,
                "status": "inconclusive",
                "warnings": [
                    f"噪声基底过低（median={analysis['residual_median']:.3f}），噪声一致性指标不适用"
                ],
                "metrics": {
                    "residual_median": round(analysis["residual_median"], 6),
                    "informative": False,
                },
            }

        artifacts: List[str] = []
        mask_uri = heatmap_uri = None
        out_dir = payload.get("artifact_dir")
        if out_dir is not None:
            from services.image_forensics.mask_processor import save_mask_artifacts

            uris = save_mask_artifacts(
                analysis["map"], Path(out_dir), payload.get("stem", "noise")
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
                "residual_median": round(analysis["residual_median"], 6),
                "max_zscore": round(analysis["max_z"], 4),
                "top_tile_mean_z": round(analysis["top_mean_z"], 4),
                "anomaly_coverage": round(analysis["coverage"], 6),
            },
        }

    # ------------------------------------------------------------------ #
    def _predict_on_frames(self, frames: List[Any], payload: Dict[str, Any]) -> Dict[str, Any]:
        """Score the noise inconsistency across sampled frames."""
        times = payload.get("frame_times") or list(range(len(frames)))
        scores: List[float] = []
        best_map = None
        best_score = -1.0
        stem = payload.get("stem", "noise")

        for index, frame in enumerate(frames):
            image = frame.image if hasattr(frame, "image") else frame
            analysis = self._analyze(image)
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
    def _analyze(self, image: np.ndarray) -> Dict[str, Any]:
        """Tile-wise robust anomaly analysis of the noise residual."""
        import cv2

        rgb = np.asarray(image, dtype=np.float32)
        gray = rgb.mean(axis=2)

        residual = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.2))
        h, w = residual.shape
        block = max(16, min(h, w) // 16)
        rows, cols = max(1, h // block), max(1, w // block)

        stats = np.zeros((rows, cols), dtype=np.float64)
        for r in range(rows):
            for c in range(cols):
                tile = residual[r * block: (r + 1) * block, c * block: (c + 1) * block]
                stats[r, c] = float(tile.std()) if tile.size else 0.0

        median = float(np.median(stats))
        mad = float(np.median(np.abs(stats - median)))
        scale = max(1.4826 * mad, 1e-6)
        z = np.abs(stats - median) / scale

        flat = np.sort(z.flatten())
        top = flat[-max(1, min(16, flat.size)):]
        top_mean = float(top.mean())
        max_z = float(flat[-1])

        # A re-encoded region raises the local noise level by several robust
        # standard deviations. The statistic is capped (an unbounded z on a
        # synthetic gradient reached 5e4 and turned into a certain "fake"), and
        # an image with no measurable noise floor carries no information at all.
        capped = min(top_mean, 10.0)
        coverage = float((z > 5.0).mean())
        score = clamp(0.7 * clamp((capped - 3.2) / 4.5) + 0.3 * clamp(coverage * 10.0))

        # Localisation map: the per-tile z-score, upsampled to the image size.
        tile_map = np.clip(z / 8.0, 0.0, 1.0).astype(np.float32)
        map_ = cv2.resize(tile_map, (w, h), interpolation=cv2.INTER_LINEAR)
        map_ = cv2.GaussianBlur(map_, (9, 9), 0)

        return {
            "map": map_,
            "score": score,
            "coverage": coverage,
            "max_z": max_z,
            "top_mean_z": top_mean,
            "residual_median": median,
        }
