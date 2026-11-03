"""Frequency-domain (FFT) tampering indicators."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from schemas.forensic_result import Modality
from services.core.adapters import HeuristicAdapter
from services.core.logging import get_logger
from services.core.utils import clamp

logger = get_logger(__name__)


class FFTAnalyzerAdapter(HeuristicAdapter):
    """Detects local frequency-domain inconsistencies typical of copy-move,
    inpainting and splicing.

    The heuristic works on the high-frequency residual of overlapping blocks:
    genuinely captured/manipulated regions exhibit a statistically different
    spectrum (either unnaturally smooth after resampling or with duplicated
    spectral content in copy-move attacks).
    """

    name = "fft"
    modality = Modality.IMAGE
    default_backend = "heuristic"

    def heuristic_predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        frames = payload.get("frames")
        if frames:
            return self._predict_on_frames(frames, payload)
        image = payload.get("image")
        if image is None:
            raise ValueError("fft adapter requires 'image' or 'frames'")

        rgb = np.asarray(image, dtype=np.float32)
        gray = rgb.mean(axis=2)
        block = int(self.options.get("block_size", 64))
        hf_ratio = self._high_freq_ratio(gray)
        local_map = self._local_spectral_map(gray, block)
        residual = self._block_residual_map(gray, block)

        combined = np.clip(0.5 * local_map + 0.5 * residual, 0.0, 1.0)
        combined = self._smooth(combined)

        thr = float(self.options.get("high_freq_ratio_threshold", 0.42))
        global_anomaly = clamp((hf_ratio - thr) / max(1e-6, (1.0 - thr)))
        # The localisation map is a robust z-score, so its useful signal lives
        # in the tail. Calibrated on natural photographs: a real photo's
        # top-tile mean sits around 0.55–0.65, a spliced region pushes it to
        # ~1.0. The old mapping (baseline 0.25, scale 0.5) therefore reported
        # "fake" for every clean image; the baseline now sits above the null.
        tail = float(np.sort(combined.flatten())[-max(1, min(16, combined.size)):].mean())
        local_anomaly = clamp((tail - 0.60) / 0.32)
        # A statistically flat image carries no spectral evidence at all.
        informative = float(np.std(combined)) > 1e-3

        score = clamp(0.3 * global_anomaly + 0.7 * local_anomaly)

        artifacts: List[str] = []
        mask_uri = None
        heatmap_uri = None
        out_dir = payload.get("artifact_dir")
        if out_dir is not None:
            from services.image_forensics.mask_processor import save_mask_artifacts

            uris = save_mask_artifacts(combined, Path(out_dir), payload.get("stem", "fft"))
            mask_uri = uris.get("mask_uri")
            heatmap_uri = uris.get("heatmap_uri")
            artifacts.extend(uris.values())

        reliability = clamp(0.42 + 0.3 * (1.0 - abs(local_anomaly - 0.5) * 2))
        if not informative:
            return {
                "fake_score": 0.5,
                "localization_score": 0.0,
                "reliability_score": 0.0,
                "confidence": 0.0,
                "status": "inconclusive",
                "warnings": ["图像频谱无有效变化，频域指标不适用"],
                "metrics": {"high_freq_ratio": round(hf_ratio, 6), "informative": False},
            }
        return {
            "fake_score": score,
            "localization_score": clamp(tail),
            "reliability_score": reliability,
            "confidence": clamp(score * reliability),
            "mask_uri": mask_uri,
            "heatmap_uri": heatmap_uri,
            "artifacts": artifacts,
            "metrics": {
                "high_freq_ratio": round(hf_ratio, 6),
                "local_anomaly": round(local_anomaly, 6),
                "global_anomaly": round(global_anomaly, 6),
                "block_size": block,
                "tail_mean": round(tail, 6),
                "spectral_flatness": round(self._spectral_flatness(gray), 6),
            },
        }

    # -- internals -------------------------------------------------------- #
    def _predict_on_frames(self, frames: List[Any], payload: Dict[str, Any]) -> Dict[str, Any]:
        """Aggregate the spectral anomaly signal across sampled frames."""
        import numpy as np

        times = payload.get("frame_times") or list(range(len(frames)))
        scores: List[float] = []
        best_mask = None
        best_score = -1.0
        stem = payload.get("stem", "fft")

        for index, frame in enumerate(frames):
            image = frame.image if hasattr(frame, "image") else frame
            gray = np.asarray(image, dtype=np.float32).mean(axis=2)
            hf_ratio = self._high_freq_ratio(gray)
            local_map = self._local_spectral_map(gray, int(self.options.get("block_size", 64)))
            residual = self._block_residual_map(gray, int(self.options.get("block_size", 64)))
            combined = np.clip(0.5 * local_map + 0.5 * residual, 0.0, 1.0)
            combined = self._smooth(combined)
            thr = float(self.options.get("high_freq_ratio_threshold", 0.42))
            global_anomaly = clamp((hf_ratio - thr) / max(1e-6, (1.0 - thr)))
            tail = float(
                np.sort(combined.flatten())[-max(1, min(16, combined.size)):].mean()
            )
            local_anomaly = clamp((tail - 0.60) / 0.32)
            score = clamp(0.3 * global_anomaly + 0.7 * local_anomaly)
            scores.append(score)
            if score > best_score:
                best_score = score
                best_mask = combined

        mean_score = float(np.mean(scores)) if scores else 0.0
        peak = float(np.max(scores)) if scores else 0.0
        fake = clamp(0.6 * mean_score + 0.4 * peak)

        artifacts: List[str] = []
        mask_uri = heatmap_uri = None
        out_dir = payload.get("artifact_dir")
        if out_dir is not None and best_mask is not None:
            from services.image_forensics.mask_processor import save_mask_artifacts

            uris = save_mask_artifacts(best_mask, Path(out_dir), stem)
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
            "localization_score": clamp(peak * 1.4),
            "reliability_score": 0.5,
            "confidence": clamp(fake * 0.5),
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

    @staticmethod
    def _high_freq_ratio(gray: np.ndarray) -> float:
        """Ratio of high-frequency energy in the spectrum."""
        f = np.fft.fftshift(np.fft.fft2(gray))
        mag = np.abs(f)
        h, w = mag.shape
        cy, cx = h // 2, w // 2
        yy, xx = np.ogrid[:h, :w]
        dist = np.sqrt(((yy - cy) / max(1, cy)) ** 2 + ((xx - cx) / max(1, cx)) ** 2)
        high = mag[dist > 0.5]
        total = mag.sum()
        if total <= 0:
            return 0.0
        return float(high.sum() / total)

    @staticmethod
    def _spectral_flatness(gray: np.ndarray) -> float:
        mag = np.abs(np.fft.fft2(gray)).flatten() + 1e-12
        return float(np.exp(np.mean(np.log(mag))) / np.mean(mag))

    def _local_spectral_map(self, gray: np.ndarray, block: int) -> np.ndarray:
        """Per-block deviation of spectral energy from the global mean."""
        h, w = gray.shape
        bh, bw = max(8, block), max(8, block)
        rows, cols = h // bh, w // bw
        energies = np.zeros((rows, cols), dtype=np.float64)
        for r in range(rows):
            for c in range(cols):
                tile = gray[r * bh: (r + 1) * bh, c * bw: (c + 1) * bw]
                energies[r, c] = np.log1p(np.abs(np.fft.fft2(tile)).mean())
        if energies.size == 0:
            return np.zeros((h, w), dtype=np.float32)
        med = float(np.median(energies))
        mad = float(np.median(np.abs(energies - med))) + 1e-9
        z = np.abs(energies - med) / (1.4826 * mad)
        score = np.clip(z / 3.0, 0.0, 1.0)
        import cv2

        return cv2.resize(score.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

    def _block_residual_map(self, gray: np.ndarray, block: int) -> np.ndarray:
        """Noise-residual inconsistency map (high-pass residual statistics)."""
        import cv2

        ksize = 3
        residual = gray - cv2.GaussianBlur(gray, (ksize, ksize), 0)
        abs_res = np.abs(residual)
        h, w = gray.shape
        bh, bw = max(8, block), max(8, block)
        rows, cols = h // bh, w // bw
        stats = np.zeros((rows, cols), dtype=np.float64)
        for r in range(rows):
            for c in range(cols):
                tile = abs_res[r * bh: (r + 1) * bh, c * bw: (c + 1) * bw]
                stats[r, c] = float(tile.std())
        if stats.size == 0:
            return np.zeros((h, w), dtype=np.float32)
        med = float(np.median(stats))
        mad = float(np.median(np.abs(stats - med))) + 1e-9
        z = np.abs(stats - med) / (1.4826 * mad)
        score = np.clip(z / 3.0, 0.0, 1.0)
        return cv2.resize(score.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def _smooth(arr: np.ndarray) -> np.ndarray:
        import cv2

        k = max(3, (min(arr.shape[:2]) // 32) * 2 + 1)
        return cv2.GaussianBlur(arr, (k, k), 0)
