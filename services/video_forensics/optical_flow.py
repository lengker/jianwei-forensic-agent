"""Optical-flow based manipulation detection."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from schemas.forensic_result import Modality
from services.core.adapters import HeuristicAdapter
from services.core.logging import get_logger
from services.core.utils import clamp

logger = get_logger(__name__)


def dense_flow(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Farneback dense optical flow between two grayscale images."""
    import cv2

    flow = cv2.calcOpticalFlowFarneback(
        a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0
    )
    return flow


def flow_magnitude(flow: np.ndarray) -> np.ndarray:
    return np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)


class OpticalFlowAdapter(HeuristicAdapter):
    """Detects regions with anomalous motion — a hallmark of face swap or
    reenactment where only a facial region moves consistently."""

    name = "optical_flow"
    modality = Modality.VIDEO
    default_backend = "heuristic"

    def heuristic_predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        images = payload.get("frames") or []
        if len(images) < 2:
            return {
                "fake_score": 0.0,
                "status": "skipped",
                "reliability_score": 0.0,
                "warnings": ["need at least 2 frames for optical flow"],
            }

        grays = [img.astype(np.float32).mean(axis=2) for img in images]
        grays = [g.astype(np.uint8) for g in grays]

        magnitudes: List[np.ndarray] = []
        for i in range(1, len(grays)):
            if grays[i].shape != grays[i - 1].shape:
                continue
            flow = dense_flow(grays[i - 1], grays[i])
            magnitudes.append(flow_magnitude(flow))

        if not magnitudes:
            return {
                "fake_score": 0.0,
                "status": "skipped",
                "reliability_score": 0.0,
                "warnings": ["inconsistent frame shapes"],
            }

        mean_flow = np.mean([m for m in magnitudes], axis=0)
        temporal_std = np.std(magnitudes, axis=0)
        global_motion = float(np.mean(mean_flow))
        motion_std = float(np.mean(temporal_std))

        # Face region (upper half of frame) moving differently from the rest.
        h = mean_flow.shape[0]
        upper = float(np.mean(mean_flow[: max(1, h // 2)]))
        lower = float(np.mean(mean_flow[max(1, h // 2):])) or 1e-6
        ratio = upper / lower

        anomaly = clamp(abs(ratio - 1.0) * 1.4)
        instability = clamp(motion_std / 6.0)
        fake = clamp(0.5 * anomaly + 0.5 * instability)

        return {
            "fake_score": fake,
            "localization_score": clamp(float(temporal_std.max()) / 10.0),
            "reliability_score": 0.45,
            "confidence": clamp(fake * 0.45),
            "metrics": {
                "global_motion": round(global_motion, 6),
                "motion_std": round(motion_std, 6),
                "upper_lower_ratio": round(ratio, 6),
                "pair_count": len(magnitudes),
            },
        }
