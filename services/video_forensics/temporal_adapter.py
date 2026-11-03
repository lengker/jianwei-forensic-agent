"""Temporal-consistency operator wrapper."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from schemas.forensic_result import Modality
from services.core.adapters import HeuristicAdapter
from services.core.logging import get_logger
from services.core.utils import clamp
from services.video_forensics.temporal_consistency import (
    frame_consistency,
    temporal_consistency_result,
)

logger = get_logger(__name__)


class TemporalConsistencyAdapter(HeuristicAdapter):
    """Scores how consistent the frame sequence is — used to detect splicing
    inside a video and to produce the frame-level risk timeline."""

    name = "temporal_consistency"
    modality = Modality.VIDEO
    default_backend = "heuristic"

    def heuristic_predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        frames = payload.get("frames") or []
        images = [f.image if hasattr(f, "image") else f for f in frames]
        times = [float(getattr(f, "timestamp", i / 25.0)) for i, f in enumerate(frames)]
        if len(images) < 3:
            return {
                "fake_score": 0.0,
                "status": "skipped",
                "reliability_score": 0.0,
                "warnings": ["need at least 3 frames for temporal analysis"],
            }

        result = temporal_consistency_result(images)
        consistency = frame_consistency(images)

        # Build a per-frame risk timeline from the pairwise differences.
        import cv2

        diffs = []
        for i in range(1, len(images)):
            a = images[i - 1].astype(np.float32).mean(axis=2)
            b = images[i].astype(np.float32).mean(axis=2)
            if a.shape != b.shape:
                diffs.append(0.0)
                continue
            diffs.append(float(np.abs(a - b).mean()))
        median = float(np.median(diffs)) + 1e-6
        risk = [clamp(d / (3.0 * median)) for d in diffs]

        timeline = [
            {"time": round(times[i + 1], 3), "score": round(risk[i], 4), "peak": round(risk[i], 4)}
            for i in range(len(risk))
        ]

        return {
            "fake_score": clamp(result["fake_score"]),
            "reliability_score": 0.45,
            "confidence": clamp(result["fake_score"] * 0.45),
            "metrics": {
                **result["metrics"],
                "timeline": timeline,
                "frame_count": len(images),
            },
        }
