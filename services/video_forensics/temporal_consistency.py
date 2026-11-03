"""Inter-frame temporal consistency analysis."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from services.core.logging import get_logger

logger = get_logger(__name__)


def frame_consistency(images: List[np.ndarray]) -> Dict[str, float]:
    """Measure how consistent consecutive frames are.

    Deepfake generation introduces abrupt "jumps" in texture or colour that
    real captured footage does not exhibit.
    """
    if len(images) < 2:
        return {"jump_score": 0.0, "mean_diff": 0.0, "max_diff": 0.0, "std_diff": 0.0}

    diffs: List[float] = []
    small: List[np.ndarray] = []
    for image in images:
        gray = image.astype(np.float32).mean(axis=2)
        small.append(gray[::2, ::2])

    for i in range(1, len(small)):
        if small[i].shape != small[i - 1].shape:
            continue
        diffs.append(float(np.abs(small[i] - small[i - 1]).mean()))

    if not diffs:
        return {"jump_score": 0.0, "mean_diff": 0.0, "max_diff": 0.0, "std_diff": 0.0}

    arr = np.asarray(diffs)
    mean_diff = float(arr.mean())
    std_diff = float(arr.std())
    max_diff = float(arr.max())
    # A frame pair that differs far more than its neighbours is a "jump".
    median = float(np.median(arr)) + 1e-6
    jumps = float((arr > max(3.0 * median, median + 8.0)).mean())
    jump_score = float(np.clip(0.6 * jumps + 0.4 * np.clip(std_diff / 12.0, 0, 1), 0, 1))

    return {
        "jump_score": round(jump_score, 6),
        "mean_diff": round(mean_diff, 6),
        "max_diff": round(max_diff, 6),
        "std_diff": round(std_diff, 6),
        "jump_ratio": round(jumps, 6),
    }


def color_histogram_drift(images: List[np.ndarray]) -> Dict[str, float]:
    """Quantify colour-histogram drift across the sequence."""
    if len(images) < 2:
        return {"drift": 0.0, "max_drift": 0.0}
    hists = []
    for image in images:
        import cv2

        hsv = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        hists.append(hist)
    drifts = [
        float(np.abs(hists[i] - hists[i - 1]).sum() / 2.0) for i in range(1, len(hists))
    ]
    return {
        "drift": round(float(np.mean(drifts)), 6),
        "max_drift": round(float(np.max(drifts)), 6),
    }


def temporal_consistency_result(images: List[np.ndarray]) -> Dict[str, Any]:
    consistency = frame_consistency(images)
    drift = color_histogram_drift(images)
    score = float(np.clip(0.7 * consistency["jump_score"] + 0.3 * min(1.0, drift["drift"] / 0.2), 0, 1))
    return {
        "fake_score": score,
        "reliability_score": 0.5,
        "metrics": {**consistency, **{f"color_{k}": v for k, v in drift.items()}},
    }
