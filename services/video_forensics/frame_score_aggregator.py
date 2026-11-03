"""Aggregation of frame-level scores into a video-level verdict."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np

from services.core.logging import get_logger
from services.core.utils import clamp, percentile

logger = get_logger(__name__)


def aggregate_frame_scores(
    scores: Sequence[float],
    times: Sequence[float],
    strategy: str = "hybrid",
    top_ratio: float = 0.15,
) -> Dict[str, Any]:
    """Aggregate per-frame scores into a single verdict.

    Strategies
    ----------
    ``mean``    plain average over frames.
    ``top``     mean of the top ``top_ratio`` frames (highlights short bursts).
    ``hybrid``  0.5 * mean + 0.5 * top (default, robust to both cases).
    """
    arr = np.asarray(list(scores), dtype=np.float64)
    if arr.size == 0:
        return {"score": 0.0, "mean": 0.0, "top": 0.0, "median": 0.0, "p95": 0.0}

    mean = float(arr.mean())
    k = max(1, int(len(arr) * top_ratio))
    top = float(np.sort(arr)[-k:].mean())
    median = float(np.median(arr))
    p95 = percentile(arr, 95)

    if strategy == "mean":
        score = mean
    elif strategy == "top":
        score = top
    else:
        score = 0.5 * mean + 0.5 * top

    return {
        "score": clamp(score),
        "mean": round(mean, 6),
        "top": round(top, 6),
        "median": round(median, 6),
        "p95": round(p95, 6),
        "strategy": strategy,
    }


def temporal_risk_profile(
    scores: Sequence[float], times: Sequence[float], bucket_sec: float = 0.5
) -> List[Dict[str, float]]:
    """Bucket per-frame scores into a timeline for the frontend."""
    if not scores:
        return []
    buckets: Dict[float, List[float]] = {}
    for t, s in zip(times, scores):
        key = round(float(t) / bucket_sec) * bucket_sec
        buckets.setdefault(key, []).append(float(s))
    profile = []
    for key, vals in sorted(buckets.items()):
        arr = np.asarray(vals)
        profile.append(
            {
                "time": round(key, 3),
                "score": round(float(arr.mean()), 4),
                "peak": round(float(arr.max()), 4),
                "samples": int(arr.size),
                "risk": "high" if arr.mean() > 0.7 else ("medium" if arr.mean() > 0.45 else "low"),
            }
        )
    return profile


def cross_modality_consistency(
    video_score: float, audio_score: float, rppg_score: float = 0.0
) -> Dict[str, Any]:
    """Compare scores across modalities and flag disagreement."""
    scores = {"video": video_score, "audio": audio_score}
    if rppg_score:
        scores["physiological"] = rppg_score
    values = list(scores.values())
    spread = max(values) - min(values)
    mean = sum(values) / len(values)
    consistency = clamp(1.0 - spread)
    if spread > 0.5:
        verdict = "significant_disagreement"
    elif spread > 0.25:
        verdict = "moderate_disagreement"
    else:
        verdict = "consistent"
    return {
        "consistency": round(consistency, 6),
        "spread": round(spread, 6),
        "mean": round(mean, 6),
        "verdict": verdict,
        "scores": {k: round(v, 6) for k, v in scores.items()},
    }
