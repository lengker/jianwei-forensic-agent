"""Voice-score aggregation: combines audio detectors into one verdict."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from services.core.logging import get_logger
from services.core.utils import clamp

logger = get_logger(__name__)


def aggregate_voice_scores(tool_results: List[Any]) -> Dict[str, Any]:
    """Combine audio tool scores into a single voice-authenticity verdict."""
    scored: List[Dict[str, Any]] = []
    for result in tool_results:
        if getattr(result, "status", "") not in ("ok", ""):
            continue
        scored.append(
            {
                "tool": result.tool,
                "score": float(result.fake_score),
                "reliability": float(result.reliability_score),
                "weight": float(result.reliability_score),
            }
        )
    if not scored:
        return {"score": 0.0, "contributions": [], "agreement": 0.0}

    total_weight = sum(s["weight"] for s in scored) or 1.0
    score = sum(s["score"] * s["weight"] for s in scored) / total_weight
    contributions = [
        {
            "tool": s["tool"],
            "score": round(s["score"], 6),
            "reliability": round(s["reliability"], 6),
            "contribution": round(s["score"] * s["weight"] / total_weight, 6),
        }
        for s in scored
    ]
    values = [s["score"] for s in scored]
    agreement = clamp(1.0 - (max(values) - min(values)))
    return {
        "score": clamp(score),
        "contributions": contributions,
        "agreement": round(agreement, 4),
        "tool_count": len(scored),
    }


def voice_quality_flags(samples: np.ndarray, sample_rate: int) -> List[str]:
    """Produce human-readable flags about the audio quality."""
    flags: List[str] = []
    if samples is None or samples.size == 0:
        return ["音频为空"]

    duration = samples.size / max(1, sample_rate)
    if duration < 1.0:
        flags.append(f"音频过短（{duration:.2f}s），检测结果可靠性有限")
    if sample_rate < 8000:
        flags.append(f"采样率偏低（{sample_rate}Hz）")

    rms = float(np.sqrt(np.mean(samples**2)))
    if rms < 1e-4:
        flags.append("音频接近静音")
    clipping = float(np.mean(np.abs(samples) > 0.99))
    if clipping > 0.01:
        flags.append(f"存在削波失真（{clipping*100:.1f}% 采样点）")
    return flags
