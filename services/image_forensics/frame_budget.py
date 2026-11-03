"""Shared helpers for running image-localisation models over video frames.

The spatial tamper localisers (MVSS-Net, PSCC-Net) run a full backbone per
frame, so applying them to every sampled frame of a long clip is far too
expensive — a 90-frame clip costs well over a minute on CPU.

These helpers sub-sample the frames before inference and keep the temporal
spacing so the resulting timeline still covers the whole clip.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

#: Maximum number of frames a heavy localiser may analyse per video.
#: 8 frames is enough to localise a splice and to plot a risk curve while
#: keeping the per-video cost in the low seconds.
DEFAULT_FRAME_BUDGET = 8


def select_frames(
    frames: Sequence[Any], budget: int = DEFAULT_FRAME_BUDGET
) -> List[int]:
    """Return the indices of evenly spaced frames to analyse.

    The first and the last frame are always included so the timeline covers
    the whole clip.
    """
    total = len(frames)
    if total == 0:
        return []
    if budget <= 0 or total <= budget:
        return list(range(total))
    if budget == 1:
        return [0]
    step = (total - 1) / float(budget - 1)
    indices = sorted({int(round(i * step)) for i in range(budget)})
    return indices[:budget]


def frame_image(frame: Any) -> Any:
    """Return the RGB ndarray of a sampled frame."""
    return frame.image if hasattr(frame, "image") else frame


def aggregate_frame_scores(
    per_frame: List[Dict[str, Any]],
) -> Tuple[float, float, float]:
    """Aggregate per-frame scores into (fake, peak, mean_reliability)."""
    if not per_frame:
        return 0.0, 0.0, 0.0
    scores = [float(entry.get("fake_score", 0.0)) for entry in per_frame]
    reliabilities = [float(entry.get("reliability", 0.0)) for entry in per_frame]
    mean_score = sum(scores) / len(scores)
    peak = max(scores)
    mean_reliability = sum(reliabilities) / len(reliabilities)
    # Weighted towards the peak: a localised splice in one frame is the
    # interesting finding, not the average over the whole clip.
    fake = 0.6 * mean_score + 0.4 * peak
    return fake, peak, mean_reliability
