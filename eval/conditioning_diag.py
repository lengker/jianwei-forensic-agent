"""Standard conditioning diagnostics — detection rate / source / factor distribution.

Used by ``scripts/eval_conditioning_e2e.py`` and printable from eval_suite so a
mean-factor that disagrees with the per-file profile can never go unnoticed.
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence


def summarize_conditioning(
    rows: Sequence[Dict[str, Any]],
    *,
    expected_quality: Optional[float] = None,
    quality_tol: float = 5.0,
) -> Dict[str, Any]:
    """Aggregate per-sample conditioning fields into the three required reports.

    Each row should carry:
      - ``quality_estimate`` (float, -1 if unknown)
      - ``quality_source`` (str)
      - ``factor`` / ``condition_factor`` (float) — the combined multiplier
      - optional ``factor_parts`` / ``condition_factor_parts``
      - optional ``subset``, ``suffix``
    """
    n = len(rows)
    if n == 0:
        return {"n": 0, "detection_rate": None}

    estimates = [float(r.get("quality_estimate") or -1.0) for r in rows]
    sources = [str(r.get("quality_source") or "unknown") for r in rows]
    factors = [
        float(r.get("factor", r.get("condition_factor", r.get("condition_factors_combined", 1.0))))
        for r in rows
    ]
    detected = [q for q in estimates if q > 0]
    detection_rate = len(detected) / n

    source_counts = dict(Counter(sources))
    # Bucket quality estimates for a readable histogram.
    q_buckets: Counter = Counter()
    for q in estimates:
        if q <= 0:
            q_buckets["none"] += 1
        else:
            q_buckets[str(int(round(q / 5.0) * 5))] += 1

    factor_hist = Counter(round(f, 2) for f in factors)
    mean_factor = sum(factors) / n
    # Only average over rows where conditioning actually fired (factor < 1).
    fired = [f for f in factors if f < 0.999]
    mean_factor_fired = sum(fired) / len(fired) if fired else None

    matched_expected = None
    if expected_quality is not None:
        matched_expected = sum(
            1 for q in estimates if q > 0 and abs(q - expected_quality) <= quality_tol
        ) / n

    suffixes = Counter(str(r.get("suffix") or "") for r in rows if r.get("suffix") is not None)

    return {
        "n": n,
        "detection_rate": round(detection_rate, 4),
        "quality_source_counts": source_counts,
        "quality_estimate_buckets": dict(sorted(q_buckets.items(), key=lambda kv: kv[0])),
        "quality_estimate_mean_detected": round(sum(detected) / len(detected), 2) if detected else None,
        "expected_quality": expected_quality,
        "match_expected_rate": None if matched_expected is None else round(matched_expected, 4),
        "factor_mean_all": round(mean_factor, 4),
        "factor_mean_when_fired": None if mean_factor_fired is None else round(mean_factor_fired, 4),
        "factor_fired_rate": round(len(fired) / n, 4),
        "factor_histogram": {str(k): v for k, v in sorted(factor_hist.items())},
        "suffix_counts": dict(suffixes) if suffixes else {},
        # Honest alarm: if caller expected q50 but mean factor ≫ 0.74, something's wrong.
        "alarm_mean_factor_too_high": bool(
            expected_quality is not None
            and expected_quality <= 55
            and mean_factor > 0.85
            and detection_rate < 0.9
        ),
    }


def format_conditioning_report(summary: Dict[str, Any]) -> str:
    lines = [
        f"conditioning diag n={summary.get('n')} detection_rate={summary.get('detection_rate')}",
        f"  sources={summary.get('quality_source_counts')}",
        f"  q_buckets={summary.get('quality_estimate_buckets')}",
        f"  factor_mean_all={summary.get('factor_mean_all')} "
        f"fired_rate={summary.get('factor_fired_rate')} "
        f"mean_when_fired={summary.get('factor_mean_when_fired')}",
        f"  factor_hist={summary.get('factor_histogram')}",
    ]
    if summary.get("suffix_counts"):
        lines.append(f"  suffixes={summary.get('suffix_counts')}")
    if summary.get("alarm_mean_factor_too_high"):
        lines.append(
            "  ALARM: mean factor ≫ expected for low-quality subset — "
            "check derived write path / container vs ghost precedence"
        )
    return "\n".join(lines)
