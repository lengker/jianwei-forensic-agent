"""Policy evaluation: thresholds, conflicts, secondary validation triggers."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from schemas.forensic_result import ToolResult
from services.core.config import get_settings
from services.core.logging import get_logger

logger = get_logger(__name__)


def tool_threshold(tool: str) -> float:
    settings = get_settings()
    table = settings.thresholds.get("tool_thresholds", {}) or {}
    return float(table.get(tool, 0.5))


def min_reliability() -> float:
    settings = get_settings()
    return float(settings.thresholds.get("min_reliability", 0.25))


#: Only these statuses carry evidence into the verdict. ``inconclusive`` means
#: the operator ran but could not decide (no measurable signal, degenerate
#: input) and must not be counted as either evidence or agreement.
USABLE_STATUSES = ("ok", "")
INDECISIVE_STATUSES = ("inconclusive", "skipped", "failed", "unavailable", "timeout")


def is_usable(result: ToolResult) -> bool:
    return (
        (result.status or "ok").lower() in USABLE_STATUSES
        and result.reliability_score >= min_reliability()
    )


def is_positive(result: ToolResult) -> bool:
    """A tool is 'positive' when it exceeds its own decision threshold."""
    if not is_usable(result):
        return False
    return result.fake_score >= tool_threshold(result.tool)


def classify(result: ToolResult) -> str:
    status = (result.status or "ok").lower()
    if status in INDECISIVE_STATUSES:
        return "unavailable"
    if result.reliability_score < min_reliability():
        return "low_reliability"
    return "fake" if is_positive(result) else "real"


def risk_level(authenticity_score: float) -> str:
    """Map an authenticity score (1 = fully genuine) to a risk level.

    A low authenticity score means a high manipulation risk, so the bands are
    evaluated from the most severe upwards.
    """
    settings = get_settings()
    levels = settings.thresholds.get("risk_levels", {}) or {}
    if authenticity_score <= float(levels.get("high", 0.2)):
        return "critical"
    if authenticity_score <= float(levels.get("medium", 0.4)):
        return "high"
    if authenticity_score <= float(levels.get("low", 0.6)):
        return "medium"
    if authenticity_score <= float(levels.get("minimal", 0.8)):
        return "low"
    return "minimal"


def detect_conflicts(results: List[ToolResult]) -> List[Dict[str, Any]]:
    """Find tools whose verdicts disagree beyond the configured gap."""
    settings = get_settings()
    config = settings.policy.get("conflict", {}) or {}
    gap = float(config.get("score_gap", 0.35))
    high_gap = float(config.get("severity_high_gap", 0.55))
    undecided = float(config.get("undecided_band", 0.08))
    agreement_floor = float(settings.thresholds.get("agreement_floor", 0.55))

    usable = [r for r in results if is_usable(r)]
    conflicts: List[Dict[str, Any]] = []
    for i in range(len(usable)):
        for j in range(i + 1, len(usable)):
            a, b = usable[i], usable[j]
            diff = abs(a.fake_score - b.fake_score)
            if diff < gap:
                continue
            if abs(a.fake_score - 0.5) < undecided or abs(b.fake_score - 0.5) < undecided:
                continue
            severity = "high" if diff >= high_gap else "medium"
            conflicts.append(
                {
                    "id": f"conflict-{len(conflicts) + 1}",
                    "description": (
                        f"{a.tool} 判定 fake_score={a.fake_score:.2f}，"
                        f"{b.tool} 判定 fake_score={b.fake_score:.2f}，差值 {diff:.2f}"
                    ),
                    "tools": [a.tool, b.tool],
                    "severity": severity,
                    "resolved": False,
                    "resolution": "",
                }
            )

    # Agreement flag across all usable tools.
    if len(usable) >= 2:
        scores = [r.fake_score for r in usable]
        agreement = 1.0 - (max(scores) - min(scores))
        if agreement < agreement_floor and not conflicts:
            conflicts.append(
                {
                    "id": f"conflict-{len(conflicts) + 1}",
                    "description": f"多模型一致性偏低（agreement={agreement:.2f}）",
                    "tools": [r.tool for r in usable],
                    "severity": "low",
                    "resolved": False,
                    "resolution": "",
                }
            )
    return conflicts


def resolve_conflicts(conflicts: List[Dict[str, Any]], results: List[ToolResult]) -> None:
    """Attach a resolution strategy to each conflict, in place."""
    by_tool = {r.tool: r for r in results}
    for conflict in conflicts:
        tools = conflict.get("tools", [])
        involved = [by_tool[t] for t in tools if t in by_tool]
        if not involved:
            conflict["resolution"] = "无法自动判定，建议人工复核"
            continue
        best = max(involved, key=lambda r: (r.reliability_score, r.confidence))
        conflict["resolution"] = (
            f"以可靠性最高的 {best.tool} 为主结论"
            f"（reliability={best.reliability_score:.2f}），其余结果作为佐证"
        )
        conflict["resolved"] = True
        conflict["primary_tool"] = best.tool


def should_run_secondary(results: List[ToolResult]) -> bool:
    """Whether the primary wave is ambiguous enough to warrant cross-checks."""
    settings = get_settings()
    config = settings.policy.get("secondary_validation", {}) or {}
    if not config.get("enabled", True):
        return False
    band = config.get("ambiguous_band", [0.35, 0.65])
    scores = [r.fake_score for r in results if is_usable(r)]
    if not scores:
        return False
    mean_score = sum(scores) / len(scores)
    return band[0] <= mean_score <= band[1]


def verdict_is_decisive(fusion: Any) -> bool:
    """True when the fusion actually reached a genuine/manipulated verdict."""
    return getattr(fusion, "verdict", "inconclusive") in ("genuine", "manipulated")
