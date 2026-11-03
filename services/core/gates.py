"""Operator admission gates — data-driven fusion eligibility.

A tool participates in evidence fusion only when its recorded eval metrics
clear the thresholds in ``configs/gates.yaml``. Failed tools still run
(feature-only) but contribute weight 0 and do not count against coverage.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from services.core.config import CONFIG_DIR, get_settings
from services.core.logging import get_logger

logger = get_logger(__name__)

GATES_PATH = CONFIG_DIR / "gates.yaml"


@dataclass(frozen=True)
class GateDecision:
    tool: str
    passed: bool
    weight: float
    reason: str
    eer: Optional[float] = None
    uniq_ratio: Optional[float] = None
    n: Optional[int] = None
    report: Optional[str] = None
    feature_only: bool = False
    unevaluated: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool": self.tool,
            "pass": self.passed,
            "weight": self.weight,
            "reason": self.reason,
            "eer": self.eer,
            "uniq_ratio": self.uniq_ratio,
            "n": self.n,
            "report": self.report,
            "feature_only": self.feature_only,
            "unevaluated": self.unevaluated,
        }


def gates_table() -> Dict[str, Any]:
    settings = get_settings()
    return dict(getattr(settings, "gates", {}) or {})


def gate_rules() -> Dict[str, float]:
    table = gates_table()
    rules = table.get("rules") or {}
    return {
        "max_eer": float(rules.get("max_eer", 0.35)),
        "min_uniq_ratio": float(rules.get("min_uniq_ratio", 0.20)),
    }


def decide(tool: str) -> GateDecision:
    """Return the admission decision for ``tool``."""
    table = gates_table()
    tools = table.get("tools") or {}
    entry = tools.get(tool)
    rules = gate_rules()
    spec_weight = float(get_settings().model(tool).weight or 1.0)

    if not isinstance(entry, dict):
        return GateDecision(
            tool=tool,
            passed=True,
            weight=spec_weight,
            reason="尚未 gate 评估（暂时沿用 models.yaml 权重）",
            unevaluated=True,
            feature_only=False,
        )

    eer = entry.get("eer")
    uniq_ratio = entry.get("uniq_ratio")
    n = entry.get("n")
    report = entry.get("report")
    explicit = entry.get("pass")
    reasons: List[str] = []

    if eer is not None and float(eer) > rules["max_eer"]:
        reasons.append(f"EER {float(eer):.3f} > {rules['max_eer']}")
    if uniq_ratio is not None and float(uniq_ratio) < rules["min_uniq_ratio"]:
        reasons.append(f"uniq_ratio {float(uniq_ratio):.3f} < {rules['min_uniq_ratio']}")

    if explicit is False or reasons:
        reason = entry.get("reason") or ("；".join(reasons) if reasons else "gate 未通过")
        return GateDecision(
            tool=tool,
            passed=False,
            weight=0.0,
            reason=str(reason),
            eer=float(eer) if eer is not None else None,
            uniq_ratio=float(uniq_ratio) if uniq_ratio is not None else None,
            n=int(n) if n is not None else None,
            report=str(report) if report else None,
            feature_only=True,
        )

    weight = entry.get("weight")
    if weight is None:
        weight = spec_weight
    return GateDecision(
        tool=tool,
        passed=True,
        weight=float(weight),
        reason=str(entry.get("reason") or "gate 通过"),
        eer=float(eer) if eer is not None else None,
        uniq_ratio=float(uniq_ratio) if uniq_ratio is not None else None,
        n=int(n) if n is not None else None,
        report=str(report) if report else None,
        feature_only=False,
    )


def fusion_weight(tool: str) -> float:
    return decide(tool).weight


def is_feature_only(tool: str) -> bool:
    return decide(tool).feature_only


def check_all(tool_names: Optional[List[str]] = None) -> List[GateDecision]:
    settings = get_settings()
    names = tool_names or sorted(settings.models.keys())
    return [decide(name) for name in names]


def evaluate_metrics_for_gate(
    *,
    eer: Optional[float],
    n_unique_scores: Optional[int],
    n: int,
) -> tuple[bool, List[str], float]:
    """Apply the numeric rules; returns (pass, reasons, uniq_ratio)."""
    rules = gate_rules()
    uniq_ratio = (float(n_unique_scores) / float(n)) if n and n_unique_scores is not None else None
    reasons: List[str] = []
    if eer is not None and float(eer) > rules["max_eer"]:
        reasons.append(f"EER {float(eer):.3f} > {rules['max_eer']}")
    if uniq_ratio is not None and uniq_ratio < rules["min_uniq_ratio"]:
        reasons.append(f"uniq_ratio {uniq_ratio:.3f} < {rules['min_uniq_ratio']}")
    return (len(reasons) == 0), reasons, (uniq_ratio if uniq_ratio is not None else 0.0)


def modality_validated(bucket: str) -> bool:
    """Return False when a modality has never been measured on a real corpus."""
    table = gates_table()
    modalities = table.get("modalities") or {}
    entry = modalities.get(bucket)
    if not isinstance(entry, dict):
        # Image/aigc default validated only when tools have been gated;
        # unknown buckets are treated as unvalidated.
        return bucket in ("image",)
    return bool(entry.get("validated", False))


def modality_decisive_allowed(bucket: str) -> bool:
    """Whether an active modality may produce a decisive (genuine/manipulated) verdict.

    ``gates.yaml: modalities.<bucket>.decisive_allowed: false`` forces inconclusive
    whenever that bucket contributes evidence (C1). Defaults to True when the key
    is absent so validated image/aigc keep working without an explicit flag.
    """
    table = gates_table()
    modalities = table.get("modalities") or {}
    entry = modalities.get(bucket)
    if not isinstance(entry, dict):
        return True
    if "decisive_allowed" in entry:
        return bool(entry.get("decisive_allowed"))
    # Unvalidated modalities default to not decisive unless explicitly allowed.
    return bool(entry.get("validated", False))


def assert_models_weights_match_gates() -> List[str]:
    """CI helper: models.yaml weight must be 0 iff gate failed."""
    errors: List[str] = []
    settings = get_settings()
    for name in settings.models:
        decision = decide(name)
        model_w = float(settings.model(name).weight or 0.0)
        if not decision.passed and model_w > 1e-9:
            errors.append(
                f"{name}: gate FAIL but models.yaml weight={model_w} (expected 0)"
            )
        if decision.passed and not decision.unevaluated:
            # If gate records an explicit weight, models.yaml should match.
            entry = (gates_table().get("tools") or {}).get(name) or {}
            if "weight" in entry and abs(model_w - float(entry["weight"])) > 1e-6:
                errors.append(
                    f"{name}: models.yaml weight={model_w} != gates.yaml weight={entry['weight']}"
                )
    return errors
