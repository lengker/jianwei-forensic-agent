"""Tests for the score fusion, conflict detection and policy logic."""

from __future__ import annotations

from schemas.forensic_result import Modality, RiskLevel, ToolResult
from services.orchestrator import policy
from services.orchestrator.evidence_fusion import fuse


def _tool(name: str, score: float, reliability: float = 0.8, modality=Modality.IMAGE) -> ToolResult:
    return ToolResult(
        tool=name,
        modality=modality,
        status="ok",
        fake_score=score,
        localization_score=score,
        reliability_score=reliability,
        confidence=score * reliability,
    )


def test_fusion_prefers_high_reliability():
    # fft is gated (weight 0); need two ungated image ops to clear min_usable.
    results = [
        _tool("trufor", 0.9, reliability=0.9),
        _tool("mvssnet", 0.88, reliability=0.9),
        _tool("fft", 0.1, reliability=0.2),
    ]
    fusion = fuse(results)
    assert fusion.authenticity_score < 0.5
    assert fusion.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
    assert any(g["tool"] == "fft" for g in fusion.gated_tools)


def test_fusion_averages_consistent_evidence():
    # Use unevaluated (no calibration) tools so raw scores drive agreement.
    results = [
        _tool("deepfakebench", 0.8, reliability=0.8, modality=Modality.VIDEO),
        _tool("optical_flow", 0.75, reliability=0.8, modality=Modality.VIDEO),
        _tool("temporal_consistency", 0.78, reliability=0.7, modality=Modality.VIDEO),
    ]
    fusion = fuse(results)
    assert 0.1 <= fusion.authenticity_score <= 0.35
    assert fusion.agreement > 0.9
    assert fusion.n_consistent == 3


def test_fusion_without_usable_results_is_neutral():
    fusion = fuse([_tool("trufor", 0.9, reliability=0.0)])
    assert fusion.authenticity_score == 0.5
    assert fusion.authenticity_score_confidence == 0.0


def test_fusion_separates_modalities():
    results = [
        _tool("deepfakebench", 0.9, modality=Modality.VIDEO),
        _tool("aasist", 0.1, modality=Modality.AUDIO),
    ]
    fusion = fuse(results)
    assert abs(fusion.per_modality["video"] - 0.9) < 1e-3
    assert abs(fusion.per_modality["audio"] - 0.1) < 1e-3


def test_conflict_detection():
    """Conflicts are between operators that actually vote.

    ``fft`` is gated (weight 0, 「仅展示」) so it can no longer manufacture a
    conflict with a real operator — see tests/test_conflict_scope.py.
    """
    results = [
        _tool("trufor", 0.95, reliability=0.9),
        _tool("mvssnet", 0.10, reliability=0.85),
    ]
    conflicts = policy.detect_conflicts(results)
    assert conflicts, "expected a conflict between contradicting tools"
    policy.resolve_conflicts(conflicts, results)
    assert conflicts[0]["resolution"]
    # A disagreement stays a caveat; it is never auto-declared resolved.
    assert conflicts[0]["resolved"] is False


def test_gated_operator_cannot_manufacture_a_conflict():
    results = [
        _tool("trufor", 0.95, reliability=0.9),
        _tool("fft", 0.1, reliability=0.9),
    ]
    assert policy.detect_conflicts(results) == []


def test_no_conflict_when_agreeing():
    results = [
        _tool("trufor", 0.8, reliability=0.9),
        _tool("mvssnet", 0.75, reliability=0.9),
    ]
    assert policy.detect_conflicts(results) == []


def test_risk_level_mapping():
    assert policy.risk_level(0.95) == "minimal"
    assert policy.risk_level(0.7) == "low"
    assert policy.risk_level(0.5) == "medium"
    assert policy.risk_level(0.3) == "high"
    assert policy.risk_level(0.1) == "critical"


def test_secondary_validation_triggers_in_ambiguous_band():
    results = [_tool("trufor", 0.5, reliability=0.9)]
    assert policy.should_run_secondary(results) is True
    decisive = [_tool("trufor", 0.95, reliability=0.9)]
    assert policy.should_run_secondary(decisive) is False


def test_low_reliability_results_are_ignored():
    fusion = fuse([_tool("trufor", 0.99, reliability=0.05)])
    assert fusion.authenticity_score == 0.5
