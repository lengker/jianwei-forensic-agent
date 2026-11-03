"""Conflicts are only between operators that actually vote.

The evidence chain used to compare *every* usable result, including gated
operators (``weight = 0``, shown as「仅展示」) and the conditioning operator
(``role="conditioning"``, whose ``fake_score`` is display-only). A correctly
gated run therefore produced six "conflicts" — e.g. "compression 判定
fake_score=0.00，mvssnet 判定 fake_score=1.00，差值 1.00" — which reads as if the
platform were contradicting itself.

The resolution wording was wrong too: the fusion is a weighted mean, so
「以可靠性最高的 X 为主结论」asserted something the pipeline never does.
"""

from __future__ import annotations

from schemas.forensic_result import Modality, ToolResult
from services.orchestrator import policy


def _r(
    tool: str,
    fake: float,
    reliability: float = 0.8,
    role: str = "evidence",
    backend: str = "native",
) -> ToolResult:
    return ToolResult(
        tool=tool,
        modality=Modality.IMAGE,
        status="ok",
        role=role,
        fake_score=fake,
        localization_score=fake,
        reliability_score=reliability,
        backend=backend,
    )


def test_conditioning_operator_never_conflicts():
    results = [
        _r("mvssnet", 1.00, 0.80),
        _r("compression", 0.00, 0.65, role="conditioning"),
    ]
    assert policy.detect_conflicts(results) == []


def test_gated_feature_only_operators_never_conflict():
    """fft/noise/wavelet/psccnet are gated (weight 0) — not evidence."""
    results = [
        _r("mvssnet", 1.00, 0.80),
        _r("noise", 0.00, 0.55, backend="heuristic"),
        _r("wavelet", 0.00, 0.55, backend="heuristic"),
        _r("psccnet", 0.18, 0.80),
        _r("fft", 0.00, 0.50, backend="heuristic"),
    ]
    assert policy.detect_conflicts(results) == []


def test_real_disagreement_between_voting_operators_is_reported():
    results = [_r("mvssnet", 1.00, 0.80), _r("trufor", 0.36, 0.43)]
    conflicts = policy.detect_conflicts(results)
    assert len(conflicts) == 1
    assert set(conflicts[0]["tools"]) == {"mvssnet", "trufor"}
    assert conflicts[0]["severity"] == "high"


def test_resolution_does_not_claim_a_single_primary_conclusion():
    results = [_r("mvssnet", 1.00, 0.80), _r("trufor", 0.36, 0.43)]
    conflicts = policy.detect_conflicts(results)
    policy.resolve_conflicts(conflicts, results)
    text = conflicts[0]["resolution"]
    assert "未采纳任何单一算子作为主结论" in text
    assert "以可靠性最高的" not in text
    # A conflict stays a caveat; it is never silently "resolved".
    assert conflicts[0]["resolved"] is False
    assert conflicts[0]["primary_tool"] == ""


def test_low_reliability_operator_does_not_vote():
    """Below ``min_reliability`` a result is not evidence, so it cannot conflict."""
    results = [_r("mvssnet", 1.00, 0.80), _r("trufor", 0.00, 0.05)]
    assert policy.detect_conflicts(results) == []