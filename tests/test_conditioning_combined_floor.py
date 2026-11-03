"""Combined conditioning cues must not multiply below min_combined_factor."""
from __future__ import annotations

from schemas.forensic_result import Modality, ToolResult
from services.orchestrator.evidence_fusion import _condition_factors, fuse


def _localiser(name: str = "trufor", score: float = 0.9) -> ToolResult:
    return ToolResult(
        tool=name,
        modality=Modality.IMAGE,
        status="ok",
        fake_score=score,
        localization_score=score,
        reliability_score=0.9,
        backend="native",
    )


def test_combined_floor_stops_double_penalty():
    # q50 → quality_factor ≈ 0.7375; resample hit → ×0.75 → product ≈ 0.553
    # floor 0.55 must keep the applied factor at ≥ 0.55.
    profile = {
        "quality_estimate": 50.0,
        "quality_source": "ghost",
        "resample_score": 0.8,
        "geometry_score": 0.8,
    }
    factors, parts, combined = _condition_factors(profile, ["trufor", "mvssnet"])
    assert parts["quality_factor"] < 0.8
    assert parts["resample_factor"] == 0.75
    assert parts["product"] < 0.56
    assert combined >= 0.55
    assert factors["trufor"] == combined
    assert factors["mvssnet"] == combined


def test_fusion_exposes_factor_parts():
    cond = ToolResult(
        tool="compression",
        modality=Modality.IMAGE,
        status="ok",
        role="conditioning",
        fake_score=0.2,
        localization_score=0.2,
        reliability_score=0.8,
        backend="heuristic",
        metrics={
            "quality_estimate": 50.0,
            "quality_source": "ghost",
            "resample_score": 0.9,
        },
    )
    fusion = fuse(
        [cond, _localiser("trufor"), _localiser("mvssnet", 0.88)],
        planned=["compression", "trufor", "mvssnet"],
    )
    assert fusion.condition_factors_combined >= 0.55
    assert "quality_factor" in fusion.condition_factor_parts
    assert "combined" in fusion.condition_factor_parts
    assert any("条件因子分解" in r for r in fusion.confidence_reasons)
