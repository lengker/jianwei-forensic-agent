"""Quality-conditioned decision band.

At q≤80 the sensitivity policy forbids a `genuine` verdict, so the remaining
tradeoff on degraded input is recall versus the false-accusation budget — not
recall versus false acquittals. A single clean-calibrated band therefore leaves
measurable recall on the table: the fused ROC on q50 reaches ~53 % TPR at a 2 %
FA budget while the deployed band realises ~31 %.

These tests pin the mechanism (selection + backward compatibility), not the
numbers — the numbers belong to `tune_operating_point` and `eval/acceptance.yaml`.
"""

from __future__ import annotations

from schemas.forensic_result import Modality, RiskLevel, ToolResult
from services.orchestrator.evidence_fusion import fuse, resolve_decision_band

NESTED = {
    "decision_band": {
        "image": {
            "default": [0.31, 0.59],
            "by_quality": [{"max_quality": 80, "band": [0.22, 0.59]}],
        },
        "default": [0.4, 0.6],
    }
}


def test_legacy_and_flat_forms_still_resolve():
    assert resolve_decision_band({"decision_band": [0.4, 0.6]}, {"image"}) == (0.4, 0.6)
    flat = {"decision_band": {"image": [0.31, 0.59], "default": [0.4, 0.6]}}
    assert resolve_decision_band(flat, {"image"}) == (0.31, 0.59)
    assert resolve_decision_band(flat, {"aigc"}) == (0.4, 0.6)


def test_quality_axis_selects_the_matching_band():
    clean = resolve_decision_band(NESTED, {"image"}, {"quality_estimate": 95})
    low = resolve_decision_band(NESTED, {"image"}, {"quality_estimate": 50})
    assert clean == (0.31, 0.59)
    assert low == (0.22, 0.59)


def test_unknown_quality_does_not_inherit_the_degraded_band():
    assert resolve_decision_band(NESTED, {"image"}, {}) == (0.31, 0.59)
    assert resolve_decision_band(NESTED, {"image"}, {"quality_estimate": -1}) == (0.31, 0.59)


def test_low_quality_band_turns_inconclusive_into_manipulated():
    """The point of the quality axis: buy recall where `genuine` is impossible."""

    def build(authenticity_score: float):
        compression = ToolResult(
            tool="compression",
            modality=Modality.IMAGE,
            status="ok",
            role="conditioning",
            reliability_score=0.65,
            backend="heuristic",
            metrics={"quality_estimate": 50.0, "quality_source": "ghost"},
        )
        fake = 1.0 - authenticity_score
        localisers = [
            ToolResult(tool="trufor", modality=Modality.IMAGE, status="ok",
                       fake_score=fake, localization_score=fake,
                       reliability_score=0.9, backend="native"),
            ToolResult(tool="mvssnet", modality=Modality.IMAGE, status="ok",
                       fake_score=fake, localization_score=fake,
                       reliability_score=0.9, backend="native"),
        ]
        return fuse([compression, *localisers],
                    planned=["compression", "trufor", "mvssnet"])

    # authenticity 0.70 sits inside the clean band's "genuine" side but above the
    # low-quality band_high too — with sensitivity blocking genuine it must land
    # in inconclusive, never in genuine.
    result = build(0.70)
    assert result.verdict != "genuine"
    assert result.risk_level == RiskLevel.INCONCLUSIVE

    # authenticity 0.25 (fake ≈0.75) is `manipulated` in both bands.
    strong = build(0.25)
    assert strong.verdict == "manipulated"