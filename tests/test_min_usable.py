"""Absolute usable-count floor after the image channel shrank to two operators."""
from __future__ import annotations

from schemas.forensic_result import Modality, RiskLevel, ToolResult
from services.orchestrator.evidence_fusion import fuse


def _tool(name: str, score: float = 0.9, reliability: float = 0.9) -> ToolResult:
    return ToolResult(
        tool=name,
        modality=Modality.IMAGE,
        status="ok",
        fake_score=score,
        localization_score=score,
        reliability_score=reliability,
        backend="native",
    )


def test_single_image_operator_is_inconclusive():
    fusion = fuse([_tool("trufor", 0.95)], planned=["trufor", "mvssnet"])
    assert fusion.verdict == "inconclusive"
    assert fusion.risk_level == RiskLevel.INCONCLUSIVE
    assert fusion.n_usable == 1
    assert fusion.min_usable_required >= 2
    assert fusion.low_independence is True
    assert "决断门槛" in (fusion.inconclusive_reason or "")


def test_two_image_operators_can_be_decisive():
    fusion = fuse(
        [_tool("trufor", 0.92), _tool("mvssnet", 0.90)],
        planned=["trufor", "mvssnet"],
    )
    assert fusion.n_usable == 2
    assert fusion.verdict == "manipulated"
    assert fusion.low_independence is True  # still < 3
    assert fusion.agreement is not None


def test_three_operators_clears_low_independence():
    fusion = fuse(
        [
            _tool("trufor", 0.92),
            _tool("mvssnet", 0.90),
            _tool("fasnet", 0.89),
        ],
        planned=["trufor", "mvssnet", "fasnet"],
    )
    assert fusion.n_usable == 3
    assert fusion.low_independence is False


def test_unvalidated_physiological_modality_is_flagged():
    fusion = fuse(
        [
            ToolResult(
                tool="pyvhr",
                modality=Modality.VIDEO,
                status="ok",
                fake_score=0.92,
                localization_score=0.92,
                reliability_score=0.95,
                backend="native",
            ),
        ],
        planned=["pyvhr"],
    )
    assert "physiological" in (fusion.unvalidated_modalities or [])
    assert any("未验证" in r for r in fusion.confidence_reasons)
