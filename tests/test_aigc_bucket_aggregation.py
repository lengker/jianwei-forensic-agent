"""A3: AIGC bucket must not reward the noisiest operator via max(raw)."""

from __future__ import annotations

from schemas.forensic_result import Modality, ToolResult
from services.orchestrator.evidence_fusion import fuse


def _tool(name: str, fake: float, rel: float = 0.9) -> ToolResult:
    return ToolResult(
        tool=name,
        modality=Modality.IMAGE,
        status="ok",
        fake_score=fake,
        localization_score=fake,
        reliability_score=rel,
        confidence=fake * rel,
        backend="native",
    )


def test_aigc_calibrated_max_is_allowed():
    # After A1, effort/npr/univfd are calibrated → max of calibrated scores.
    fusion = fuse(
        [_tool("effort", 1.0), _tool("npr", 0.2), _tool("univfd", 0.2)],
        planned=["effort", "npr", "univfd"],
    )
    # Calibrated max of a strong effort hit should drive authenticity down.
    assert fusion.per_modality.get("aigc", 0.0) >= 0.5
    assert fusion.authenticity_score <= 0.5


def test_aigc_uncalibrated_falls_back_to_weighted_mean(monkeypatch):
    import eval.calibrate as cal

    monkeypatch.setattr(cal, "tool_entry", lambda tool: {"calibrated": False, "method": "identity"})
    fusion = fuse(
        [_tool("effort", 1.0), _tool("npr", 0.0), _tool("univfd", 0.0)],
        planned=["effort", "npr", "univfd"],
    )
    # Must not collapse to authenticity≈0 via raw max.
    assert fusion.authenticity_score > 0.2
