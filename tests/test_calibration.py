"""Calibration table + effective_fake regression."""
from __future__ import annotations

from schemas.forensic_result import Modality, ToolResult
from services.core.config import get_settings, reload_settings
from services.orchestrator.evidence_fusion import LOCALISATION_SHARE, effective_fake, fuse


def _tool(name: str, fake: float, loc: float = 0.0, backend: str = "native") -> ToolResult:
    return ToolResult(
        tool=name,
        modality=Modality.IMAGE,
        status="ok",
        fake_score=fake,
        localization_score=loc,
        reliability_score=0.9,
        backend=backend,
    )


def test_effective_fake_identity_blend(monkeypatch):
    """Force identity calibration so the blend formula is testable."""
    settings = get_settings()
    tools = dict(settings.calibration.get("tools") or {})
    tools["optical_flow"] = {"method": "identity", "calibrated": False}
    monkeypatch.setitem(settings.calibration, "tools", tools)
    item = _tool("optical_flow", fake=0.80, loc=0.50)
    expected = (1.0 - LOCALISATION_SHARE) * 0.80 + LOCALISATION_SHARE * 0.50
    assert abs(effective_fake(item) - expected) < 1e-3


def test_effective_fake_platt_is_applied(monkeypatch):
    settings = get_settings()
    tools = dict(settings.calibration.get("tools") or {})
    tools["optical_flow"] = {
        "method": "platt",
        "space": "raw",
        "a": 0.0,
        "b": 0.0,
        "calibrated": True,
        "n": 10,
        "auc": 0.5,
        "eer_at_fit": 0.1,
    }
    monkeypatch.setitem(settings.calibration, "tools", tools)
    # σ(0·s + 0) = 0.5; loc matches so blend stays 0.5
    item = _tool("optical_flow", fake=0.90, loc=0.50)
    got = effective_fake(item)
    assert abs(got - 0.5) < 1e-3


def test_fuse_surfaces_uncalibrated_warning(monkeypatch):
    settings = get_settings()
    # Strip calibration for these tools so the warning path fires.
    monkeypatch.setitem(settings.calibration, "tools", {})
    fusion = fuse([_tool("optical_flow", 0.7, 0.7), _tool("deepfakebench", 0.65, 0.65)])
    assert any("尚未校准" in r or "未校准" in r for r in fusion.confidence_reasons)


def test_reload_picks_up_calibration_file():
    reload_settings()
    settings = get_settings()
    assert isinstance(settings.calibration, dict)
