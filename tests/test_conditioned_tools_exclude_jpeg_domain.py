"""A4: JPEG-domain detectors must not sit in conditioning.conditioned_tools."""

from __future__ import annotations

from services.core.config import get_settings


def test_conditioned_tools_are_localisation_only():
    settings = get_settings()
    cond = (settings.thresholds or {}).get("conditioning") or {}
    tools = list(cond.get("conditioned_tools") or [])
    assert tools == ["trufor", "mvssnet", "psccnet"]
    for forbidden in ("catnet", "compression", "effort", "npr", "univfd"):
        assert forbidden not in tools
