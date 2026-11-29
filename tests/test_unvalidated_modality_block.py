"""C1: unvalidated modalities with decisive_allowed=false → forced inconclusive."""

from __future__ import annotations

from schemas.forensic_result import Modality, ToolResult
from services.core.gates import modality_decisive_allowed
from services.orchestrator.evidence_fusion import fuse


def _tool(name: str, fake: float, modality: Modality, rel: float = 0.95) -> ToolResult:
    return ToolResult(
        tool=name,
        modality=modality,
        status="ok",
        fake_score=fake,
        localization_score=fake,
        reliability_score=rel,
        confidence=fake * rel,
        backend="native",
    )


def test_gates_modality_decisive_flags():
    # Image, AIGC, Video (Celeb-DF-v2), and Audio (ASVspoof2019_LA) are corpus-validated;
    # physiological remains unvalidated (decisive_allowed=False).
    assert modality_decisive_allowed("physiological") is False
    assert modality_decisive_allowed("video") is True
    assert modality_decisive_allowed("audio") is True
    assert modality_decisive_allowed("image") is True
    assert modality_decisive_allowed("aigc") is True


def test_physiological_only_evidence_forced_inconclusive(monkeypatch):
    from services.core import config as cfg_mod

    settings = cfg_mod.get_settings()
    orig_min = dict((settings.thresholds or {}).get("min_usable_for_decisive") or {})
    monkeypatch.setitem(settings.thresholds["min_usable_for_decisive"], "physiological", 1)
    try:
        fusion = fuse(
            [
                _tool("pyvhr", 0.95, Modality.VIDEO),
            ],
            planned=["pyvhr"],
        )
        assert fusion.verdict == "inconclusive"
        assert "未在真实语料上验证" in (fusion.inconclusive_reason or "")
    finally:
        settings.thresholds["min_usable_for_decisive"] = orig_min


def test_audio_channel_validated_is_decisive():
    fusion = fuse(
        [
            _tool("aasist", 0.96, Modality.AUDIO),
            _tool("lfcc_audio", 0.95, Modality.AUDIO),
        ],
        planned=["aasist", "lfcc_audio"],
    )
    assert fusion.verdict == "manipulated"


def test_image_channel_still_decisive():
    fusion = fuse(
        [_tool("trufor", 0.95, Modality.IMAGE), _tool("mvssnet", 0.92, Modality.IMAGE)],
        planned=["trufor", "mvssnet"],
    )
    assert fusion.verdict == "manipulated"
