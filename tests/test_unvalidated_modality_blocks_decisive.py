"""C1: unvalidated modalities with decisive_allowed=false -> forced inconclusive."""

from __future__ import annotations

from schemas.forensic_result import Modality, ToolResult
from services.core import gates as gates_mod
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


def test_gates_modality_validation_flags():
    assert modality_decisive_allowed("image") is True
    assert modality_decisive_allowed("aigc") is True
    # Audio (ASVspoof2019_LA + Voice-Deepfake) and Video (Celeb-DF-v2) are now corpus-validated;
    # physiological remains unvalidated (rPPG EER > 0.35 on Celeb-DF-v2).
    assert modality_decisive_allowed("audio") is True
    assert modality_decisive_allowed("video") is True
    assert modality_decisive_allowed("physiological") is False


def test_unvalidated_video_forced_inconclusive_when_blocked(monkeypatch):
    orig = gates_mod.modality_decisive_allowed
    monkeypatch.setattr(
        gates_mod,
        "modality_decisive_allowed",
        lambda b: False if b == "video" else orig(b),
    )
    fusion = fuse(
        [
            _tool("deepfakebench", 0.95, Modality.VIDEO),
        ],
        planned=["deepfakebench"],
    )
    assert fusion.verdict == "inconclusive"


def test_unvalidated_audio_forced_inconclusive_when_blocked(monkeypatch):
    orig = gates_mod.modality_decisive_allowed
    monkeypatch.setattr(
        gates_mod,
        "modality_decisive_allowed",
        lambda b: False if b == "audio" else orig(b),
    )
    fusion = fuse(
        [
            _tool("aasist", 0.96, Modality.AUDIO),
            _tool("lfcc_audio", 0.95, Modality.AUDIO),
        ],
        planned=["aasist", "lfcc_audio"],
    )
    assert fusion.verdict == "inconclusive"
    assert "未在真实语料上验证" in (fusion.inconclusive_reason or "")


def test_image_channel_still_decisive():
    fusion = fuse(
        [_tool("trufor", 0.95, Modality.IMAGE), _tool("mvssnet", 0.92, Modality.IMAGE)],
        planned=["trufor", "mvssnet"],
    )
    assert fusion.verdict == "manipulated"
