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


def test_gates_video_audio_not_decisive():
    assert modality_decisive_allowed("video") is False
    assert modality_decisive_allowed("audio") is False
    assert modality_decisive_allowed("image") is True
    assert modality_decisive_allowed("aigc") is True


def test_video_only_evidence_forced_inconclusive():
    # Even with two agreeing strong fakes, video channel cannot decide.
    fusion = fuse(
        [
            _tool("deepfakebench", 0.95, Modality.VIDEO),
            _tool("optical_flow", 0.92, Modality.VIDEO),
        ],
        planned=["deepfakebench", "optical_flow"],
    )
    assert fusion.verdict == "inconclusive"
    assert "未在真实语料上验证" in (fusion.inconclusive_reason or "")


def test_audio_only_evidence_forced_inconclusive():
    fusion = fuse(
        [
            _tool("aasist", 0.05, Modality.AUDIO),
            _tool("spectrogram", 0.08, Modality.AUDIO),
        ],
        planned=["aasist", "spectrogram"],
    )
    assert fusion.verdict == "inconclusive"
    assert "未在真实语料上验证" in (fusion.inconclusive_reason or "")


def test_image_channel_still_decisive():
    fusion = fuse(
        [_tool("trufor", 0.95, Modality.IMAGE), _tool("mvssnet", 0.92, Modality.IMAGE)],
        planned=["trufor", "mvssnet"],
    )
    assert fusion.verdict == "manipulated"
