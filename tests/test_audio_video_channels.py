"""Regression tests for audio, video, and composite AV forensic channels."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from schemas.forensic_result import MediaMetadata, Modality, ToolResult
from services.audio_forensics.spectrogram import plot_audio_forensics, plot_phase_residual_map
from services.orchestrator.evidence_fusion import fuse
from services.orchestrator.planner import plan_for, secondary_plan
from services.video_forensics.deepfakebench_adapter import DeepfakeBenchAdapter


def _tool(name: str, fake: float, modality: Modality, rel: float = 0.88) -> ToolResult:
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


def test_video_plan_excludes_image_localisers_and_pyvhr_secondary():
    media = MediaMetadata(modality=Modality.VIDEO, filename="clip.mp4")
    plan = plan_for(media, has_face=True, analysis_mode="forensics")
    assert "deepfakebench" in plan.required
    assert "video_temporal" in plan.required
    assert "trufor" not in plan.operators
    assert "fasnet" not in plan.operators

    sec = secondary_plan(plan, [0.5], exclude=plan.operators)
    assert "pyvhr" not in sec


def test_audio_aigc_routing_and_fusion_decisive():
    media = MediaMetadata(modality=Modality.AUDIO, filename="tts.wav")
    plan = plan_for(media, has_face=False, analysis_mode="aigc")
    assert "aasist" in plan.required
    assert "lfcc_audio" in plan.required

    fusion = fuse(
        [
            _tool("aasist", 0.96, Modality.AUDIO),
            _tool("lfcc_audio", 0.94, Modality.AUDIO),
        ],
        planned=plan.operators,
        analysis_mode="aigc",
        decision_policy="enterprise_balanced",
    )
    assert fusion.verdict == "manipulated"
    assert fusion.n_usable == 2
    assert not fusion.unvalidated_modalities


def test_av_orthogonal_attack_does_not_cancel_out():
    # Deepfake face (video high) paired with genuine voice (audio low)
    fusion_v = fuse(
        [
            _tool("deepfakebench", 0.94, Modality.VIDEO),
            _tool("video_temporal", 0.91, Modality.VIDEO),
            _tool("aasist", 0.04, Modality.AUDIO),
            _tool("lfcc_audio", 0.06, Modality.AUDIO),
        ],
        planned=["deepfakebench", "video_temporal", "aasist", "lfcc_audio"],
        decision_policy="enterprise_balanced",
    )
    assert fusion_v.verdict == "manipulated"
    assert fusion_v.authenticity_score < 0.35

    # Genuine video paired with cloned/TTS audio (audio high)
    fusion_a = fuse(
        [
            _tool("deepfakebench", 0.10, Modality.VIDEO),
            _tool("video_temporal", 0.12, Modality.VIDEO),
            _tool("aasist", 0.97, Modality.AUDIO),
            _tool("lfcc_audio", 0.95, Modality.AUDIO),
        ],
        planned=["deepfakebench", "video_temporal", "aasist", "lfcc_audio"],
        decision_policy="enterprise_balanced",
    )
    assert fusion_a.verdict == "manipulated"
    assert fusion_a.authenticity_score < 0.35

    # Both channels genuine -> clean pass
    fusion_clean = fuse(
        [
            _tool("deepfakebench", 0.12, Modality.VIDEO),
            _tool("video_temporal", 0.15, Modality.VIDEO),
            _tool("aasist", 0.04, Modality.AUDIO),
            _tool("lfcc_audio", 0.05, Modality.AUDIO),
        ],
        planned=["deepfakebench", "video_temporal", "aasist", "lfcc_audio"],
        decision_policy="enterprise_balanced",
    )
    assert fusion_clean.verdict == "genuine"


def test_audio_and_video_visual_artifacts_render(tmp_path: Path):
    sr = 16000
    t = np.linspace(0, 2.0, sr * 2, dtype=np.float32)
    sig = (0.4 * np.sin(2 * np.pi * 440.0 * t) + 0.1 * np.sin(2 * np.pi * 2400.0 * t)).astype(np.float32)

    hm = tmp_path / "audio_hm.png"
    ov = tmp_path / "audio_ov.png"
    assert plot_audio_forensics(sig, sr, hm, window_scores=[0.2, 0.85], window_times=[0.5, 1.5]) is not None
    assert plot_phase_residual_map(sig, sr, ov) is not None
    assert hm.exists() and hm.stat().st_size > 1000
    assert ov.exists() and ov.stat().st_size > 1000

    imgs = [np.full((120, 160, 3), 120 + i * 10, dtype=np.uint8) for i in range(6)]
    boxes = [(30, 20, 60, 60) for _ in range(6)]
    scores = [0.15, 0.35, 0.72, 0.88, 0.65, 0.25]
    times = [i * 0.5 for i in range(6)]
    ov_uri, hm_uri, arts = DeepfakeBenchAdapter._save_video_visuals(
        imgs,
        list(range(6)),
        boxes,
        scores,
        times,
        np.array([0.45, 0.68, 0.72]),
        0.42,
        0.74,
        {"artifact_dir": tmp_path, "stem": "test"},
    )
    assert ov_uri and hm_uri and len(arts) == 2
    assert (tmp_path / "test_deepfakebench_overlay.png").exists()
    assert (tmp_path / "test_deepfakebench_heatmap.png").exists()
